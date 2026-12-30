#!/usr/bin/env python3
"""Resolve production WGSL assemblies and analyze compute call graphs with Naga."""
from __future__ import annotations
import hashlib, json, re, subprocess, tempfile
from pathlib import Path
from typing import Any

FN_RE=re.compile(r"(?P<attrs>(?:@\w+(?:\([^)]*\))?\s*)*)fn\s+(?P<name>[A-Za-z_]\w*)\s*\(")
CALL_RE=re.compile(r"\b([A-Za-z_]\w*)\s*\(")
RAW_STRING_RE=re.compile(r'r(?P<marks>#{0,8})"(?P<body>.*)"(?P=marks)',re.DOTALL)
RAW_OPEN_RE=re.compile(r'r(#{0,8})"')
STRING_RE=re.compile(r'"(?:\\.|[^"\\])*"',re.DOTALL)
INCLUDE_RE=re.compile(r'^include_str!\(\s*"([^"]+)"\s*\)$',re.DOTALL)
STAGE_RE=re.compile(r"@(compute|fragment|vertex)\b")
STALE_RE=re.compile(r"for\s+now[^\n]{0,80}disabl(?:e|ed)[^\n]{0,40}shadow",re.IGNORECASE)
CONSTRUCTOR_NAMES=("create_labeled_shader_module","create_shader_module")
_RUST_FUNCTIONS:dict[str,list[tuple[Path,str,str]]]={}

def _tracked(root:Path,patterns:tuple[str,...])->list[Path]:
    try: result=subprocess.run(["git","-C",str(root),"ls-files","--",*patterns],check=True,capture_output=True,text=True)
    except (OSError,subprocess.CalledProcessError) as exc: raise ValueError(f"cannot enumerate tracked shader sources: {exc}") from exc
    return [root/line for line in result.stdout.splitlines() if line]

def _balanced(text:str,opening:int,left:str="(",right:str=")")->tuple[str,int]:
    depth=0; quote=None; raw_marks=None; index=opening
    while index<len(text):
        if raw_marks is not None:
            terminator='"'+raw_marks
            if text.startswith(terminator,index): index+=len(terminator); raw_marks=None; continue
            index+=1; continue
        char=text[index]
        if quote:
            if char=="\\": index+=2; continue
            if char==quote: quote=None
            index+=1; continue
        if text.startswith("//",index):
            newline=text.find("\n",index+2); index=len(text) if newline<0 else newline+1; continue
        if text.startswith("/*",index):
            closing=text.find("*/",index+2)
            if closing<0: raise ValueError("unterminated block comment")
            index=closing+2; continue
        raw=RAW_OPEN_RE.match(text,index)
        if raw: raw_marks=raw.group(1); index=raw.end(); continue
        if char == "\"": quote=char; index+=1; continue
        if char==left: depth+=1
        elif char==right:
            depth-=1
            if depth==0: return text[opening+1:index],index+1
        index+=1
    raise ValueError("unterminated Rust expression")

def _split_args(value:str)->list[str]:
    parts=[]; start=0; depths={"(":0,"[":0,"{":0}; pairs={")":"(","]":"[","}":"{"}; quote=None; raw_marks=None; index=0
    while index<len(value):
        if raw_marks is not None:
            term='"'+raw_marks
            if value.startswith(term,index): index+=len(term); raw_marks=None; continue
            index+=1; continue
        char=value[index]
        if quote:
            if char=="\\": index+=2; continue
            if char==quote: quote=None
            index+=1; continue
        raw=RAW_OPEN_RE.match(value,index)
        if raw: raw_marks=raw.group(1); index=raw.end(); continue
        if char == "\"": quote=char
        elif char in depths: depths[char]+=1
        elif char in pairs: depths[pairs[char]]-=1
        elif char=="," and not any(depths.values()): parts.append(value[start:index].strip()); start=index+1
        index+=1
    tail=value[start:].strip()
    if tail: parts.append(tail)
    return parts

def _rust_string(value:str)->str|None:
    value=value.strip(); raw=RAW_STRING_RE.fullmatch(value)
    if raw: return raw.group("body")
    if STRING_RE.fullmatch(value):
        try: return json.loads(value)
        except json.JSONDecodeError: return None
    return None

def _mask_strings(text:str)->str:
    """Blank string-literal contents while preserving every offset."""
    out=list(text)
    for match in re.finditer(r'r(#{0,8})"(.*?)"\1|"(?:\\.|[^"\\])*"',text,re.DOTALL):
        for index in range(match.start()+1,match.end()-1):
            if out[index]!="\n": out[index]=" "
    return "".join(out)

def _assignment(text:str,name:str,before:int)->str|None:
    matches=list(re.finditer(rf"\b(?:let|const|static)\s+(?:mut\s+)?{re.escape(name)}(?:\s*:[^=;]+)?\s*=",text[:before]))
    if not matches: return None
    start=matches[-1].end(); depth=0; quote=None; index=start
    while index<before:
        char=text[index]
        if quote:
            if char=="\\": index+=2; continue
            if char==quote: quote=None
        elif char == "\"": quote=char
        elif char in "([{": depth+=1
        elif char in ")]}": depth-=1
        elif char==";" and depth==0: return text[start:index].strip()
        index+=1
    return None

def _cfg_test_ranges(text:str)->list[tuple[int,int]]:
    ranges=[]
    for match in re.finditer(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]\s*(?:mod\s+[A-Za-z_]\w*\s*)?\{",text):
        opening=text.find("{",match.start())
        try: _,end=_balanced(text,opening,"{","}")
        except ValueError: continue
        ranges.append((match.start(),end))
    return ranges

def _function_spans(text:str)->list[dict[str,Any]]:
    spans=[]
    for match in re.finditer(r"\bfn\s+([A-Za-z_]\w*)\s*\(",text):
        opening=text.find("(",match.start())
        try:
            parameters,after_parameters=_balanced(text,opening)
            body_start=text.find("{",after_parameters)
            if body_start<0: continue
            _,body_end=_balanced(text,body_start,"{","}")
        except ValueError: continue
        spans.append({"name":match.group(1),"start":match.start(),"parameters":parameters,"body_start":body_start,"body_end":body_end})
    return spans

def _source_parameter(function:dict[str,Any],name:str)->int|None:
    for index,parameter in enumerate(_split_args(function["parameters"])):
        if re.search(rf"\b{re.escape(name)}\s*:",parameter): return index
    return None

def _resolve(expr:str,path:Path,text:str,before:int,constants:dict[str,tuple[Path,str,str]],stack:set[str])->str|None:
    expr=expr.strip().rstrip(",")
    while expr.startswith("&"): expr=expr[1:].strip()
    for suffix in (".as_str()",".as_ref()",".to_string()",".into()",".to_vec()"):
        if expr.endswith(suffix): return _resolve(expr[:-len(suffix)],path,text,before,constants,stack)
    if expr.startswith("("):
        try:
            body,end=_balanced(expr,0)
            if end==len(expr): return _resolve(body,path,text,before,constants,stack)
        except ValueError: pass
    literal=_rust_string(expr)
    if literal is not None: return literal
    include=INCLUDE_RE.fullmatch(expr)
    if include:
        target=(path.parent/include.group(1)).resolve()
        if not target.is_file() and "/shaders/" in include.group(1): target=next(parent for parent in path.parents if (parent/"src").is_dir())/"src/shaders"/include.group(1).split("/shaders/",1)[1]
        try: return target.read_text(encoding="utf-8")
        except OSError: return None
    if expr.startswith("concat!("):
        try: body,end=_balanced(expr,expr.index("("))
        except ValueError: return None
        if end!=len(expr): return None
        values=[_resolve(part,path,text,before,constants,stack) for part in _split_args(body)]
        return None if any(value is None for value in values) else "".join(values)  # type: ignore[arg-type]
    if expr.startswith("format!("):
        try: body,end=_balanced(expr,expr.index("("))
        except ValueError: return None
        args=_split_args(body)
        template=_resolve(args[0],path,text,before,constants,stack) if args else None
        values=[_resolve(arg,path,text,before,constants,stack) for arg in args[1:]]
        if template is None or any(value is None for value in values): return None
        for value in values: template=template.replace("{}",value,1)  # type: ignore[arg-type]
        for name in re.findall(r"\{([A-Za-z_]\w*)\}",template):
            value=_resolve(name,path,text,before,constants,stack)
            if value is None: return None
            template=template.replace("{"+name+"}",value)
        return template
    for wrapper in ("wgpu::ShaderSource::Wgsl","ShaderSource::Wgsl","std::borrow::Cow::Borrowed","Cow::Borrowed"):
        if expr.startswith(wrapper+"("):
            try: body,end=_balanced(expr,len(wrapper))
            except ValueError: return None
            return _resolve(body,path,text,before,constants,stack) if end==len(expr) else None
    replace=re.fullmatch(r"(.+)\.replace\((.*)\)",expr,re.DOTALL)
    if replace:
        base=_resolve(replace.group(1),path,text,before,constants,stack); args=_split_args(replace.group(2))
        old=_resolve(args[0],path,text,before,constants,stack) if len(args)==2 else None; new=_resolve(args[1],path,text,before,constants,stack) if len(args)==2 else None
        return base.replace(old,new) if base is not None and old is not None and new is not None else None
    joined=re.fullmatch(r"(\[.*\])\s*\.join\((.*)\)",expr,re.DOTALL)
    if joined:
        separator=_rust_string(joined.group(2).strip())
        if separator is None: return None
        values=[_resolve(part,path,text,before,constants,stack) for part in _split_args(joined.group(1)[1:-1])]
        return None if any(value is None for value in values) else separator.join(values)
    # Main's shader_sources module represents assemblies as ordered SourcePart
    # arrays. Resolve those records, including the strip flag, rather than
    # guessing a source from an unrelated nested iterator/helper call.
    if expr.startswith("["):
        try: body,end=_balanced(expr,0,"[","]")
        except ValueError: return None
        if end!=len(expr): return None
        pieces=[]
        for part in _split_args(body):
            part=part.strip()
            if not part: continue
            record=constants.get(part)
            part_path,part_text,part_expr=record if record else (path,text,part)
            match=re.fullmatch(r"SourcePart\s*\{(.*)\}",part_expr.strip(),re.DOTALL)
            if not match: return None
            fields={}
            for field in _split_args(match.group(1)):
                if not field.strip(): continue
                key,separator,value=field.partition(":")
                if not separator: return None
                fields[key.strip()]=value.strip()
            if set(fields)!={"path","text","strip"} or fields["strip"] not in ("true","false"): return None
            piece=_resolve(fields["text"],part_path,part_text,len(part_text),constants,stack)
            if piece is None: return None
            if fields["strip"]=="true": piece="\n".join(line for line in piece.splitlines() if not line.lstrip().startswith("#include"))
            pieces.append(piece)
        return "\n".join(pieces) if pieces else None
    call=re.fullmatch(r"(?:[A-Za-z_]\w*::)*([A-Za-z_]\w*)\s*\((.*)\)",expr,re.DOTALL)
    if call and call.group(1) not in stack:
        arguments=_split_args(call.group(2))
        if call.group(1)=="strip_includes" and len(arguments)==1:
            source=_resolve(arguments[0],path,text,before,constants,stack)
            return None if source is None else "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("#include"))
        if call.group(1)=="assemble_parts" and len(arguments)==1:
            return _resolve(arguments[0],path,text,before,constants,stack)
        if call.group(1)=="det_and" and len(arguments)==2:
            det=constants.get("PART_DET")
            if det is None: return None
            prefix=_resolve("[PART_DET]",det[0],det[1],len(det[1]),constants,stack)
            source=_resolve(arguments[1],path,text,before,constants,stack)
            return None if prefix is None or source is None else f"{prefix}\n{source}"
        candidates=_RUST_FUNCTIONS.get(call.group(1),[])
        for function_path,function_text,body in candidates:
            if re.match(r"\s*(?:&?\[|(?:crate::shader_sources::)?(?:assemble_parts|det_and)\s*\()",body):
                return _resolve(body.strip(),function_path,function_text,len(function_text),constants,stack|{call.group(1)})
            pieces=[]
            for included in re.finditer(r'(strip_includes\s*\()?include_str!\(\s*"([^"]+\.wgsl)"\s*\)',body):
                target=(function_path.parent/included.group(2)).resolve()
                if not target.is_file() and "/shaders/" in included.group(2): target=next(parent for parent in function_path.parents if (parent/"src").is_dir())/"src/shaders"/included.group(2).split("/shaders/",1)[1]
                try: piece=target.read_text(encoding="utf-8")
                except OSError: pieces=[]; break
                if included.group(1): piece="\n".join(line for line in piece.splitlines() if not line.lstrip().startswith("#include"))
                pieces.append(piece)
            if "CsmRenderer::shader_source()" in body:
                shadow=_resolve("CSM_SHADER_SOURCE",function_path,function_text,len(function_text),constants,stack|{call.group(1)})
                if shadow is None: return None
                replacement=re.search(r'CsmRenderer::shader_source\(\)\.replace\(\s*"([^"]*)"\s*,\s*"([^"]*)"\s*\)',body,re.DOTALL)
                if replacement: shadow=shadow.replace(replacement.group(1),replacement.group(2))
                pieces.insert(0,shadow)
            if "terrain_base(" in body:
                base=_resolve("terrain()",function_path,function_text,len(function_text),constants,stack|{call.group(1)})
                if base is None: return None
                pieces.insert(0,base)
            if pieces: return "\n".join(pieces)
            # Calls written inside string literals (WGSL text) are not Rust calls.
            masked=_mask_strings(body)
            nested=list(re.finditer(r"(?:[A-Za-z_]\w*::)*([A-Za-z_]\w*)\s*\(([^;{}]*)\)",masked,re.DOTALL))
            for nested_call in reversed(nested):
                # A method call (`.replace(...)`) is not the free function of the same name.
                if masked[:nested_call.start()].rstrip().endswith("."): continue
                if nested_call.group(1) in _RUST_FUNCTIONS and nested_call.group(1) not in stack:
                    value=_resolve(body[nested_call.start():nested_call.end()],function_path,function_text,len(function_text),constants,stack|{call.group(1)})
                    if value is not None: return value
    identifier=expr.split("::")[-1]
    if re.fullmatch(r"[A-Za-z_]\w*",identifier):
        key=f"{path}:{identifier}"
        if key in stack: return None
        local=_assignment(text,identifier,before)
        if local is not None: return _resolve(local,path,text,before,constants,stack|{key})
        record=constants.get(identifier)
        if record:
            other_path,other_text,other_expr=record; return _resolve(other_expr,other_path,other_text,len(other_text),constants,stack|{key})
    return None

def _functions(source:str,label:str)->dict[str,dict[str,Any]]:
    result={}
    for match in FN_RE.finditer(source):
        start=source.find("{",match.end())
        if start<0: continue
        try: body,_=_balanced(source,start,"{","}")
        except ValueError: raise ValueError(f"{label}: unterminated WGSL function {match['name']}")
        result[match["name"]]={"compute":"@compute" in match["attrs"],"calls":set(CALL_RE.findall(body)),"compare":len(re.findall(r"\btextureSampleCompare\s*\(",body))}
    return result

def _locally_assembled_variants(path:Path,text:str,assignment:str,constants:dict[str,tuple[Path,str,str]])->list[str]:
    """Evaluate the tracked DD variant assembler used by locally parsed sites."""
    if not re.match(r"(?:assembled_source|assemble_with_entry)\s*\(",assignment): return []
    candidates=_RUST_FUNCTIONS.get("assemble_with_entry",[])
    if not candidates: return []
    function_path,function_text,body=candidates[0]
    determinism=_resolve("DETERMINISM",function_path,function_text,len(function_text),constants,set())
    shader=_resolve("DD_SHADER",function_path,function_text,len(function_text),constants,set())
    selected=re.findall(r"TwoProdVariant::[A-Za-z_]\w*\s*=>\s*\"([^\"]+)\"",body)
    barrier_match=re.search(r'\.replace\(\s*"__DD_BARRIER_BODY__"\s*,\s*("(?:\\.|[^"\\])*")\s*,?\s*\)',body,re.DOTALL)
    barrier=_rust_string(barrier_match.group(1)) if barrier_match else None
    call_args=_split_args(_balanced(assignment,assignment.index("("))[0])
    entry_name=call_args[1].strip() if assignment.startswith("assemble_with_entry") and len(call_args)>1 else "HARNESS"
    entry=_resolve(entry_name,path,text,len(text),constants,set())
    if determinism is None or shader is None or barrier is None or entry is None or not selected: return []
    return [f"{determinism}\n{shader.replace('__DD_TWO_PROD_CALL__',choice).replace('__DD_BARRIER_BODY__',barrier)}\n{entry}" for choice in selected]

def _include_variants(expression, path, text, before, constants):
    # A conditional can select two assemblies, each with several shader parts.
    conditional = re.match(r"if\s+[A-Za-z_]\w*\s*\{", expression)
    if conditional:
        left, cursor = _balanced(expression, conditional.end() - 1, "{", "}")
        alternate = re.match(r"\s*else\s*\{", expression[cursor:])
        if not alternate:
            return []
        right, end = _balanced(expression, cursor + alternate.end() - 1, "{", "}")
        sources = [_resolve(branch, path, text, before, constants, set()) for branch in (left, right)]
        return sources if end == len(expression) and all(source is not None for source in sources) else []
    variants = []
    for included in re.finditer(r'include_str!\(\s*"([^"]+\.wgsl)"\s*\)', expression):
        variant = _resolve(included.group(0), path, text, before, constants, set())
        if variant is not None:
            variants.append(variant)
    return variants


# ---------------------------------------------------------------------------
# Callable wrappers. A shader constructor may receive its WGSL through a
# function or method parameter, a `let NAME = |...|` closure parameter or a
# `macro_rules!` metavariable. Each wrapper is expanded at every live use; a
# use the analyzer cannot read is reported as unresolved, never skipped.
# ---------------------------------------------------------------------------

def _strip_comments(text:str)->str:
    """Blank `//` and `/* */` comments outside string literals, preserving offsets."""
    out=list(text); quote=False; index=0
    while index<len(text):
        char=text[index]
        if quote:
            if char=="\\": index+=2; continue
            if char=='"': quote=False
            index+=1; continue
        if char=='"': quote=True; index+=1; continue
        if text.startswith("//",index):
            end=text.find("\n",index); end=len(text) if end<0 else end
            for position in range(index,end): out[position]=" "
            index=end; continue
        if text.startswith("/*",index):
            end=text.find("*/",index+2); end=len(text) if end<0 else end+2
            for position in range(index,end):
                if out[position]!="\n": out[position]=" "
            index=end; continue
        index+=1
    return "".join(out)

def _split_top(value:str,separators:str)->list[str]:
    """Split at depth zero on any separator; strings and brackets are opaque."""
    parts=[]; start=0; depth=0; quote=False; index=0
    while index<len(value):
        char=value[index]
        if quote:
            if char=="\\": index+=2; continue
            if char=='"': quote=False
        elif char=='"': quote=True
        elif char in "([{": depth+=1
        elif char in ")]}": depth-=1
        elif char in separators and depth==0: parts.append(value[start:index].strip()); start=index+1
        index+=1
    parts.append(value[start:].strip())
    return parts

def _expression_end(text:str,start:int,terminators:str)->int:
    """Index of the first depth-zero terminator, or of an unmatched closing bracket."""
    depth=0; quote=False; index=start
    while index<len(text):
        char=text[index]
        if quote:
            if char=="\\": index+=2; continue
            if char=='"': quote=False
        elif char=='"': quote=True
        elif char in "([{": depth+=1
        elif char in ")]}":
            if depth==0: return index
            depth-=1
        elif char in terminators and depth==0: return index
        index+=1
    return len(text)

def _param_names(parameters:str)->list[str|None]:
    names=[]
    for parameter in _split_args(parameters):
        found=re.fullmatch(r"(?:mut\s+)?([A-Za-z_]\w*)\s*(?::.*)?",parameter,re.S)
        names.append(found.group(1) if found else None)
    return names

def _closure_spans(text:str)->list[dict[str,Any]]:
    spans=[]
    for match in re.finditer(r"\blet\s+(?:mut\s+)?([A-Za-z_]\w*)\s*=\s*(?:move\s+)?\|",text):
        opening=match.end()-1; depth=0; index=opening+1
        while index<len(text):
            char=text[index]
            if char in "([{<": depth+=1
            elif char in ")]}>" and not (char==">" and text[index-1]=="-"): depth-=1
            elif char=="|" and depth==0: break
            index+=1
        else: continue
        parameters=text[opening+1:index]; body_start=index+1
        while body_start<len(text) and text[body_start].isspace(): body_start+=1
        if text.startswith("{",body_start):
            try: _,body_end=_balanced(text,body_start,"{","}")
            except ValueError: continue
        else: body_end=_expression_end(text,body_start,";")
        spans.append({"kind":"closure","name":match.group(1),"start":match.start(),"parameters":parameters,
                      "names":_param_names(parameters),"body_start":body_start,"body_end":body_end})
    return spans

def _macro_spans(text:str)->list[dict[str,Any]]:
    spans=[]
    for match in re.finditer(r"\bmacro_rules!\s*([A-Za-z_]\w*)\s*\{",text):
        opening=text.find("{",match.start())
        try: _,definition_end=_balanced(text,opening,"{","}")
        except ValueError: continue
        index=opening+1
        while True:
            while index<definition_end and (text[index].isspace() or text[index]==";"): index+=1
            if index>=definition_end-1 or text[index] not in "([{": break
            pairs={"(":")","[":"]","{":"}"}
            try:
                matcher,after=_balanced(text,index,text[index],pairs[text[index]])
                arrow=text.index("=>",after); body_start=arrow+2
                while text[body_start].isspace(): body_start+=1
                _,body_end=_balanced(text,body_start,text[body_start],pairs[text[body_start]])
            except (ValueError,KeyError): break
            spans.append({"kind":"macro","name":match.group(1),"start":match.start(),"matcher":matcher,
                          "body_start":body_start,"body_end":body_end,"definition_end":definition_end})
            index=body_end
    return spans

def _callable_spans(text:str)->list[dict[str,Any]]:
    functions=[dict(span,kind="fn",names=_param_names(span["parameters"])) for span in _function_spans(text)]
    return functions+_closure_spans(text)+_macro_spans(text)

def _enclosing(spans:list[dict[str,Any]],position:int,kinds:tuple[str,...]=("fn","closure","macro"))->list[dict[str,Any]]:
    """Callables containing `position`, innermost first."""
    # Expression-bodied closures start at their first token, so the start is inclusive.
    found=[span for span in spans if span["kind"] in kinds and span["body_start"]<=position<span["body_end"]]
    return sorted(found,key=lambda span:span["body_end"]-span["body_start"])

def _wrapper_for(path:Path,relative:str,text:str,spans:list[dict[str,Any]],position:int,expression:str,label:str)->dict[str,Any]|None:
    """The wrapper whose parameter supplies `expression` at `position`, if any."""
    bare=expression.strip().lstrip("&").strip().removesuffix(".into()")
    for span in _enclosing(spans,position):
        if span["kind"]=="macro":
            variable=re.fullmatch(r"\$([A-Za-z_]\w*)",bare)
            if variable and re.search(r"\$"+re.escape(variable.group(1))+r"\s*:\s*\w+",span["matcher"]):
                return {"kind":"macro","path":path,"relative":relative,"function":span["name"],"variable":variable.group(1),
                        "matcher":span["matcher"],"definition":(span["start"],span["definition_end"])}
            continue
        if not re.fullmatch(r"[A-Za-z_]\w*",bare) or bare not in span["names"]: continue
        index=span["names"].index(bare)
        parents=[outer for outer in _enclosing(spans,span["start"],("fn",)) if outer is not span]
        parent=parents[0] if parents else None
        if span["kind"]=="closure":
            if parent is None: return None
            return {"kind":"closure","path":path,"relative":relative,"function":span["name"],"source_parameter_index":index,
                    "scope":(span["body_end"],parent["body_end"])}
        method=bool(re.match(r"\s*&?\s*(?:'\w+\s+)?(?:mut\s+)?self\b",span["parameters"]))
        return {"kind":"fn","path":path,"relative":relative,"function":span["name"],"source_parameter_index":index,"method":method,
                "scope":(parent["body_start"],parent["body_end"]) if parent else None}
    return None

def _repeat_calls_arguments(body:str,function:str)->list[list[str]]|None:
    """Argument lists that `repeat_calls! { bind|run [function NAME]; ... }` passes to NAME."""
    header = re.match(r"\s*(bind|run)\s*\[\s*function\s+(?:[A-Za-z_]\w*::)*" + re.escape(function) + r"\b", body)
    if not header: return None
    cursor = header.end()
    shared = {"before": [], "after": []}
    options = re.match(r"\s*;", body[cursor:])
    if options:
        cursor += options.end()
        for side in shared:
            section = re.match(r"\s*" + side + r"\s*\(", body[cursor:])
            if section:
                arguments, cursor = _balanced(body, cursor + section.end() - 1)
                shared[side] = _split_args(arguments)
    tail = re.match(r"\s*\]\s*;", body[cursor:])
    if not tail: return None
    calls=[]
    for item in _split_top(body[cursor + tail.end():],","):
        if not item: continue
        if header.group(1)=="bind":
            entry=re.match(r"[A-Za-z_]\w*\s*(?::[^=]+)?=>\s*\(",item)
            if not entry: return None
            arguments,end=_balanced(item,entry.end()-1)
        else:
            if not item.startswith("("): return None
            arguments,end=_balanced(item,0)
        if item[end:].strip(): return None
        calls.append([*shared["before"], *_split_args(arguments), *shared["after"]])
    return calls

def _macro_arguments(matcher:str,invocation:str,variable:str)->list[str]|None:
    """Fragments bound to `$variable` by one macro invocation."""
    matcher=_strip_comments(matcher); invocation=_strip_comments(invocation)
    if "$(" in re.sub(r"\$\(\s*[,;]\s*\)\s*[?*+]","",matcher):
        key=re.search(r"([A-Za-z_]\w*)\s*:\s*\$"+re.escape(variable)+r"\s*:\s*expr\b",matcher)
        if not key: return None
        values=[]
        for found in re.finditer(r"\b"+re.escape(key.group(1))+r"\s*:",invocation):
            end=_expression_end(invocation,found.end(),",")
            values.append(invocation[found.end():end].strip())
        first=re.search(r"([A-Za-z_]\w*)\s*:\s*\$[A-Za-z_]\w*\s*:",matcher)
        if not values or (first and len(re.findall(r"\b"+re.escape(first.group(1))+r"\s*:",invocation))!=len(values)): return None
        return values
    pattern=[segment for segment in _split_top(re.sub(r"\$\(\s*[,;]\s*\)\s*[?*+]","",matcher),",;") if segment]
    values=[segment for segment in _split_top(invocation,",;") if segment]
    if len(pattern)!=len(values): return None
    for template,value in zip(pattern,values):
        bound=re.fullmatch(r"(.*?)\$"+re.escape(variable)+r"\s*:\s*\w+",template,re.S)
        if bound is None: continue
        prefix=bound.group(1).split()
        if prefix:
            literal=re.match(r"\s*".join(re.escape(token) for token in prefix),value)
            if literal is None: return None
            value=value[literal.end():].strip()
        return [value]
    return None

def _wrapper_calls(spec:dict[str,Any],rust:dict[Path,str],repo_root:Path,test_ranges,spans_of=None)->list[tuple[Path,str,int,str,list[str]|str]]:
    """(path, text, position, label, source expressions or an error) for each live use of a wrapper."""
    calls=[]
    def label_at(path,text,position,name): return f"{path.relative_to(repo_root).as_posix()}:{text.count(chr(10),0,position)+1}:{name}"
    name=spec["function"]
    if spec["kind"]=="macro":
        text=rust[spec["path"]]; start,end=spec["definition"]
        for use in re.finditer(r"\b"+re.escape(name)+r"!\s*([\(\[\{])",text):
            if start<=use.start()<end or use.start()<start: continue
            if any(a<=use.start()<b for a,b in test_ranges(text)): continue
            opening=use.end()-1; pairs={"(":")","[":"]","{":"}"}
            label=label_at(spec["path"],text,use.start(),name+"!")
            try: body,_=_balanced(text,opening,text[opening],pairs[text[opening]])
            except ValueError: calls.append((spec["path"],text,use.start(),label,"unterminated macro invocation")); continue
            values=_macro_arguments(spec["matcher"],body,spec["variable"])
            calls.append((spec["path"],text,use.start(),label,values if values is not None else f"macro fragment ${spec['variable']} is not readable"))
        return calls
    if spec["kind"]=="closure":
        text=rust[spec["path"]]; start,end=spec["scope"]
        shadow=re.search(r"\blet\s+(?:mut\s+)?"+re.escape(name)+r"\b",text[start:end])
        if shadow: end=start+shadow.start()
        accounted=set()
        for use in re.finditer(r"\brepeat_calls!\s*([\(\{])",text[start:end]):
            opening=start+use.end()-1
            try: body,_=_balanced(text,opening,text[opening],")" if text[opening]=="(" else "}")
            except ValueError: continue
            references=[m.start() for m in re.finditer(r"\b"+re.escape(name)+r"\b",body)]
            if not references: continue
            label=label_at(spec["path"],text,start+use.start(),"repeat_calls!")
            arguments=_repeat_calls_arguments(_strip_comments(body),name)
            for reference in references: accounted.add(opening+1+reference)
            if arguments is None: calls.append((spec["path"],text,start+use.start(),label,f"closure {name} passed to an unreadable repeat_calls! form")); continue
            index=spec["source_parameter_index"]
            for number,values in enumerate(arguments):
                if index>=len(values): calls.append((spec["path"],text,start+use.start(),f"{label}#{number}","missing closure source argument")); continue
                calls.append((spec["path"],text,start+use.start(),f"{label}#{number}",[values[index]]))
        # Another callable may rebind the name as its own parameter.
        rebinding=[(span["start"],span["body_end"]) for span in (spans_of(spec["path"]) if spans_of else [])
                   if span["kind"] in ("fn","closure") and start<=span["start"]<end and name in span["names"]]
        for use in re.finditer(r"\b"+re.escape(name)+r"\b",text[start:end]):
            position=start+use.start()
            if position in accounted or any(a<=position<b for a,b in test_ranges(text)): continue
            if any(a<=position<b for a,b in rebinding): continue
            if re.match(r"\s*:(?!:)",text[position+len(name):]): continue
            after=re.match(r"\s*\(",text[position+len(name):])
            before=text[max(0,position-2):position]
            if not after or before.endswith(".") or before.endswith("::"):
                calls.append((spec["path"],text,position,label_at(spec["path"],text,position,name),f"closure {name} used other than by a direct call")); continue
            try: body,_=_balanced(text,position+len(name)+after.end()-1)
            except ValueError: calls.append((spec["path"],text,position,label_at(spec["path"],text,position,name),"unterminated closure call")); continue
            values=_split_args(body); index=spec["source_parameter_index"]
            label=label_at(spec["path"],text,position,name)
            calls.append((spec["path"],text,position,label,[values[index]] if index<len(values) else "missing closure source argument"))
        return calls
    defined=len(_RUST_FUNCTIONS.get(name,[]))
    candidate_paths=list(rust) if name=="create_labeled_shader_module" or defined==1 else [spec["path"]]
    repeated = re.compile(
        r"\brepeat_calls!\s*([({])\s*(?:bind|run)\s*\[\s*function\s+(?:[A-Za-z_]\w*::)*"
        + re.escape(name) + r"\b"
    )
    for path in candidate_paths:
        if path.stem.endswith("tests"): continue
        text=rust[path]; ranges=test_ranges(text)
        for use in repeated.finditer(text):
            position = use.start()
            if any(start <= position < end for start, end in ranges):
                continue
            label = label_at(path, text, position, "repeat_calls!")
            opening = use.start(1)
            left = use[1]
            try:
                body, _ = _balanced(text, opening, left, ")" if left == "(" else "}")
                arguments = _repeat_calls_arguments(_strip_comments(body), name)
            except ValueError:
                arguments = None
            if not arguments:
                calls.append((path, text, position, label, f"{name} in an unreadable repeat_calls! form"))
                continue
            index = spec["source_parameter_index"]
            for number, values in enumerate(arguments):
                source = [values[index]] if index < len(values) else "missing wrapper source argument"
                calls.append((path, text, position, f"{label}#{number}", source))
        for use in re.finditer(r"\b"+re.escape(name)+r"\s*\(",text):
            if any(a<=use.start()<b for a,b in ranges): continue
            if re.search(r"\bfn\s+$",text[max(0,use.start()-12):use.start()]): continue
            if path==spec["path"] and spec.get("scope") and not spec["scope"][0]<use.start()<spec["scope"][1]: continue
            label=label_at(path,text,use.start(),name)
            try: body,_=_balanced(text,text.find("(",use.start()))
            except ValueError: calls.append((path,text,use.start(),label,"unterminated wrapper call")); continue
            values=_split_args(body); index=spec["source_parameter_index"]
            if spec.get("method") and re.search(r"\.\s*$",text[max(0,use.start()-8):use.start()]): index-=1
            calls.append((path,text,use.start(),label,[values[index]] if 0<=index<len(values) else "missing wrapper source argument"))
    return calls


def _naga_analyze(assemblies:dict[str,str])->tuple[int,list[str]]:
    if not assemblies: return 0,[]
    with tempfile.TemporaryDirectory(prefix="nephele-naga-") as directory:
        root=Path(directory); src=root/"src"; src.mkdir()
        (root/"Cargo.toml").write_text('[package]\nname="nephele_naga_check"\nversion="0.0.0"\nedition="2021"\n[dependencies]\nnaga={version="=0.19.2",features=["wgsl-in"]}\n',encoding="utf-8")
        (src/"main.rs").write_text(r'''use naga::{Expression,ShaderStage,Statement}; use std::{collections::HashSet,env,fs};
fn calls(block:&naga::Block,out:&mut Vec<naga::Handle<naga::Function>>){for statement in block{match statement{Statement::Block(v)=>calls(v,out),Statement::If{accept,reject,..}=>{calls(accept,out);calls(reject,out)},Statement::Switch{cases,..}=>for case in cases{calls(&case.body,out)},Statement::Loop{body,continuing,..}=>{calls(body,out);calls(continuing,out)},Statement::Call{function,..}=>out.push(*function),_=>{}}}}
fn main(){std::thread::spawn(validate_sources).join().unwrap();}
fn validate_sources() {
    let count: usize = env::args().nth(1).unwrap().parse().unwrap();
    for index in 0..count {
        let file = format!("assembly-{index}.wgsl");
        eprintln!("NEPHELE_NAGA_FILE={file}");
        let source = fs::read_to_string(&file).unwrap();
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|err| panic!("{file}: {}", err.emit_to_string(&source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module).unwrap_or_else(|err| panic!("{file}: {err:?}"));
        for entry in &module.entry_points {
            if entry.stage != ShaderStage::Compute {
                continue;
            }
            if entry.function.expressions.iter().any(|(_, expr)| matches!(expr, Expression::ImageSample { depth_ref: Some(_), .. })) {
                panic!("{file}: compute {} compare", entry.name);
            }
            let mut pending = Vec::new();
            calls(&entry.function.body, &mut pending);
            let mut seen = HashSet::new();
            while let Some(handle) = pending.pop() {
                if !seen.insert(handle) {
                    continue;
                }
                let function = &module.functions[handle];
                if function.expressions.iter().any(|(_, expr)| matches!(expr, Expression::ImageSample { depth_ref: Some(_), .. })) {
                    panic!("{file}: compute {} compare", entry.name);
                }
                calls(&function.body, &mut pending);
            }
        }
    }
}''',encoding="utf-8")
        ordered = sorted(assemblies.items())
        for index, (_, source) in enumerate(ordered):
            (root / f"assembly-{index}.wgsl").write_text(source, encoding="utf-8")
        # A fixed-size argument list keeps the complete inventory below the Windows command-line limit.
        completed=subprocess.run(["cargo","run","--offline","--quiet","--manifest-path",str(root/"Cargo.toml"),"--",str(len(ordered))],cwd=root,capture_output=True,text=True)
        if completed.returncode:
            output=(completed.stderr or completed.stdout)[-4000:]; matches=re.findall(r"assembly-(\d+)\.wgsl",output); index=int(matches[-1]) if matches else None; label=ordered[index][0] if index is not None and index<len(ordered) else "unknown"
            raise ValueError(f"Naga assembly parse/call-graph failure for {label}: {output}")
    return len(ordered),sorted(assemblies)

def analyze_shaders(repo_root:Path)->dict[str,Any]:
    repo_root=repo_root.resolve(); wgsl_paths=sorted(_tracked(repo_root,("src/*.wgsl","src/**/*.wgsl"))); rust_paths=sorted(_tracked(repo_root,("src/*.rs","src/**/*.rs")))
    if not wgsl_paths: raise ValueError("no tracked production WGSL shaders found")
    all_wgsl={path.resolve() for path in wgsl_paths}; all_tracked_wgsl={path.resolve() for path in _tracked(repo_root,("*.wgsl","**/*.wgsl"))}; constants={}; rust={}
    for path in rust_paths:
        text=path.read_text(encoding="utf-8"); rust[path]=text
        for match in re.finditer(r"\b(?:const|static)\s+([A-Za-z_]\w*)(?:\s*:[^=;]+)?\s*=",text):
            expression=_assignment(text,match.group(1),len(text))
            if expression is not None: constants[match.group(1)]=(path,text,expression)
    _RUST_FUNCTIONS.clear()
    for path,text in rust.items():
        for match in re.finditer(r"\bfn\s+([A-Za-z_]\w*)\s*\(",text):
            opening=text.find("(",match.start())
            try: _,after_parameters=_balanced(text,opening); opening_body=text.find("{",after_parameters); body,_=_balanced(text,opening_body,"{","}")
            except ValueError: continue
            _RUST_FUNCTIONS.setdefault(match.group(1),[]).append((path,text,body))
    builder_sources = {}
    if (repo_root/"src/terrain/renderer/interactive/shaders.rs").is_file():
        from scripts.nephele_shader_builders import execute_builders, builder_variants
        builder_sources = execute_builders(repo_root, _balanced, _assignment)
    def executed_variants(expression, path, text, before):
        return builder_variants(expression,path,text,before,_assignment,builder_sources,_balanced,_split_args) if builder_sources else []
    span_cache={}
    def spans_of(path):
        if path not in span_cache: span_cache[path]=_callable_spans(rust[path])
        return span_cache[path]
    include_edges=[]; embedded_sources={}; shader_source_files=[]; naga_files=[]; construction_files=set(); wrapper_specs={}; wrapper_calls=set(); wrapper_delegations=[]; self_naga=[]; sites=[]; assemblies={}; unresolved=[]
    for path,text in rust.items():
        relative=path.relative_to(repo_root).as_posix()
        test_ranges=_cfg_test_ranges(text)
        if "ShaderSource::Wgsl" in text: shader_source_files.append(relative)
        if "naga::front::wgsl::parse_str" in text: naga_files.append(relative)
        for match in re.finditer(r'include_str!\(\s*"([^"]+\.wgsl)"\s*\)',text):
            target=(path.parent/match.group(1)).resolve()
            if target not in all_wgsl and "/shaders/" in match.group(1): target=(repo_root/"src/shaders"/match.group(1).split("/shaders/",1)[1]).resolve()
            if target in all_tracked_wgsl and target not in all_wgsl: continue
            if target not in all_wgsl: raise ValueError(f"{relative}: WGSL include is not tracked: {match.group(1)}")
            include_edges.append({"rust":relative,"wgsl":target.relative_to(repo_root).as_posix()})
        for index,match in enumerate(re.finditer(r'r(?P<marks>#{0,8})"(?P<body>.*?)"(?P=marks)',text,re.DOTALL),1):
            if STAGE_RE.search(match.group("body")): embedded_sources[f"{relative}::embedded-wgsl-{index}"]=match.group("body")
        for name in CONSTRUCTOR_NAMES:
            if path.stem.endswith("tests"): continue
            for match in re.finditer(rf"\b{re.escape(name)}\s*\(",text):
                if any(start<=match.start()<end for start,end in test_ranges): continue
                if re.search(r"\bfn\s+$",text[max(0,match.start()-12):match.start()]): continue
                try: body,_=_balanced(text,text.find("(",match.start()))
                except ValueError: unresolved.append(f"{relative}:{text.count(chr(10),0,match.start())+1}:unterminated"); continue
                args=_split_args(body); expression=None
                if name=="create_labeled_shader_module" and len(args)>=3: expression=args[2]
                elif name=="create_shader_module":
                    found=re.search(r"\bsource\s*:\s*(?:wgpu::)?ShaderSource::Wgsl\s*\(",body)
                    if found:
                        inner_start=body.find("(",found.start()); expression,_=_balanced(body,inner_start)
                if expression is None: continue
                construction_files.add(relative); line=text.count("\n",0,match.start())+1; label=f"{relative}:{line}:{name}"; sites.append(label)
                bare=expression.strip().lstrip("&").removesuffix(".into()")
                registry=relative=="src/core/shader_registry.rs"
                spec=_wrapper_for(path,relative,text,spans_of(path),match.start(),"source" if registry else expression,label)
                if registry and (spec is None or spec["kind"]!="fn"): unresolved.append(f"{label}:wrapper source parameter is not identifiable"); continue
                if spec is not None:
                    wrapper_specs[label]=spec
                    continue
                executed = executed_variants(expression,path,text,match.start())
                if executed:
                    for index,source in enumerate(executed): assemblies[f"{label}#executed-builder-{index}"]=source
                    continue
                resolved=_resolve(expression,path,text,match.start(),constants,set())
                assignment=_assignment(text,bare,match.start()) if re.fullmatch(r"[A-Za-z_]\w*",bare) else None
                if resolved is None and assignment and "include_str!" in assignment:
                    variants = _include_variants(assignment, path, text, match.start(), constants)
                    if variants:
                        for index,variant in enumerate(variants): assemblies[f"{label}#variant-{index}"]=variant
                        continue
                if resolved is None and re.fullmatch(r"[A-Za-z_]\w*",bare):
                    start=max(text.rfind("fn ",0,match.start()),0); preceding=text[start:match.start()]
                    if re.search(rf"naga::front::wgsl::parse_str\s*\(\s*&?{re.escape(bare)}\s*\)",preceding):
                        variants=_locally_assembled_variants(path,text,assignment or "",constants)
                        if variants:
                            for index,variant in enumerate(variants): assemblies[f"{label}#locally-parsed-variant-{index}"]=variant
                        else: self_naga.append(label)
                        continue
                if resolved is None: unresolved.append(f"{label}:{' '.join(expression.split())[:160]}")
                else: assemblies[label]=resolved
    wrapper_sites=set(wrapper_specs); wrapper_uses={label:0 for label in wrapper_specs}
    pending_wrappers=list(wrapper_specs.items())
    while pending_wrappers:
        wrapper_label,spec=pending_wrappers.pop(0)
        for caller_path,caller_text,position,call_label,expressions in _wrapper_calls(spec,rust,repo_root,_cfg_test_ranges,spans_of):
            wrapper_uses[wrapper_label]+=1
            if isinstance(expressions,str): unresolved.append(f"{call_label}:{expressions}"); continue
            caller_relative=caller_path.relative_to(repo_root).as_posix()
            for expression_index,expression in enumerate(expressions):
                use_label=call_label if len(expressions)==1 else f"{call_label}#{expression_index}"
                executed = executed_variants(expression,caller_path,caller_text,position)
                if executed:
                    for index,source in enumerate(executed):
                        assemblies[f"{wrapper_label}<-{use_label}#executed-builder-{index}"]=source
                    wrapper_calls.add(f"{wrapper_label}<-{use_label}")
                    continue
                resolved=_resolve(expression,caller_path,caller_text,position,constants,set())
                if resolved is not None:
                    assemblies[f"{wrapper_label}<-{use_label}"]=resolved; wrapper_calls.add(f"{wrapper_label}<-{use_label}"); continue
                bare=expression.strip().lstrip("&").removesuffix(".into()"); assignment=_assignment(caller_text,bare,position) if re.fullmatch(r"[A-Za-z_]\w*",bare) else None
                variants = (
                    _include_variants(assignment, caller_path, caller_text, position, constants)
                    if assignment and "include_str!" in assignment else []
                )
                if variants:
                    for variant_index,variant in enumerate(variants):
                        assemblies[f"{wrapper_label}<-{use_label}#variant-{variant_index}"]=variant; wrapper_calls.add(f"{wrapper_label}<-{use_label}")
                    continue
                if assignment and re.fullmatch(r"[A-Za-z_]\w*",bare):
                    local_variants=_locally_assembled_variants(caller_path,caller_text,assignment,constants)
                    if local_variants:
                        for variant_index,variant in enumerate(local_variants):
                            assemblies[f"{wrapper_label}<-{use_label}#locally-parsed-variant-{variant_index}"]=variant; wrapper_calls.add(f"{wrapper_label}<-{use_label}")
                        continue
                if use_label in wrapper_sites:
                    wrapper_delegations.append((wrapper_label,use_label)); continue
                forwarded=_wrapper_for(caller_path,caller_relative,caller_text,spans_of(caller_path),position,expression,use_label)
                if forwarded is not None:
                    wrapper_specs[use_label]=forwarded; wrapper_sites.add(use_label); wrapper_uses[use_label]=0
                    pending_wrappers.append((use_label,forwarded)); wrapper_delegations.append((wrapper_label,use_label)); continue
                unresolved.append(f"{use_label}:unresolved wrapper source argument {' '.join(expression.split())[:160]}")
    for wrapper_label,uses in wrapper_uses.items():
        if not uses: unresolved.append(f"{wrapper_label}:wrapper {wrapper_specs[wrapper_label]['function']} has no live use")
    resolved_delegations=set(); changed=True
    while changed:
        changed=False
        for wrapper_label,delegated_wrapper in wrapper_delegations:
            expanded=[(label,source) for label,source in list(assemblies.items()) if label.startswith(delegated_wrapper+"<-")]
            if not expanded: continue
            resolved_delegations.add((wrapper_label,delegated_wrapper)); wrapper_calls.add(f"{wrapper_label}<-{delegated_wrapper}")
            for label,source in expanded:
                key=f"{wrapper_label}<-{label}"
                if key not in assemblies: assemblies[key]=source; changed=True
    for wrapper_label,delegated_wrapper in wrapper_delegations:
        if (wrapper_label,delegated_wrapper) not in resolved_delegations:
            unresolved.append(f"{wrapper_label}<-{delegated_wrapper}:wrapper delegation has no resolved live caller")
    for builder, variants in builder_sources.items():
        for index,source in enumerate(variants): assemblies[f"executed-rust-builder::{builder}::{index}"]=source
    if unresolved: raise ValueError("unresolved production shader source expressions: "+"; ".join(sorted(unresolved)))
    naga_count,naga_labels=_naga_analyze(assemblies) if (repo_root/"Cargo.toml").is_file() else (0,[])
    sources={path.relative_to(repo_root).as_posix():path.read_text(encoding="utf-8") for path in wgsl_paths}; sources.update(assemblies); sources.update(embedded_sources); violations=[]; stale=0
    for label,source in sources.items():
        stale+=len(STALE_RE.findall(source)); records=_functions(source,label)
        for name,record in records.items():
            if not record["compute"]: continue
            pending=[name]; seen=set()
            while pending:
                current=pending.pop()
                if current in seen or current not in records: continue
                seen.add(current); entry=records[current]
                if entry["compare"]: violations.append(f"{label}::{name}"); break
                pending.extend(entry["calls"])
    return {"schema":"forge3d.nephele.gate5_static/5","analysis_engine":"exact-wrapper-expanded-rust-source-resolution-plus-naga-ir-call-graph-v4","tracked_wgsl_files":[path.relative_to(repo_root).as_posix() for path in wgsl_paths],"rust_wgsl_include_edges":sorted(include_edges,key=lambda value:(value["rust"],value["wgsl"])),"rust_shader_source_files":sorted(set(shader_source_files)),"rust_dynamic_registry_files":sorted({spec["relative"] for spec in wrapper_specs.values()}),"rust_shader_construction_files":sorted(construction_files),"rust_shader_construction_wrappers":sorted(wrapper_specs),"rust_shader_wrapper_invocations":sorted(wrapper_calls),"rust_self_naga_validated_constructions":sorted(self_naga),"rust_shader_construction_expressions":sorted(sites),"resolved_source_sha256":{label:hashlib.sha256(source.encode()).hexdigest() for label,source in sorted(assemblies.items())},"unresolved_source_expressions":sorted(unresolved),"embedded_rust_wgsl_sources":sorted(embedded_sources),"naga_parser_contract_files":sorted(set(naga_files)),"executed_assembled_naga_contracts":naga_labels,"naga_validated_assemblies":naga_count,"compute_entry_texture_sample_compare_calls":len(set(violations)),"violating_compute_entries":sorted(set(violations)),"stale_disabled_shadow_comments":stale}
