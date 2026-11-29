"""Inventory direct raster saves in the Git worktree and check their reviewed dispositions."""
from __future__ import annotations

import argparse
import ast
import csv
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "tests/fixtures/signum_direct_writers.tsv"
METHODS = {"save", "savefig", "imsave", "imwrite", "print_png", "print_figure"}
RUST = re.compile(r"(?:\.\s*(?:save|save_with_format|write_to|write_image)|\b(?:image::save_buffer(?:_with_format)?|PngEncoder::new(?:_with_quality)?|png::Encoder::new))\s*\(")


def python_calls(source, filename):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source, filename=filename)
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in METHODS:
                    aliases[alias.asname or alias.name] = alias.name
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        func = call.func
        if isinstance(func, ast.Attribute):
            name = func.attr
        elif isinstance(func, ast.Name):
            name = aliases.get(func.id)
        else:
            continue
        if name not in METHODS or ast.unparse(func) in {"np.save", "numpy.save"}:
            continue
        owner = parents.get(call)
        while owner is not None and not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
            owner = parents.get(owner)
        yield owner.name if owner else "<module>", ast.unparse(call)


def rust_calls(source):
    scope = "<module>"
    end = 0
    for match in RUST.finditer(source):
        for name in re.findall(r"\bfn\s+(\w+)\s*\(", source[end:match.start()]):
            scope = name
        end = match.end()
        depth = 1
        while end < len(source) and depth:
            depth += (source[end] == "(") - (source[end] == ")")
            end += 1
        yield scope, " ".join(source[match.start():end].split())


def inventory():
    names = subprocess.check_output(
        ["git", "ls-files", "-coz", "--exclude-standard", "--", "*.py", "*.rs"], cwd=ROOT,
    ).decode().split("\0")
    result = Counter()
    for name in sorted(set(filter(None, names))):
        path = ROOT / name
        if not path.is_file():
            continue
        data = path.read_bytes()
        if not any(token in data for token in (b"save", b"imwrite", b"print_", b"write_to", b"write_image", b"Encoder")):
            continue
        calls = python_calls(data, name) if name.endswith(".py") else rust_calls(data.decode("utf-8"))
        result.update((name, scope, expression) for scope, expression in calls)
    return result


def reviewed():
    with REVIEW.open(encoding="utf-8", newline="") as stream:
        return Counter({(r["file"], r["function"], r["expression"]): int(r["count"])
                        for r in csv.DictReader(stream, delimiter="\t")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="print current direct calls as TSV")
    args = parser.parse_args()
    found = inventory()
    if args.list:
        writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        writer.writerow(("file", "function", "expression", "count"))
        for key, count in sorted(found.items()):
            writer.writerow((*key, count))
        return 0
    expected = reviewed()
    for label, delta in (("Needs review", found - expected), ("Stale record", expected - found)):
        for (file, function, expression), count in sorted(delta.items()):
            print(f"{label}: {file} {function} {expression} ({count})")
    if found == expected:
        print(f"{found.total()} reviewed direct calls in {len({key[0] for key in found})} files")
    return int(found != expected)


if __name__ == "__main__":
    raise SystemExit(main())
