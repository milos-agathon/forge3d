# python/forge3d/style_expressions.py
"""Mapbox Style Spec expression evaluation.

Supported expression families include ``interpolate``, ``step``, ``match``,
``get``, ``coalesce``, arithmetic operators, comparisons, and logic operators
such as ``all``, ``any``, and ``case``.
"""

from __future__ import annotations

import math
import operator as _op
from functools import partial as _partial
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class EvalContext:
    """Expression evaluation context."""
    properties: dict[str, Any] = field(default_factory=dict)
    zoom: float = 10.0
    geometry_type: Optional[str] = None


def evaluate(expr: Any, ctx: EvalContext) -> Any:
    """Evaluate a Mapbox expression.
    
    Args:
        expr: Expression value (literal or array expression).
        ctx: Evaluation context with properties and zoom.
    
    Returns:
        Evaluated result, or None if evaluation fails.
    """
    if expr is None:
        return None
    if isinstance(expr, (bool, int, float, str)):
        return expr
    if isinstance(expr, list):
        return _evaluate_array(expr, ctx)
    return expr if isinstance(expr, dict) else None


def _evaluate_array(arr: list, ctx: EvalContext) -> Any:
    """Evaluate an array-based expression."""
    if not arr:
        return None
    
    op = arr[0]
    if not isinstance(op, str):
        return None
    
    if type(op) is str:
        evaluator = _OPERATORS.get(op)
    else:
        # A str subclass may define equality without a hash.
        evaluator = next((fn for name, fn in _OPERATORS.items() if op == name), None)
    return evaluator(arr, ctx) if evaluator is not None else None


def _eval_get(arr: list, ctx: EvalContext) -> Any:
    if len(arr) < 2:
        return None
    key = arr[1]
    return ctx.properties.get(key)


def _eval_has(arr: list, ctx: EvalContext) -> bool:
    if len(arr) < 2:
        return False
    key = arr[1]
    return key in ctx.properties


def _eval_at(arr: list, ctx: EvalContext) -> Any:
    if len(arr) < 3:
        return None
    index = evaluate(arr[1], ctx)
    array = evaluate(arr[2], ctx)
    if isinstance(index, (int, float)) and isinstance(array, list):
        idx = int(index)
        if 0 <= idx < len(array):
            return array[idx]
    return None


def _first_operand(arr: list, ctx: EvalContext) -> Any:
    return evaluate(arr[1], ctx) if len(arr) >= 2 else None


def _eval_length(arr: list, ctx: EvalContext) -> Optional[int]:
    val = _first_operand(arr, ctx)
    return len(val) if isinstance(val, (str, list)) else None


# Interpolation
def _eval_interpolate(arr: list, ctx: EvalContext) -> Any:
    if len(arr) < 5:
        return None
    
    interp_type = arr[1]
    input_expr = arr[2]
    input_val = evaluate(input_expr, ctx)
    
    if not isinstance(input_val, (int, float)):
        return None
    
    # Parse interpolation type
    is_exponential = False
    base = 1.0
    if isinstance(interp_type, list) and interp_type:
        if interp_type[0] == "exponential" and len(interp_type) > 1:
            is_exponential = True
            base = float(interp_type[1])
    
    # Parse stops
    stops = []
    for i in range(3, len(arr) - 1, 2):
        stop = arr[i]
        val = arr[i + 1]
        if isinstance(stop, (int, float)):
            stops.append((float(stop), val))
    
    if not stops:
        return None
    
    # Find surrounding stops
    if input_val <= stops[0][0]:
        return evaluate(stops[0][1], ctx)
    if input_val >= stops[-1][0]:
        return evaluate(stops[-1][1], ctx)
    
    for i in range(len(stops) - 1):
        stop_low, val_low = stops[i]
        stop_high, val_high = stops[i + 1]
        
        if stop_low <= input_val <= stop_high:
            range_size = stop_high - stop_low
            if range_size == 0:
                t = 0.0
            elif is_exponential and base != 1.0:
                t = (base ** (input_val - stop_low) - 1) / (base ** range_size - 1)
            else:
                t = (input_val - stop_low) / range_size
            
            return _interpolate_values(
                evaluate(val_low, ctx),
                evaluate(val_high, ctx),
                t
            )
    
    return None


def _interpolate_values(a: Any, b: Any, t: float) -> Any:
    """Interpolate between two values."""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a + (b - a) * t
    
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [_interpolate_values(va, vb, t) for va, vb in zip(a, b)]
    
    # Can't interpolate, return closest
    return a if t < 0.5 else b


def _eval_step(arr: list, ctx: EvalContext) -> Any:
    if len(arr) < 4:
        return None
    
    input_val = evaluate(arr[1], ctx)
    default = arr[2]
    
    if not isinstance(input_val, (int, float)):
        return evaluate(default, ctx)
    
    # Parse stops
    result = default
    for i in range(3, len(arr) - 1, 2):
        stop = arr[i]
        val = arr[i + 1]
        if isinstance(stop, (int, float)) and input_val >= stop:
            result = val
        else:
            break
    
    return evaluate(result, ctx)


def _select_branch(pairs, fallback, ctx, matches):
    for index in range(0, len(pairs) - 1, 2):
        if matches(pairs[index]):
            return evaluate(pairs[index + 1], ctx)
    return evaluate(fallback, ctx)


def _eval_match(arr: list, ctx: EvalContext) -> Any:
    if len(arr) < 4:
        return None
    value = evaluate(arr[1], ctx)

    def matches(label):
        return value in label if isinstance(label, list) else value == label

    return _select_branch(arr[2:-1], arr[-1], ctx, matches)


def _eval_case(arr: list, ctx: EvalContext) -> Any:
    if len(arr) < 3:
        return None
    return _select_branch(arr[1:-1], arr[-1], ctx, lambda condition: evaluate(condition, ctx))


def _eval_coalesce(arr: list, ctx: EvalContext) -> Any:
    for expr in arr[1:]:
        val = evaluate(expr, ctx)
        if val is not None:
            return val
    return None


# Comparison
def _equality(operation, missing, arr: list, ctx: EvalContext):
    return missing if len(arr) < 3 else operation(evaluate(arr[1], ctx), evaluate(arr[2], ctx))


def _numeric_pair(operation, arr: list, ctx: EvalContext, *, missing=None, nonzero=False):
    if len(arr) < 3:
        return missing
    left = evaluate(arr[1], ctx)
    right = evaluate(arr[2], ctx)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if not nonzero or right != 0:
            return operation(left, right)
    return missing


# Logic
def _eval_all(arr: list, ctx: EvalContext) -> bool:
    return all(evaluate(expr, ctx) for expr in arr[1:])


def _eval_any(arr: list, ctx: EvalContext) -> bool:
    return any(evaluate(expr, ctx) for expr in arr[1:])


def _eval_not(arr: list, ctx: EvalContext) -> bool:
    return not _first_operand(arr, ctx)


# Math
def _numeric_fold(operation, initial, arr: list, ctx: EvalContext):
    result = initial
    for expr in arr[1:]:
        value = evaluate(expr, ctx)
        if not isinstance(value, (int, float)):
            return None
        result = operation(result, value)
    return result


def _eval_sub(arr: list, ctx: EvalContext) -> Optional[float]:
    if len(arr) == 2:
        val = evaluate(arr[1], ctx)
        return -val if isinstance(val, (int, float)) else None
    return _numeric_pair(_op.sub, arr, ctx)


def _unary_number(operation, arr: list, ctx: EvalContext):
    value = _first_operand(arr, ctx)
    return operation(value) if isinstance(value, (int, float)) else None


def _extremum(operation, arr: list, ctx: EvalContext):
    values = []
    for expr in arr[1:]:
        value = evaluate(expr, ctx)
        if isinstance(value, (int, float)):
            values.append(value)
    return operation(values) if values else None


def _logarithm(operation, arr: list, ctx: EvalContext):
    value = _first_operand(arr, ctx)
    return operation(value) if isinstance(value, (int, float)) and value > 0 else None


def _eval_sqrt(arr: list, ctx: EvalContext) -> Optional[float]:
    val = _first_operand(arr, ctx)
    return math.sqrt(val) if isinstance(val, (int, float)) and val >= 0 else None


# String
def _eval_concat(arr: list, ctx: EvalContext) -> str:
    parts = []
    for expr in arr[1:]:
        val = evaluate(expr, ctx)
        parts.append(str(val) if val is not None else "")
    return "".join(parts)


def _string_case(method, arr: list, ctx: EvalContext) -> Optional[str]:
    value = _first_operand(arr, ctx)
    return method(value) if isinstance(value, str) else None


# Type conversion
def _eval_to_number(arr: list, ctx: EvalContext) -> Optional[float]:
    val = _first_operand(arr, ctx)
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val)
        except ValueError:
            return None
    return None


def _eval_to_string(arr: list, ctx: EvalContext) -> str:
    val = _first_operand(arr, ctx)
    return str(val) if val is not None else ""


def _eval_to_boolean(arr: list, ctx: EvalContext) -> bool:
    val = _first_operand(arr, ctx)
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    return len(val) > 0 if isinstance(val, str) else val is not None


def _eval_typeof(arr: list, ctx: EvalContext) -> str:
    val = _first_operand(arr, ctx)
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, (int, float)):
        return "number"
    if isinstance(val, str):
        return "string"
    if isinstance(val, list):
        return "array"
    return "object" if isinstance(val, dict) else "null"


# Color
def _eval_rgb(count, arr: list, ctx: EvalContext) -> Optional[tuple]:
    if len(arr) <= count:
        return None
    values = [evaluate(arr[i], ctx) for i in range(1, count + 1)]
    if not all(isinstance(value, (int, float)) for value in values):
        return None
    r, g, b = values[:3]
    alpha = values[3] if count == 4 else 1.0
    return r / 255.0, g / 255.0, b / 255.0, alpha


_OPERATORS = {
    # Property access
    "get": _eval_get,
    "has": _eval_has,
    "at": _eval_at,
    "length": _eval_length,
    # Interpolation
    "interpolate": _eval_interpolate,
    "interpolate-hcl": _eval_interpolate,
    "interpolate-lab": _eval_interpolate,
    "step": _eval_step,
    # Pattern matching
    "match": _eval_match,
    "case": _eval_case,
    "coalesce": _eval_coalesce,
    # Comparison
    "==": _partial(_equality, _op.eq, False),
    "!=": _partial(_equality, _op.ne, True),
    "<": _partial(_numeric_pair, _op.lt, missing=False),
    "<=": _partial(_numeric_pair, _op.le, missing=False),
    ">": _partial(_numeric_pair, _op.gt, missing=False),
    ">=": _partial(_numeric_pair, _op.ge, missing=False),
    # Logic
    "all": _eval_all,
    "any": _eval_any,
    "!": _eval_not,
    # Math
    "+": _partial(_numeric_fold, _op.iadd, 0.0),
    "-": _eval_sub,
    "*": _partial(_numeric_fold, _op.imul, 1.0),
    "/": _partial(_numeric_pair, _op.truediv, nonzero=True),
    "%": _partial(_numeric_pair, _op.mod, nonzero=True),
    "^": _partial(_numeric_pair, _op.pow),
    "abs": _partial(_unary_number, abs),
    "ceil": _partial(_unary_number, math.ceil),
    "floor": _partial(_unary_number, math.floor),
    "round": _partial(_unary_number, round),
    "min": _partial(_extremum, min),
    "max": _partial(_extremum, max),
    "ln": _partial(_logarithm, math.log),
    "log10": _partial(_logarithm, math.log10),
    "log2": _partial(_logarithm, math.log2),
    "sin": _partial(_unary_number, math.sin),
    "cos": _partial(_unary_number, math.cos),
    "tan": _partial(_unary_number, math.tan),
    "sqrt": _eval_sqrt,
    # String
    "concat": _eval_concat,
    "downcase": _partial(_string_case, _op.methodcaller("lower")),
    "upcase": _partial(_string_case, _op.methodcaller("upper")),
    # Type conversion
    "to-number": _eval_to_number,
    "to-string": _eval_to_string,
    "to-boolean": _eval_to_boolean,
    "typeof": _eval_typeof,
    # Color
    "rgb": _partial(_eval_rgb, 3),
    "rgba": _partial(_eval_rgb, 4),
    # Special
    "zoom": lambda arr, ctx: ctx.zoom,
    "geometry-type": lambda arr, ctx: ctx.geometry_type,
    "literal": lambda arr, ctx: arr[1] if len(arr) > 1 else None,
    # Property access
}


def evaluate_color(expr: Any, ctx: EvalContext) -> Optional[tuple[float, float, float, float]]:
    """Evaluate expression and return as RGBA color tuple."""
    from forge3d.style import parse_color
    
    result = evaluate(expr, ctx)
    
    if isinstance(result, str):
        return parse_color(result)
    
    if isinstance(result, (list, tuple)) and len(result) >= 3:
        r = float(result[0])
        g = float(result[1])
        b = float(result[2])
        a = float(result[3]) if len(result) > 3 else 1.0
        return (r, g, b, a)
    
    return None


def evaluate_number(expr: Any, ctx: EvalContext) -> Optional[float]:
    """Evaluate expression and return as number."""
    result = evaluate(expr, ctx)
    return float(result) if isinstance(result, (int, float)) else None
