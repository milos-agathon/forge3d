"""Typed, synchronous validation for viewer world-coordinate IPC payloads."""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence, TypeAlias

WorldPosition: TypeAlias = tuple[float, float, float]
VectorOverlayVertex: TypeAlias = tuple[float, float, float, float, float, float, float, int]
NormalizedExtent: TypeAlias = tuple[float, float, float, float]

_U32_MAX = 4_294_967_295


def world_position(value: Sequence[float], *, name: str) -> list[float]:
    if len(value) != 3:
        raise ValueError(f"{name} must contain exactly 3 finite f64 coordinates")
    result = [float(component) for component in value]
    if not all(math.isfinite(component) for component in result):
        raise ValueError(f"{name} must contain exactly 3 finite f64 coordinates")
    return result


def normalized_extent(value: Sequence[float], *, name: str = "extent") -> list[float]:
    if len(value) != 4:
        raise ValueError(f"{name} must be normalized UV (u0, v0, u1, v1)")
    result = [float(component) for component in value]
    if not all(math.isfinite(component) and 0.0 <= component <= 1.0 for component in result):
        raise ValueError(f"{name} must be normalized UV values in [0, 1]")
    if result[0] >= result[2] or result[1] >= result[3]:
        raise ValueError(f"{name} normalized UV ranges must have positive area")
    return result


def vector_overlay_vertices(vertices: Sequence[Sequence[float]]) -> list[list[float | int]]:
    validated: list[list[float | int]] = []
    for row_index, row in enumerate(vertices):
        if len(row) != 8:
            raise ValueError(
                f"vector vertex {row_index} must contain exactly 8 lanes: XYZ, RGBA, feature ID"
            )
        xyz = [float(component) for component in row[:3]]
        rgba = [float(component) for component in row[3:7]]
        if not all(math.isfinite(component) for component in xyz):
            raise ValueError(f"vector vertex {row_index} XYZ must be finite f64")
        if not all(math.isfinite(component) and 0.0 <= component <= 1.0 for component in rgba):
            raise ValueError(f"vector vertex {row_index} RGBA must be finite values in [0, 1]")
        raw_id = row[7]
        if isinstance(raw_id, bool):
            raise ValueError(f"vector vertex {row_index} feature ID must be an integer u32")
        try:
            feature_id_float = float(raw_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"vector vertex {row_index} feature ID must be an integer u32"
            ) from exc
        if (
            not math.isfinite(feature_id_float)
            or not feature_id_float.is_integer()
            or not 0.0 <= feature_id_float <= _U32_MAX
        ):
            raise ValueError(f"vector vertex {row_index} feature ID must be an integer u32")
        validated.append([*xyz, *rgba, int(feature_id_float)])
    return validated


def _float_components(values: Sequence[float]) -> list[float]:
    return [float(value) for value in values]


def _screen_offset(value: tuple[float, float]) -> list[float]:
    return [float(value[0]), float(value[1])]


_LABEL_STYLE_OPTIONS = {
    "size": float,
    "color": _float_components,
    "halo_color": _float_components,
    "halo_width": float,
    "priority": int,
}
_POINT_LABEL_OPTIONS = {
    **_LABEL_STYLE_OPTIONS,
    "min_zoom": float,
    "max_zoom": float,
    "offset": _screen_offset,
    "rotation": float,
    "underline": bool,
    "small_caps": bool,
    "leader": bool,
    "horizon_fade_angle": float,
}
_LINE_LABEL_OPTIONS = {
    "repeat_distance": float,
    "min_zoom": float,
    "max_zoom": float,
}
_CALLOUT_OPTIONS = {
    "background_color": _float_components,
    "border_color": _float_components,
    "border_width": float,
    "corner_radius": float,
    "padding": float,
    "text_size": float,
    "text_color": _float_components,
}


def _label_options(
    values: Mapping[str, Any], *groups: Mapping[str, Callable[[Any], Any]], raw: bool = False,
) -> dict[str, Any]:
    """Share field order while retaining each viewer API's coercion rules."""
    options = {}
    for converters in groups:
        for field, convert in converters.items():
            value = values[field]
            if value is not None:
                if raw:
                    # The socket API only converts sequences into JSON arrays.
                    options[field] = list(value) if convert in (_float_components, _screen_offset) else value
                else:
                    options[field] = convert(value)
    return options


def _atlas_fields(png_path: str, metrics_path: str) -> dict[str, str]:
    return {"atlas_png_path": png_path, "metrics_json_path": metrics_path}


def _pick_command(x: int, y: int, *, shift: bool, ctrl: bool) -> dict[str, Any]:
    return {"cmd": "pick_at", "x": int(x), "y": int(y), "shift": bool(shift), "ctrl": bool(ctrl)}


def _review_layer_visibility_command(layer_id: str, visible: bool) -> dict[str, Any]:
    return {"cmd": "set_review_layer_visible", "layer_id": str(layer_id), "visible": bool(visible)}
