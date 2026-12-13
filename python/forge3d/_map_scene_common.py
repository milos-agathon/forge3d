"""Shared private helpers for MapScene recipe modules."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from typing import Any


def _terrain_render_size(output: Any) -> tuple[int, int]:
    """Native terrain viewport before downsampling small outputs."""
    return max(64, int(output.width)), max(64, int(output.height))


def _json_safe(value: Any) -> Any:
    if value is None or type(value) in (str, int, float, bool):
        return value
    # Exact builtins cannot override to_dict; subclasses retain that protocol.
    if type(value) is dict:
        return {str(key): _json_safe(value[key]) for key in sorted(value, key=str)}
    if type(value) in (list, tuple):
        return [_json_safe(item) for item in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _json_safe(value.to_dict())
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key in sorted(value.keys(), key=str):
            result[str(key)] = _json_safe(value[key])
        return result
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"MapScene recipe values must be JSON-serializable, got {type(value).__name__}")


def _metadata(value: Mapping[str, Any] | None) -> dict[str, Any]:
    return _json_safe(dict(value or {}))


def _json_hash(payload: Any) -> str:
    """Hash an already serialized payload without walking every cell again."""
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _stable_hash(value: Any) -> str:
    return _json_hash(_json_safe(value))


def _sequence(value: Sequence[Any] | None) -> list[Any]:
    return [_json_safe(item) for item in (value or ())]


def _layer_id(layer: Any, fallback: str) -> str:
    return str(getattr(layer, "layer_id", None) or getattr(layer, "name", None) or fallback)


def _same_crs(left: str | None, right: str | None) -> bool:
    if not left or not right:
        return True
    try:
        from .crs import _crs_equal

        return bool(_crs_equal(str(left), str(right)))
    except Exception:
        return str(left).strip().lower() == str(right).strip().lower()


def _metadata_dict(value: Mapping[str, Any] | None) -> dict[str, Any]:
    return dict(value or {})


def _has_explicit_crs_policy(layer: Any) -> bool:
    metadata = _metadata_dict(getattr(layer, "metadata", None))
    policy = str(metadata.get("crs_policy", "")).lower()
    return bool(metadata.get("crs_transform")) or policy in {
        "compatible",
        "explicit_transform",
        "transform_provided",
    }
