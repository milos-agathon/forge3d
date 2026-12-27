"""Rainfall aggregation and choropleth helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from . import thematic


def aggregate_rainfall(
    records: Iterable[Mapping[str, Any]],
    *,
    province_field: str = "province",
    rainfall_field: str = "rainfall_mm",
) -> dict[str, float]:
    """Sum rainfall records for each province, preserving province name order."""
    totals: dict[str, float] = {}
    for record in records:
        province = str(record[province_field])
        value = float(record[rainfall_field])
        if not np.isfinite(value):
            raise ValueError("rainfall_mm values must be finite")
        totals[province] = totals.get(province, 0.0) + value
    return totals


def classify_rainfall(
    names: Sequence[str],
    values: Sequence[float],
    *,
    k: int = 5,
) -> dict[str, Any]:
    """Classify named province rainfall values with equal intervals."""
    if len(names) != len(values):
        raise ValueError("names and values must have the same length")
    result = thematic.classify(values, scheme="equal_interval", k=k)
    return {
        "names": list(names),
        "values": np.asarray(values, dtype=np.float64),
        "classes": result["classes"],
        "bins": result["bins"],
        "class_table": result["class_table"],
    }
