from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .map_plate import BBox


@dataclass
class ScaleBarConfig:
    units: Literal["m", "km", "mi", "ft"] = ...
    style: Literal["simple", "alternating"] = ...
    geodesic: bool = ...
    width_px: int = ...
    height_px: int = ...
    divisions: int = ...
    font_size: int = ...
    padding: int = ...
    bar_height: int = ...
    background: tuple[int, int, int, int] = ...
    bar_color_1: tuple[int, int, int, int] = ...
    bar_color_2: tuple[int, int, int, int] = ...
    label_color: tuple[int, int, int, int] = ...
    border_color: tuple[int, int, int, int] = ...


UNIT_FACTORS: dict[str, float]
UNIT_LABELS: dict[str, str]
NICE_INTERVALS: list[float]


class ScaleBar:
    meters_per_pixel: float
    config: ScaleBarConfig

    def __init__(
        self,
        meters_per_pixel: float,
        config: ScaleBarConfig | None = ...,
    ) -> None: ...

    @staticmethod
    def compute_meters_per_pixel(
        bbox: BBox,
        image_width: int,
        *,
        geodesic: bool = ...,
    ) -> float: ...

    def render(
        self,
        *,
        certificate: bool | str = ...,
        cache: str | None = ...,
    ) -> np.ndarray[Any, Any]: ...

    def render_geometry(
        self,
        *,
        cache: str | os.PathLike[str] | None = ...,
    ) -> tuple[np.ndarray[Any, Any], str, tuple[int, int]]: ...
