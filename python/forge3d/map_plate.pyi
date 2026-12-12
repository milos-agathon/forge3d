from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ._rgba_composite import CompositingMode as CompositingMode

PositionAnchor = Literal[
    "top",
    "bottom",
    "left",
    "right",
    "top-left",
    "top-right",
    "bottom-left",
    "bottom-right",
    "center",
]


@dataclass(frozen=True)
class BBox:
    west: float
    south: float
    east: float
    north: float
    crs: str = ...

    @property
    def width(self) -> float: ...
    @property
    def height(self) -> float: ...
    @property
    def center_lat(self) -> float: ...


@dataclass
class MapPlateConfig:
    width: int = ...
    height: int = ...
    margin: tuple[int, int, int, int] = ...
    background: tuple[int, int, int, int] = ...
    dpi: int = ...
    compositing_mode: CompositingMode = field(default="legacy", kw_only=True)

    def __post_init__(self) -> None: ...


@dataclass
class PlateRegion:
    x0: int
    y0: int
    x1: int
    y1: int
    content: np.ndarray[Any, Any] | None = ...

    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def rect(self) -> tuple[int, int, int, int]: ...


@dataclass
class TitleElement:
    text: str
    font_size: int = ...
    color: tuple[int, int, int, int] = ...
    position: PositionAnchor = ...


@dataclass
class LegendElement:
    rendered: np.ndarray[Any, Any]
    position: PositionAnchor = ...


@dataclass
class ScaleBarElement:
    rendered: np.ndarray[Any, Any]
    position: PositionAnchor = ...


@dataclass
class InsetElement:
    image: np.ndarray[Any, Any]
    position: PositionAnchor = ...
    size: tuple[int, int] | None = ...
    border_width: int = ...
    border_color: tuple[int, int, int, int] = ...


@dataclass
class NorthArrowElement:
    rendered: np.ndarray[Any, Any]
    position: PositionAnchor = ...


class MapPlateDependencyError(RuntimeError): ...


class MapPlate:
    config: MapPlateConfig
    last_render_metadata: dict[str, str] | None

    def __init__(self, config: MapPlateConfig | None = ...) -> None: ...

    def set_map_region(self, image: np.ndarray[Any, Any], bbox: BBox) -> None: ...

    def add_title(
        self,
        text: str,
        position: PositionAnchor = ...,
        font_size: int = ...,
        color: tuple[int, int, int, int] = ...,
    ) -> None: ...

    def add_legend(
        self,
        legend_image: np.ndarray[Any, Any],
        position: PositionAnchor = ...,
    ) -> None: ...

    def add_scale_bar(
        self,
        scale_bar_image: np.ndarray[Any, Any],
        position: PositionAnchor = ...,
    ) -> None: ...

    def add_north_arrow(
        self,
        north_arrow_image: np.ndarray[Any, Any],
        position: PositionAnchor = ...,
    ) -> None: ...

    def add_inset(
        self,
        image: np.ndarray[Any, Any],
        position: PositionAnchor = ...,
        size: tuple[int, int] | None = ...,
        border_width: int = ...,
    ) -> None: ...

    def compose(self) -> np.ndarray[Any, Any]: ...

    def export_png(self, path: Path | str) -> None: ...

    def export_jpeg(self, path: Path | str, quality: int = ...) -> None: ...
