"""P4.1: Map Plate Layout for publication-ready cartographic output.

This module provides the MapPlate class for composing terrain renders
with titles, legends, scale bars, and inset maps into a single image.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from ._license import _check_pro_access
from ._png import save_png
from ._rgba_composite import (
    CompositingMode, RgbaLayer, over, resize, to_linear_premultiplied, to_srgb8,
    validate_compositing_mode,
)

PositionAnchor = Literal[
    "top", "bottom", "left", "right",
    "top-left", "top-right", "bottom-left", "bottom-right",
    "center"
]


@dataclass(frozen=True)
class BBox:
    """Geographic bounding box in a given CRS."""
    west: float
    south: float
    east: float
    north: float
    crs: str = "EPSG:4326"

    @property
    def width(self) -> float:
        return self.east - self.west

    @property
    def height(self) -> float:
        return self.north - self.south

    @property
    def center_lat(self) -> float:
        return (self.north + self.south) / 2.0


@dataclass
class MapPlateConfig:
    """Configuration for a map plate."""
    width: int = 1600
    height: int = 1000
    margin: tuple[int, int, int, int] = (60, 200, 80, 40)  # top, right, bottom, left
    background: tuple[int, int, int, int] = (255, 255, 255, 255)
    dpi: int = 150
    compositing_mode: CompositingMode = field(default="legacy", kw_only=True)

    def __post_init__(self) -> None:
        validate_compositing_mode(self.compositing_mode)

    @property
    def _map_region(self) -> "PlateRegion":
        top, right, bottom, left = self.margin
        return PlateRegion(left, top, self.width - right, self.height - bottom)


@dataclass
class PlateRegion:
    """A rectangular region within the plate."""
    x0: int
    y0: int
    x1: int
    y1: int
    content: np.ndarray | None = None

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)

    def _position(self, width: int, height: int, anchor: PositionAnchor, margin: int = 0) -> tuple[int, int]:
        x = self.x0 + (self.width - width) // 2
        y = self.y0 + (self.height - height) // 2
        if "left" in anchor:
            x = self.x0 + margin
        elif "right" in anchor:
            x = self.x1 - width - margin
        if "top" in anchor:
            y = self.y0 + margin
        elif "bottom" in anchor:
            y = self.y1 - height - margin
        return x, y

    def _fit(self, width: int, height: int) -> "PlateRegion":
        """The exact rectangle used for both composition and scale checks."""
        scale = min(self.width / width, self.height / height)
        w, h = max(1, int(width * scale)), max(1, int(height * scale))
        x, y = self._position(w, h, "center")
        return PlateRegion(x, y, x + w, y + h)


@dataclass
class TitleElement:
    """Title text element."""
    text: str
    font_size: int = 24
    color: tuple[int, int, int, int] = (0, 0, 0, 255)
    position: PositionAnchor = "top"


@dataclass
class LegendElement:
    """Legend element placeholder (rendered by Legend class)."""
    rendered: np.ndarray
    position: PositionAnchor = "right"


@dataclass
class ScaleBarElement:
    """Scale bar element placeholder (rendered by ScaleBar class)."""
    rendered: np.ndarray
    position: PositionAnchor = "bottom-left"


@dataclass
class InsetElement:
    """Inset map element."""
    image: np.ndarray
    position: PositionAnchor = "bottom-right"
    size: tuple[int, int] | None = None  # width, height; None = use image size
    border_width: int = 2
    border_color: tuple[int, int, int, int] = (0, 0, 0, 255)


@dataclass
class NorthArrowElement:
    """North arrow element placeholder."""
    rendered: np.ndarray
    position: PositionAnchor = "top-right"


class MapPlateDependencyError(RuntimeError):
    """Raised when an optional map-plate export dependency is unavailable."""


def _resize_nearest(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Deterministic in-tree resize. `size` is (width, height)."""
    new_w, new_h = (max(1, int(size[0])), max(1, int(size[1])))
    src_h, src_w = image.shape[:2]
    if (src_w, src_h) == (new_w, new_h):
        return image
    x = np.minimum((np.arange(new_w) * src_w / new_w).astype(np.int64), src_w - 1)
    y = np.minimum((np.arange(new_h) * src_h / new_h).astype(np.int64), src_h - 1)
    return np.ascontiguousarray(image[y[:, None], x])


class MapPlate:
    """[Pro] Compose a map plate with title, legend, scale bar, and insets."""

    def __init__(self, config: MapPlateConfig | None = None):
        _check_pro_access("Map plate composition")
        self.config = config or MapPlateConfig()
        self._map_image: np.ndarray | None = None
        self._map_bbox: BBox | None = None
        self._title: TitleElement | None = None
        self._legend: LegendElement | None = None
        self._scale_bar: ScaleBarElement | None = None
        self._north_arrow: NorthArrowElement | None = None
        self._insets: list[InsetElement] = []
        self.last_render_metadata: dict[str, str] | None = None

    def set_map_region(self, image: np.ndarray, bbox: BBox | None) -> None:
        """Set the main image. Pass None for a view without known ground bounds."""
        if image.ndim == 2:
            image = np.stack([image] * 3 + [np.full_like(image, 255)], axis=-1)
        elif image.ndim == 3 and image.shape[2] == 3:
            alpha = np.full((*image.shape[:2], 1), 255, dtype=image.dtype)
            image = np.concatenate([image, alpha], axis=-1)
        self._map_image = image.astype(np.uint8)
        self._map_bbox = bbox

    def add_title(
        self,
        text: str,
        position: PositionAnchor = "top",
        font_size: int = 24,
        color: tuple[int, int, int, int] = (0, 0, 0, 255),
    ) -> None:
        """Add a title to the plate."""
        self._title = TitleElement(text=text, font_size=font_size, color=color, position=position)

    def add_legend(self, legend_image: np.ndarray, position: PositionAnchor = "right") -> None:
        """Add a pre-rendered legend image."""
        self._legend = LegendElement(rendered=legend_image.astype(np.uint8), position=position)

    def add_scale_bar(self, scale_bar_image: np.ndarray, position: PositionAnchor = "bottom-left") -> None:
        """Add a pre-rendered scale bar image."""
        self._scale_bar = ScaleBarElement(rendered=scale_bar_image.astype(np.uint8), position=position)

    def add_north_arrow(self, north_arrow_image: np.ndarray, position: PositionAnchor = "top-right") -> None:
        """Add a pre-rendered north arrow image."""
        self._north_arrow = NorthArrowElement(rendered=north_arrow_image.astype(np.uint8), position=position)

    def add_inset(
        self,
        image: np.ndarray,
        position: PositionAnchor = "bottom-right",
        size: tuple[int, int] | None = None,
        border_width: int = 2,
    ) -> None:
        """Add an inset map image."""
        self._insets.append(InsetElement(
            image=image.astype(np.uint8),
            position=position,
            size=size,
            border_width=border_width,
        ))

    @staticmethod
    def _working_layer(image: np.ndarray) -> RgbaLayer:
        if image.shape[-1] == 3:
            alpha = np.full((*image.shape[:2], 1), 255, dtype=np.uint8)
            image = np.concatenate((image, alpha), axis=-1)
        return to_linear_premultiplied(RgbaLayer(image, "srgb", "straight"))

    def _resize_layer(self, image: np.ndarray, size: tuple[int, int]) -> np.ndarray | RgbaLayer:
        if self.config.compositing_mode == "legacy":
            return _resize_nearest(image, size)
        return resize(self._working_layer(image), (max(1, int(size[0])), max(1, int(size[1]))))

    def _blit(self, canvas: np.ndarray | RgbaLayer, image: np.ndarray | RgbaLayer, x: int, y: int) -> None:
        """Alpha-composite image onto canvas at (x, y)."""
        h, w = image.shape[:2]
        ch, cw = canvas.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(cw, x + w), min(ch, y + h)
        if x1 <= x0 or y1 <= y0:
            return
        sx0, sy0 = x0 - x, y0 - y
        sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
        if isinstance(canvas, RgbaLayer):
            layer = image if isinstance(image, RgbaLayer) else self._working_layer(image)
            src_layer = layer.region(slice(sy0, sy1), slice(sx0, sx1))
            dst_layer = canvas.region(slice(y0, y1), slice(x0, x1))
            dst_layer.data[...] = over(src_layer, dst_layer).data
            return
        if isinstance(image, RgbaLayer):
            image = to_srgb8(image).data
        self._blit_legacy(canvas, image[sy0:sy1, sx0:sx1], x0, y0, x1, y1)

    @staticmethod
    def _blit_legacy(canvas: np.ndarray, src: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
        dst = canvas[y0:y1, x0:x1]
        if src.shape[2] == 4:
            alpha = src[..., 3:4].astype(np.float32) / 255.0
            dst_rgb = dst[..., :3].astype(np.float32)
            src_rgb = src[..., :3].astype(np.float32)
            blended = src_rgb * alpha + dst_rgb * (1.0 - alpha)
            dst[..., :3] = blended.astype(np.uint8)
            dst[..., 3] = np.maximum(dst[..., 3], src[..., 3])
        else:
            dst[..., :3] = src[..., :3]

    def _render_title(self) -> np.ndarray | RgbaLayer | None:
        """Render title text through the packaged native shaping pipeline."""
        if self._title is None:
            return None
        from ._map_scene_render import _draw_text, _text_outline_metrics

        font_size = self._title.font_size
        padding = 10
        tw, th, bounds = _text_outline_metrics(self._title.text, font_size)
        if bounds is None:
            return np.zeros((padding * 2, padding * 2, 4), dtype=np.uint8)
        x0, y0, _, _ = bounds
        image = np.zeros((th + padding * 2 + 2, tw + padding * 2 + 2, 4), dtype=np.uint8)
        anchor = (
            int(round(padding - x0)),
            int(round(padding - float(font_size) - y0)),
        )
        layer = self._working_layer(image) if self.config.compositing_mode == "linear_light" else image
        _draw_text(
            layer,
            self._title.text,
            anchor,
            color=self._title.color,
            halo=(0, 0, 0, 0),
            halo_width_px=0.0,
            font_size=float(font_size),
        )
        return layer

    def compose(self) -> np.ndarray:
        """Compose the plate using the same map rectangle as its scale and insets.

        Outside CENSOR's render-certificate scope. This combines existing images.
        """
        cfg = self.config
        validate_compositing_mode(cfg.compositing_mode)
        background = np.full((cfg.height, cfg.width, 4), cfg.background, dtype=np.uint8)
        canvas = self._working_layer(background) if cfg.compositing_mode == "linear_light" else background
        region = cfg._map_region
        if self._map_image is not None:
            mh, mw = self._map_image.shape[:2]
            drawn = region._fit(mw, mh)
            resized = self._resize_layer(self._map_image, (drawn.width, drawn.height))
            self._blit(canvas, resized, drawn.x0, drawn.y0)

        def place(image: np.ndarray | RgbaLayer, area: PlateRegion, anchor: PositionAnchor, margin: int) -> None:
            h, w = image.shape[:2]
            self._blit(canvas, image, *area._position(w, h, anchor, margin))

        title = self._render_title()
        if title is not None and self._title is not None:
            place(title, PlateRegion(0, 0, cfg.width, cfg.height), self._title.position, 15)
        if self._legend is not None:
            image, position = self._legend.rendered, self._legend.position
            area = region
            if position in ("left", "right"):
                x0, x1 = (10, region.x0) if position == "left" else (region.x1, cfg.width - 10)
                area = PlateRegion(x0, region.y0, x1, region.y1)
                position = "center"
            if image.shape[1] > area.width or image.shape[0] > area.height:
                raise ValueError("The legend cannot fit. Increase the plate size or reserve a wider margin.")
            place(image, area, position, 0)
        if self._scale_bar is not None:
            place(self._scale_bar.rendered, region, self._scale_bar.position, 20)
        if self._north_arrow is not None:
            place(self._north_arrow.rendered, region, self._north_arrow.position, 15)
        for inset in self._insets:
            inset_img = self._resize_layer(inset.image, inset.size) if inset.size else inset.image
            ih, iw = inset_img.shape[:2]
            ix, iy = region._position(iw, ih, inset.position, 15)
            if inset.border_width > 0:
                bw = inset.border_width
                bc = inset.border_color
                if isinstance(canvas, RgbaLayer):
                    from ._map_scene_render import _blend_rect

                    _blend_rect(canvas, ix - bw, iy - bw, ix + iw + bw, iy + ih + bw, bc)
                else:
                    canvas[iy - bw:iy + ih + bw, ix - bw:ix + iw + bw, :3] = bc[:3]
                    canvas[iy - bw:iy + ih + bw, ix - bw:ix + iw + bw, 3] = bc[3]
            self._blit(canvas, inset_img, ix, iy)
        self.last_render_metadata = {"compositing_mode": cfg.compositing_mode}
        return to_srgb8(canvas).data if isinstance(canvas, RgbaLayer) else canvas

    def export_png(self, path: Path | str) -> None:
        """Compose and export a PNG.

        Outside CENSOR's render-certificate scope: this writes a composed
        image; it does not execute a new render.
        """
        composed = self.compose()
        save_png(path, composed)

    def export_jpeg(self, path: Path | str, quality: int = 90) -> None:
        """Compose and export a JPEG.

        Outside CENSOR's render-certificate scope: this writes a composed
        image; it does not execute a new render.
        """
        try:
            from PIL import Image
        except Exception as error:
            raise MapPlateDependencyError("JPEG export requires Pillow") from error
        composed = self.compose()
        rgb = composed[..., :3]
        Image.fromarray(rgb).save(str(path), quality=quality)
