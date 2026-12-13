"""P4.2a: Legend generation from colormaps.

Renders elevation/value legends with gradient bars, tick marks, and labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ._rgba_composite import convert_rgb
from .certificate import _captured_cpu_render
from .colormaps.core import Colormap


def categorical_legend(palette, labels, *, units="") -> dict:
    """Class swatches in ascending source-ID order; colors are display RGBA8."""
    return {"kind": "categorical", "units": units, "entries": [
        {"class_id": int(k), "label": labels[k], "rgba": list(palette[k])}
        for k in sorted(palette)
    ], "nodata_rgba": [0, 0, 0, 0]}


def bivariate_legend(style) -> dict:
    """Palette rows increase along y, columns along x; preserve bin closure."""
    return {"kind": "bivariate", "palette": style["palette"], "right_inclusive": style["right"],
            "x_axis": {"label": style["x_label"], "units": style["x_units"], "bins": style["x_bins"], "labels": style["x_labels"]},
            "y_axis": {"label": style["y_label"], "units": style["y_units"], "bins": style["y_bins"], "labels": style["y_labels"]},
            "nodata_rgba": [0, 0, 0, 0]}



@dataclass
class LegendConfig:
    """Configuration for legend rendering."""
    orientation: Literal["vertical", "horizontal"] = "vertical"
    bar_width: int = 25
    bar_height: int = 250
    tick_count: int = 5
    tick_length: int = 8
    label_format: str = "{:.12g}"
    label_suffix: str = " m"
    font_size: int = 14
    title: str | None = None
    title_font_size: int = 16
    padding: int = 10
    background: tuple[int, int, int, int] = (255, 255, 255, 0)
    tick_color: tuple[int, int, int, int] = (0, 0, 0, 255)
    label_color: tuple[int, int, int, int] = (0, 0, 0, 255)


class Legend:
    """Generates legend images from colormaps."""

    def __init__(
        self,
        colormap_rgba: np.ndarray,
        domain: tuple[float, float],
        config: LegendConfig | None = None,
    ):
        """
        Args:
            colormap_rgba: (N, 4) float32 array of RGBA values in [0, 1]
            domain: (min_value, max_value) for the legend range
            config: Legend configuration
        """
        self.colormap_rgba = colormap_rgba
        self.domain = domain
        self.config = config or LegendConfig()

    @classmethod
    def from_colormap(cls, colormap: Colormap, domain: tuple[float, float],
                      config: LegendConfig | None = None) -> Legend:
        """Create Legend from a forge3d Colormap object."""
        return cls(colormap.rgba, domain, config)

    def get_ticks(self) -> list[tuple[float, str]]:
        """Return evenly spaced values and the labels that will be drawn."""
        cfg = self.config
        low, high = self.domain
        if not np.isfinite([low, high]).all():
            raise ValueError("Legend endpoints must be finite")
        count = min(1, cfg.tick_count) if low == high else cfg.tick_count
        values = [(low + high) / 2] if count == 1 else np.linspace(low, high, count).tolist()
        labels = [cfg.label_format.format(value) for value in values]
        if cfg.label_format == LegendConfig.label_format and len(set(labels)) < len(values):
            labels = [np.format_float_positional(value, trim="-") for value in values]
        return [(value, label + cfg.label_suffix) for value, label in zip(values, labels, strict=True)]

    def _render_gradient_bar(self, length: int | None = None) -> np.ndarray:
        """Interpolate the linear colour stops, then encode the display strip once."""
        cfg = self.config
        length = cfg.bar_height if length is None else length
        colours = np.asarray(self.colormap_rgba, dtype=np.float32)
        if colours.ndim != 2 or colours.shape[1] != 4 or not len(colours) or not np.isfinite(colours).all():
            raise ValueError("A legend needs a nonempty table of finite RGBA colours")
        if min(length, cfg.bar_width, cfg.bar_height) < 1:
            raise ValueError("Legend bar dimensions must be positive")
        stops = np.linspace(0, 1, len(colours))
        constant = length == 1 or self.domain[0] == self.domain[1]
        t = np.full(length, 0.5) if constant else np.linspace(0, 1, length)
        strip = np.column_stack([np.interp(t, stops, channel) for channel in colours.T])
        strip[:, :3] = convert_rgb(strip[:, :3], "linear", "srgb")
        pixels = np.rint(strip.clip(0, 1) * 255).astype(np.uint8)
        bar = np.repeat(pixels[:, None, :], cfg.bar_width, axis=1)
        return bar[::-1] if cfg.orientation == "vertical" else bar.transpose(1, 0, 2)

    @_captured_cpu_render("python.legend.render", "legend.cpu", draw_calls=1)
    def render(self, *, certificate: bool | str = False, cache: str | None = None) -> np.ndarray:
        """Fit the bar, title and tick labels using their measured outlines."""
        from ._cache_policy import report_cache_bypass
        from ._map_scene_render import _draw_text, _text_anchor_for_visual_center, _text_outline_metrics

        report_cache_bypass(cache, "legend.render")
        cfg = self.config
        vertical = cfg.orientation == "vertical"
        labels = [label for _, label in self.get_ticks()]
        metrics = [_text_outline_metrics(label, cfg.font_size) for label in labels]
        lw = max((w for w, _, _ in metrics), default=0)
        lh = max((h for _, h, _ in metrics), default=0)
        tw, th, title_bounds = _text_outline_metrics(cfg.title or "", cfg.title_font_size)
        pad = cfg.padding
        gap = max(4, pad // 2)
        title_space = th + gap * 2 if title_bounds else 0
        # The end labels straddle the endpoints. Expand a crowded bar rather
        # than dropping labels or changing their values.
        step = (lh if vertical else lw) + gap
        length = max(cfg.bar_height, 1 + (len(labels) - 1) * step)
        if self.domain[0] == self.domain[1]:
            length = cfg.bar_width
        bar = self._render_gradient_bar(length)
        bh, bw = bar.shape[:2]
        marks = cfg.tick_length + gap if labels else 0
        block_width = bw + lw + (marks if vertical else 0)
        block_height = bh + lh + (0 if vertical else marks)
        width = 2 * pad + max(tw, block_width)
        height = 2 * pad + title_space + block_height
        image = np.full((height, width, 4), cfg.background, dtype=np.uint8)
        x = (width - block_width) // 2 + (0 if vertical else lw // 2)
        y = pad + title_space + (lh // 2 if vertical else 0)
        image[y:y + bh, x:x + bw] = bar

        def draw(text: str, size: int, bounds: tuple[float, float, float, float] | None,
                 cx: float, cy: float) -> None:
            if bounds is not None:
                anchor = _text_anchor_for_visual_center(cx, cy, size, bounds)
                _draw_text(image, text, anchor, color=cfg.label_color, halo=(0, 0, 0, 0),
                           halo_width_px=0, font_size=size)

        for i, (label, (w, _, bounds)) in enumerate(zip(labels, metrics, strict=True)):
            pos = round((length - 1) * (i / (len(labels) - 1) if len(labels) > 1 else 0.5))
            if vertical:
                tick = y + bh - 1 - pos
                image[tick, x + bw:x + bw + cfg.tick_length] = cfg.tick_color
                draw(label, cfg.font_size, bounds, x + bw + marks + w / 2, tick)
            else:
                tick = x + pos
                image[y + bh:y + bh + cfg.tick_length, tick] = cfg.tick_color
                draw(label, cfg.font_size, bounds, tick, y + bh + marks + lh / 2)
        if cfg.title:
            draw(cfg.title, cfg.title_font_size, title_bounds, width / 2, pad + th / 2)
        return image
