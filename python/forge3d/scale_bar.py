"""P4.2b: Scale bar generation with geodetic distance computation.

Renders scale bars with proper distance labels based on geographic bounds.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .map_plate import BBox
from .certificate import _captured_cpu_render


@dataclass
class ScaleBarConfig:
    """Configuration for scale bar rendering."""
    units: Literal["m", "km", "mi", "ft"] = "km"
    style: Literal["simple", "alternating"] = "alternating"
    geodesic: bool = True
    width_px: int = 180
    height_px: int = 25
    divisions: int = 4
    font_size: int = 12
    padding: int = 8
    bar_height: int = 8
    background: tuple[int, int, int, int] = (255, 255, 255, 200)
    bar_color_1: tuple[int, int, int, int] = (0, 0, 0, 255)
    bar_color_2: tuple[int, int, int, int] = (255, 255, 255, 255)
    label_color: tuple[int, int, int, int] = (0, 0, 0, 255)
    border_color: tuple[int, int, int, int] = (0, 0, 0, 255)


UNIT_FACTORS = {
    "m": 1.0,
    "km": 0.001,
    "mi": 1 / 1609.344,
    "ft": 1 / 0.3048,
}

UNIT_LABELS = {
    "m": "m",
    "km": "km",
    "mi": "mi",
    "ft": "ft",
}


class ScaleBar:
    """Generates scale bar images with geodetic distance."""

    def __init__(self, meters_per_pixel: float, config: ScaleBarConfig | None = None):
        """
        Args:
            meters_per_pixel: Ground distance per pixel
            config: Scale bar configuration
        """
        self.meters_per_pixel = meters_per_pixel
        self.config = config or ScaleBarConfig()

    @staticmethod
    def compute_meters_per_pixel(bbox: BBox, image_width: int, *, geodesic: bool = True) -> float:
        """Measure the horizontal centre line with Forge3D's WGS84 solver.

        With geodesic=False, use projected grid units or the local cosine
        approximation for a geographic grid. Never apply it to projected metres.
        """
        if image_width <= 0:
            raise ValueError("image_width must be positive")
        crs = str(bbox.crs)
        wgs84 = crs.upper() in {"EPSG:4326", "WGS84", "WGS 84"}
        if geodesic:
            from .crs import geodesic_inverse, transform_coords

            endpoints = np.array([[bbox.west, bbox.center_lat], [bbox.east, bbox.center_lat]], dtype=np.float64)
            if not wgs84:
                try:
                    endpoints = transform_coords(endpoints, crs, "EPSG:4326")
                except (ValueError, RuntimeError, ImportError) as exc:
                    raise ValueError(f"Unknown CRS or unavailable scale-bar transform: {crs}") from exc
            (lon1, lat1), (lon2, lat2) = endpoints
            distance = geodesic_inverse(lat1, lon1, lat2, lon2)["s12"]
            return distance / image_width

        if not wgs84:
            try:
                from pyproj import CRS
            except ImportError:
                from .gis import _crs_metadata

                try:
                    info = _crs_metadata(crs)
                except (ValueError, RuntimeError, ImportError) as exc:
                    raise ValueError(f"Unknown CRS kind or unit for scale bar: {crs}") from exc
                if info["kind"] == "projected":
                    return abs(bbox.width) * info["linear_unit_to_meters"] / image_width
                geographic = info["kind"] == "geographic"
            else:
                try:
                    metadata = CRS.from_user_input(crs)
                except Exception as exc:
                    raise ValueError(f"Unknown CRS kind or unit for scale bar: {crs}") from exc
                if metadata.is_projected:
                    return abs(bbox.width) * metadata.axis_info[0].unit_conversion_factor / image_width
                geographic = metadata.is_geographic
            if not geographic:
                raise ValueError("Scale bar requires a geographic or projected CRS")
        return abs(bbox.width * 111320.0 * math.cos(math.radians(bbox.center_lat))) / image_width

    @_captured_cpu_render("python.scale_bar.render", "scale_bar.cpu", draw_calls=1)
    def render(self, *, certificate: bool | str = False, cache: str | None = None) -> np.ndarray:
        """Render geometry and its label through the shared native text engine."""
        from ._cache_policy import report_cache_bypass
        report_cache_bypass(cache, "scale_bar.render")
        return self._render_with_label()[0]

    def _render_with_label(self) -> tuple[np.ndarray, str]:
        """Return the pixels and the exact label painted into them."""
        from ._map_scene_render import _draw_text

        image, label, anchor = self.render_geometry()
        cfg = self.config
        _draw_text(
            image,
            label,
            anchor,
            color=cfg.label_color,
            halo=(0, 0, 0, 0),
            halo_width_px=0.0,
            font_size=float(cfg.font_size),
        )
        return image, label

    def render_geometry(
        self, *, cache: str | os.PathLike[str] | None = None
    ) -> tuple[np.ndarray, str, tuple[int, int]]:
        """Return deterministic bar geometry plus native-label placement metadata."""
        from ._cache_policy import report_cache_bypass
        report_cache_bypass(cache, "scale_bar.render_geometry")
        from ._map_scene_render import _text_outline_metrics

        cfg = self.config
        bar_width = cfg.width_px - 2 * cfg.padding
        if bar_width < 1:
            raise ValueError("Scale bar width must leave room between the margins")
        # Choose a 1, 2 or 5 step in the displayed unit at any zoom.
        per_pixel = self.meters_per_pixel * UNIT_FACTORS[cfg.units]
        limit = bar_width * per_pixel
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("meters_per_pixel must give a finite positive scale")
        decade = 10.0 ** math.floor(math.log10(limit))
        distance = decade * (5 if limit >= 5 * decade else 2 if limit >= 2 * decade else 1)
        actual_bar_px = max(1, round(distance / per_pixel))
        unit = cfg.units
        if unit == "km" and distance < 1:
            distance, unit = distance * 1000, "m"
        number = np.format_float_positional(distance, precision=2, fractional=False, trim="-")
        label = f"{number} {UNIT_LABELS[unit]}"
        label_width, outline_height, bounds = _text_outline_metrics(label, float(cfg.font_size))
        label_height = max(outline_height, max(1, int(math.ceil(cfg.font_size * 1.25))))
        total_width = max(actual_bar_px + 2 * cfg.padding, label_width + 2 * cfg.padding)
        total_height = cfg.padding + cfg.bar_height + 4 + label_height + cfg.padding
        image = np.empty((total_height, total_width, 4), dtype=np.uint8)
        image[...] = cfg.background
        bar_x = cfg.padding
        bar_y = cfg.padding
        if cfg.style == "alternating" and cfg.divisions > 1:
            edges = np.linspace(bar_x, bar_x + actual_bar_px, cfg.divisions + 1, dtype=int)
            for i in range(cfg.divisions):
                color = cfg.bar_color_1 if i % 2 == 0 else cfg.bar_color_2
                image[bar_y : bar_y + cfg.bar_height, edges[i] : edges[i + 1]] = color
        else:
            image[
                bar_y : bar_y + cfg.bar_height,
                bar_x : bar_x + actual_bar_px,
            ] = cfg.bar_color_1
        x1 = bar_x + actual_bar_px
        y1 = bar_y + cfg.bar_height
        image[bar_y:y1, bar_x] = cfg.border_color
        image[bar_y:y1, max(bar_x, x1 - 1)] = cfg.border_color
        image[bar_y, bar_x:x1] = cfg.border_color
        image[max(bar_y, y1 - 1), bar_x:x1] = cfg.border_color
        label_x = max(0, bar_x + (actual_bar_px - label_width) // 2)
        if bounds is not None:
            label_x = max(0, int(round(label_x - float(bounds[0]))))
        label_y = bar_y + cfg.bar_height + 4
        return image, label, (label_x, label_y)
