"""Typed MapScene recipe models for offline map-production workflows."""

from __future__ import annotations

import collections
import contextlib
import copy
import hashlib
import itertools
import json
import logging
import math
import os
import platform
import subprocess
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

from ._map_scene_common import (
    _has_explicit_crs_policy,
    _json_safe,
    _layer_id,
    _metadata,
    _metadata_dict,
    _same_crs,
    _sequence,
    _stable_hash,
)
from ._map_scene_compiler import _FrozenLabelPlans, _SceneCompiler
from ._rgba_composite import (
    CompositingMode, RgbaLayer, fade_composited_srgb8, over, over_srgb8, resize,
    display_result, display_working_layer, to_linear_premultiplied, to_srgb8, validate_compositing_mode,
)
from ._material_preparation import material_preparation_context, scoped_material_preparation
from ._map_scene_labels import (
    _atlas_glyph_set,
    _diagnostic_for_layer,
    _feature_geometry,
    _feature_id,
    _feature_properties,
    _has_labels_or_plan,
    _label_plan_from_layer,
    _label_text_from_expression,
    _sample_label_geometry,
    _style_text_expression,
    _transform_label_geometry,
    _valid_geometry,
)
from ._map_scene_render import (
    _building_features as _render_building_features,
    _building_fill_color as _render_building_fill_color,
    _building_height as _render_building_height,
    _building_properties as _render_building_properties,
    _building_rings as _render_building_rings,
    _building_roof_type as _render_building_roof_type,
    _compose_furniture,
    _dash_segments as _render_dash_segments,
    _draw_pixel_block as _render_draw_pixel_block,
    _draw_polygon_fill as _render_draw_polygon_fill,
    _draw_polyline as _render_draw_polyline,
    _color as _render_color,
    _feature_color as _render_feature_color,
    _feature_number as _render_feature_number,
    _geometry_polygon_rings as _render_geometry_polygon_rings,
    _geometry_points as _render_geometry_points,
    _is_style_expression as _render_is_style_expression,
    _label_anchor as _render_label_anchor,
    _layout as _render_layout,
    _number as _render_number,
    _paint as _render_paint,
    _point_to_pixel as _render_point_to_pixel,
    _properties as _render_properties,
    _resolve_line_width_px as _render_resolve_line_width_px,
    _rgb as _render_rgb,
    _style_layers as _render_style_layers,
)
from ._map_scene_validation import (
    diagnostic_block,
    required_native_symbols,
    _BUILDING_ASSET_EXTENSIONS,
    _POINT_CLOUD_ASSET_EXTENSIONS,
    _RASTER_ASSET_EXTENSIONS,
    _TERRAIN_ASSET_EXTENSIONS,
    _asset_path_diagnostics,
    _diagnostic_codes_for_layer,
    _dimension_memory_bytes,
    _explicit_memory_bytes,
    _geometry_memory_bytes,
    _has_identity_path_or_metadata,
    _large_scene_resource_summary,
    _merge_report,
    _missing_crs_diagnostic,
    _missing_renderable_data_diagnostic,
    _missing_source_identity_diagnostic,
    _output_memory_bytes,
    _p2_building_texture_diagnostics,
    _p2_resource_availability_diagnostics,
    _point_cloud_memory_bytes,
    _source_kind,
    _source_path,
    _unsupported_feature_diagnostic,
    _unsupported_layer_type_diagnostic,
    _unsupported_output_format_diagnostic,
)
from .diagnostics import (
    Diagnostic,
    LayerSummary,
    RenderFailurePolicy,
    ValidationReport,
    crs_mismatch_diagnostic,
    estimated_gpu_memory_diagnostic,
    experimental_feature_diagnostic,
    missing_external_asset_diagnostic,
    missing_label_field_diagnostic,
    placeholder_fallback_diagnostic,
    pro_gated_path_diagnostic,
    python_public_3dtiles_incomplete_diagnostic,
    unicode_coverage_gap_diagnostic,
    unavailable_terrain_sampler_diagnostic,
    unsupported_tile_feature_diagnostic,
    unsupported_tile_format_diagnostic,
    validate_label_support,
)
from .render_pass import RenderPassInput, RenderPassSpec, compile_passes, decode_passes, execute_passes

if TYPE_CHECKING:
    from .raster_recipe import RasterRecipe
    from .graticule import GraticuleSpec


def _path_to_str(value: Any | None) -> str | None:
    return None if value is None else str(value)


class MapSceneNativeUnavailable(RuntimeError):
    """A MapScene layer requires native rendering that is unavailable.

    Raised instead of any CPU-placeholder fallback: the scene either renders
    through the native backend or fails with the structured diagnostic blocks
    carried on this exception (see ``_map_scene_validation.diagnostic_block``).
    """

    def __init__(self, blocks: Mapping[str, Any] | Sequence[Mapping[str, Any]]):
        if isinstance(blocks, Mapping):
            blocks = [blocks]
        self.diagnostics: list[dict[str, Any]] = [dict(block) for block in blocks]
        self.diagnostic: dict[str, Any] | None = self.diagnostics[0] if self.diagnostics else None
        summary = "; ".join(
            f"layer={block.get('layer')}: {block.get('reason')} "
            f"(required_native={block.get('required_native')})"
            for block in self.diagnostics
        )
        super().__init__(f"MapScene native rendering unavailable: {summary}")


class MapSceneTextLayoutError(RuntimeError):
    """Native label composition rejected an incomplete shaped-glyph payload."""

    def __init__(self, diagnostic: Mapping[str, Any]):
        self.diagnostic = dict(diagnostic)
        self.diagnostics = [self.diagnostic]
        super().__init__(
            "MapScene text layout failed: "
            f"layer={self.diagnostic.get('layer')} "
            f"label={self.diagnostic.get('object_id')} "
            f"reason={self.diagnostic.get('reason')}"
        )


@dataclass(frozen=True)
class CompiledScenePlan:
    """Frozen output of ``MapScene.compile_plan()``.

    The render phase is a pure reader of this plan: label placement,
    depth-occlusion culling, and decluttering decisions are all resolved at
    compile time from serialized inputs and never mutated during render.
    """

    recipe_hash: str
    camera_terrain_key: str
    label_plans: Mapping[str, Any]
    manifest: Any
    validation_report: "ValidationReport"
    frame: Any | None = None
    render_passes_json: str | None = None
    render_pass_inputs: Mapping[str, RenderPassInput] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.label_plans, _FrozenLabelPlans):
            object.__setattr__(self, "label_plans", _FrozenLabelPlans(self.label_plans))


def _native_scene_class() -> Any | None:
    try:
        from ._native import get_native_module

        native_module = get_native_module()
    except Exception:
        return None
    return getattr(native_module, "Scene", None)


def _is_native_adapter_unavailable(exc: BaseException) -> bool:
    exc_type = type(exc)
    return (
        exc_type.__module__ == "pyo3_runtime"
        and exc_type.__name__ == "PanicException"
        and "No suitable GPU adapter" in str(exc)
    )


def _terrain_dtype(terrain: "TerrainSource") -> Any:
    import numpy as np

    return np.dtype(terrain.dtype or "float32")


def _as_native_heightmap(data: Any, *, dtype: Any, source_label: str, nodata: Any = None) -> Any:
    import numpy as np

    from .io import _valid_dem_mask

    source = np.asanyarray(data)
    valid = _valid_dem_mask(np.asarray(source), nodata)
    if np.ma.isMaskedArray(source):
        valid &= ~np.ma.getmaskarray(source)
    heightmap = np.asarray(np.where(valid, source, 0) if not valid.all() else source, dtype=dtype)
    if not valid.all():
        heightmap = np.where(valid, heightmap.astype(np.float32), np.nan)
    if heightmap.ndim != 2:
        raise ValueError(f"MapScene native/offscreen terrain {source_label} input must be a 2D heightmap")
    return np.ascontiguousarray(heightmap.astype(np.float32, copy=False))


def _load_native_heightmap(terrain: "TerrainSource") -> Any | None:
    raw = _load_raw_heightmap(terrain)
    if raw is not None and terrain.style is not None:
        return terrain.style.apply(raw).heights
    return raw


def _load_raw_heightmap(terrain: "TerrainSource") -> Any | None:
    if terrain.style is not None:
        from .raster_style import _single
        values = _single(_thematic_source(terrain.data, terrain.path))
        marker = _metadata_dict(terrain.metadata).get("nodata")
        if marker is not None:
            import numpy as np
            from .io import _valid_dem_mask
            values = np.where(_valid_dem_mask(values, marker), values, np.nan)
        return values
    dtype = _terrain_dtype(terrain)
    if terrain.data is not None:
        return _as_native_heightmap(terrain.data, dtype=dtype, source_label="array", nodata=_metadata_dict(terrain.metadata).get("nodata"))
    if not terrain.path:
        return None
    path = Path(str(terrain.path))
    suffix = path.suffix.lower()
    if suffix not in {".npy", ".tif", ".tiff"} or not path.exists():
        return None

    import numpy as np

    if suffix == ".npy":
        return _as_native_heightmap(np.load(path), dtype=dtype, source_label=".npy", nodata=_metadata_dict(terrain.metadata).get("nodata"))

    from . import io

    nodata_policy = str(terrain.nodata_policy).lower()
    dem = io.load_dem(
        str(path),
        fill_nodata_values=nodata_policy != "preserve",
        dtype=dtype,
    )
    return _as_native_heightmap(dem.data, dtype=dtype, source_label="GeoTIFF", nodata=dem.nodata_value)


def _is_geotiff_path(path: Path) -> bool:
    return path.suffix.lower() in {".tif", ".tiff"}


def _raster_grid_from_path(path: Path, *, target_crs: str | None = None) -> dict[str, Any] | None:
    if not _is_geotiff_path(path) or not path.exists():
        return None
    try:
        import rasterio
    except Exception:
        return None
    if getattr(rasterio, "__forge3d_stub__", False):
        return None
    from .raster_registration import geotiff_registration

    try:
        with rasterio.open(path) as src:
            if src.transform is None:
                return None
            source_crs = str(src.crs) if src.crs is not None else None
            if source_crs is None and target_crs is None:
                return None
            if source_crs and target_crs and not _same_crs(source_crs, str(target_crs)):
                return None
            return {
                "crs": source_crs or str(target_crs),
                "transform": src.transform,
                "width": int(src.width),
                "height": int(src.height),
                "nodata": src.nodata,
                "registration": geotiff_registration(src),
                "registered_raster": True,
            }
    except (OSError, rasterio.errors.RasterioIOError):
        return None


def _usable_affine(value: Any) -> Any:
    """Parse an affine and reject singular/nonfinite transforms."""
    if value is None:
        return None
    try:
        from .alignment import _affine_from_metadata

        transform = _affine_from_metadata(value)
        coefficients = tuple(float(component) for component in transform.to_gdal())
        if not all(math.isfinite(component) for component in coefficients):
            return None
        if float(transform.a) * float(transform.e) - float(transform.b) * float(transform.d) == 0.0:
            return None
        return transform
    except Exception:
        return None


def _terrain_alignment_grid(
    terrain: "TerrainSource",
    *,
    target_crs: str | None = None,
    fallback_shape: Sequence[int] | None = None,
) -> dict[str, Any] | None:
    from .raster_registration import pixel_registration

    metadata = _metadata_dict(terrain.metadata)
    declared = (metadata.get("crs"), metadata.get("target_crs"), terrain.crs, target_crs)
    header = None
    if terrain.data is None and terrain.path:
        header_crs = metadata.get("crs") or metadata.get("target_crs") or terrain.crs or target_crs
        header = _raster_grid_from_path(Path(str(terrain.path)), target_crs=header_crs)

    width = metadata.get("width")
    if width is None:
        width = metadata.get("cols")
    height = metadata.get("height")
    if height is None:
        height = metadata.get("rows")
    if width is None and header is not None:
        width = header["width"]
    if height is None and header is not None:
        height = header["height"]
    if (width is None or height is None) and fallback_shape is not None and len(fallback_shape) >= 2:
        if height is None:
            height = int(fallback_shape[0])
        if width is None:
            width = int(fallback_shape[1])

    transform = metadata.get("transform")
    if transform is None:
        transform = metadata.get("geotransform")
    parsed_transform = _usable_affine(transform)
    if parsed_transform is None and header is not None:
        parsed_transform = _usable_affine(header["transform"])
    transform = parsed_transform

    crs = metadata.get("crs") or metadata.get("target_crs") or terrain.crs or target_crs
    if crs is None and header is not None:
        crs = header["crs"]
    if crs is None or transform is None or width is None or height is None:
        return None
    _require_terrain_grid_crs(str(crs), declared)
    if header is not None:
        _require_terrain_grid_crs(str(header["crs"]), declared)
        if "registration" in metadata and pixel_registration(metadata["registration"]) != header["registration"]:
            raise ValueError("terrain GeoTIFF registration differs from its declaration")
    registered_raster = "registration" in metadata or (
        header is not None and header.get("registered_raster", False)
    )
    reference_shape = fallback_shape
    if reference_shape is None and header is not None:
        reference_shape = (header["height"], header["width"])
    if reference_shape is not None and (int(height), int(width)) != tuple(reference_shape[:2]):
        if "registration" in metadata:
            raise ValueError("terrain array dimensions differ from its registration grid")
        # Explicit dimensions may intentionally describe a resampled
        # georeferencing grid. Keep them for span/building placement, but do
        # not claim the unresampled heightmap is a registered output raster.
        registered_raster = False
    return {
        "crs": str(crs),
        "transform": transform,
        "width": int(width),
        "height": int(height),
        "nodata": metadata.get("nodata", header["nodata"] if header is not None else None),
        "registration": pixel_registration(metadata.get("registration", header["registration"] if header is not None else "area")),
        "registered_raster": registered_raster,
    }


def _require_terrain_grid_crs(crs: str, declarations: Sequence[str | None]) -> None:
    for declared in declarations:
        if declared and not _same_crs(crs, declared):
            raise ValueError(
                f"terrain grid CRS mismatch ({crs} to {declared}); align the terrain before rendering"
            )


def _registered_screen_grid(recipe: "SceneRecipe") -> Any | None:
    if _mapscene_effective_camera_mode(recipe) != "screen":
        return None
    shape = getattr(recipe.terrain.data, "shape", None)
    grid = _terrain_alignment_grid(
        recipe.terrain, target_crs=recipe.target_crs or recipe.terrain.crs, fallback_shape=shape,
    )
    return grid if grid is not None and grid["registered_raster"] else None


def _mapscene_output_grid(recipe: "SceneRecipe") -> Any | None:
    grid = _registered_screen_grid(recipe)
    if grid is None or recipe.output is None:
        return None
    from .alignment import _affine_from_metadata
    from .preparation import PreparationGrid
    from .raster_registration import sample_extent_output_grid

    source = PreparationGrid(
        grid["crs"], grid["width"], grid["height"],
        _affine_from_metadata(grid["transform"]).to_gdal(), registration=grid["registration"],
    )
    return sample_extent_output_grid(source, recipe.output.width, recipe.output.height)


def _require_mapscene_geotiff_grid(recipe: "SceneRecipe") -> Any:
    if recipe.output.hdr or recipe.output.bit_depth != 8:
        raise ValueError("MapScene GeoTIFF beauty uses the native 8-bit RGBA frame")
    grid = _mapscene_output_grid(recipe)
    if grid is None:
        raise ValueError("not_georeferenceable: GeoTIFF requires registered orthographic screen terrain")
    return grid


def _resize_nearest_rgba(image: Any, target_shape: Sequence[int] | None) -> Any:
    if target_shape is None:
        return image

    import numpy as np

    target_h = int(target_shape[0])
    target_w = int(target_shape[1])
    if target_h <= 0 or target_w <= 0 or image.shape[:2] == (target_h, target_w):
        return image
    src_h, src_w = image.shape[:2]
    sample_y = np.clip(np.arange(target_h) * src_h // target_h, 0, src_h - 1)
    sample_x = np.clip(np.arange(target_w) * src_w // target_w, 0, src_w - 1)
    return np.ascontiguousarray(image[sample_y[:, None], sample_x[None, :]])


def _raster_to_rgba8(data: Any, validity_mask: Any = None) -> Any:
    import numpy as np

    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3:
        raise ValueError("MapScene raster overlay must be 2D grayscale or 3D bands")
    if arr.shape[0] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
        arr = np.moveaxis(arr, 0, -1)
    if arr.shape[2] not in (1, 3, 4):
        raise ValueError("MapScene raster overlay must have 1, 3, or 4 bands")

    arr = arr.astype(np.float32, copy=False)
    valid = np.all(np.isfinite(arr), axis=2)
    if validity_mask is not None:
        valid &= np.asarray(validity_mask, dtype=bool)
    color = arr[..., :3] if arr.shape[2] == 4 else arr
    finite = color[valid]
    if finite.size and (float(finite.min()) < 0.0 or float(finite.max()) > 255.0):
        lo, hi = float(finite.min()), float(finite.max())
        color = (color - lo) * (255.0 / max(hi - lo, 1.0e-8))
    color = np.where(valid[..., None], color, 0)
    color = np.clip(color, 0.0, 255.0).astype(np.uint8)
    rgba = np.empty((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = color
    alpha = arr[..., 3] if arr.shape[2] == 4 else np.full(valid.shape, 255)
    rgba[..., 3] = np.clip(np.where(valid, alpha, 0), 0, 255).astype(np.uint8)

    return np.ascontiguousarray(rgba)


def _load_native_raster_overlay(
    layer: "RasterOverlay",
    target_shape: Sequence[int] | None = None,
    *,
    target_grid: Mapping[str, Any] | None = None,
) -> Any | None:
    if layer.style is not None:
        return _styled_raster_result(layer).rgba
    if not layer.path:
        return None
    path = Path(str(layer.path))
    suffix = path.suffix.lower()
    if suffix not in {".png", ".tif", ".tiff"} or not path.exists():
        return None

    import numpy as np

    if suffix == ".png":
        from ._png import load_png_rgba

        overlay = np.ascontiguousarray(load_png_rgba(path).astype(np.uint8, copy=False))
    else:
        try:
            import rasterio
        except Exception as exc:
            raise ImportError(
                "rasterio is required for MapScene GeoTIFF raster overlays. "
                "Install with: pip install rasterio (or pip install 'forge3d[raster]')."
            ) from exc
        if getattr(rasterio, "__forge3d_stub__", False):
            raise ImportError(
                "rasterio is required for MapScene GeoTIFF raster overlays. "
                "Install with: pip install rasterio (or pip install 'forge3d[raster]')."
            )
        if target_grid is not None:
            from . import alignment as _alignment

            metadata = _metadata_dict(layer.metadata)
            resampling = str(metadata.get("alignment_resampling") or metadata.get("resampling") or "nearest")
            result = _alignment.resample_raster_to_grid(
                path,
                target_grid,
                resampling=resampling,
                dst_nodata=metadata.get("dst_nodata", metadata.get("nodata")),
                registration_conversion=metadata.get("registration_conversion"),
            )
            samples = result["array"]
            if samples.ndim == 3:
                samples = np.moveaxis(samples, 0, -1)
            overlay = _raster_to_rgba8(samples, result["validity_mask"])
        else:
            with rasterio.open(path) as src:
                overlay = _raster_to_rgba8(np.moveaxis(src.read(), 0, -1),
                                           np.min(src.read_masks(), axis=0) > 0)
    return _resize_nearest_rgba(overlay, target_shape)


def _thematic_source(data: Any, path: Any) -> Any:
    import numpy as np
    if data is not None:
        return data
    if path is None or not Path(path).is_file():
        raise ValueError("missing_external_asset: thematic raster source is unavailable")
    if Path(path).suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    from . import gis
    return gis.read_raster(path, masked=True)


def _styled_raster_result(
    layer: "RasterOverlay", *, terrain_grid: Mapping[str, Any] | None = None,
    target_registration: str | None = None,
) -> Any:
    from .raster_registration import geotiff_registration, pixel_registration, require_compatible_registration
    from .raster_style import BivariateRasterStyle, CategoricalRasterStyle

    target = terrain_grid["registration"] if terrain_grid is not None else target_registration
    if isinstance(layer.style, CategoricalRasterStyle):
        from ._map_scene_rasters import categorical_overlay_indices

        base, _ = categorical_overlay_indices(layer, terrain_grid, target)
        return layer.style._result_from_indices(base)

    metadata = _metadata_dict(layer.metadata)
    conversion = metadata.get("registration_conversion")

    def load(data, path, declared, target):
        if (data is None and path is not None and terrain_grid is not None
                and _is_geotiff_path(Path(path)) and Path(path).is_file()):
            from .alignment import _require_rasterio, resample_raster_to_grid

            with _require_rasterio().open(path) as dataset:
                stored = geotiff_registration(dataset)
            if declared is not None and pixel_registration(declared) != stored:
                raise ValueError("thematic raster registration differs from its declaration")
            aligned = resample_raster_to_grid(
                path, dict(terrain_grid, nodata=None), resampling="nearest",
                registration_conversion=conversion,
                dst_nodata=metadata.get("dst_nodata"),
            )
            return {"array": aligned["array"], "mask": aligned["validity_mask"]}, terrain_grid["registration"]
        source = _thematic_source(data, path)
        info = source.get("info") if isinstance(source, Mapping) else None
        stored = info.get("registration") if isinstance(info, Mapping) else None
        if stored is not None and declared is not None and stored != declared:
            raise ValueError("thematic raster registration differs from its declaration")
        registration = pixel_registration(stored if stored is not None else "area" if declared is None else declared)
        if target is not None:
            require_compatible_registration(registration, target, conversion)
        if terrain_grid is not None and isinstance(info, Mapping):
            aligned = _align_decoded_thematic(source, info, terrain_grid)
            if aligned is not source:
                return aligned, terrain_grid["registration"]
        return source, registration

    source, source_registration = load(layer.data, layer.path, metadata.get("registration"), target)
    if isinstance(layer.style, BivariateRasterStyle):
        secondary, _ = load(
            layer.secondary_data, layer.secondary_path, metadata.get("secondary_registration"), source_registration,
        )
        return layer.style.apply(source, secondary)
    return layer.style.apply(source)


def _decoded_thematic_grid(info: Mapping[str, Any]) -> tuple[Any, Any]:
    transform = info.get("transform")
    authority = info.get("crs_authority")
    crs = info.get("crs_wkt")
    if not crs and authority and authority.get("name") and authority.get("code"):
        crs = f"{authority['name']}:{authority['code']}"
    if transform is None and not crs:
        return None, None
    if transform is None or not crs:
        raise ValueError("decoded thematic raster requires both CRS and affine for alignment")

    import numpy as np
    from affine import Affine
    affine = Affine(*transform)
    if not all(np.isfinite(transform)) or affine.determinant == 0:
        raise ValueError("decoded thematic raster requires a finite, invertible affine")
    return crs, affine


def _align_decoded_thematic(source: Mapping[str, Any], info: Mapping[str, Any],
                            target: Mapping[str, Any]) -> Any:
    crs, affine = _decoded_thematic_grid(info)
    if affine is None:
        return source

    import numpy as np
    from rasterio.warp import Resampling, reproject
    from .alignment import _affine_from_metadata
    from .raster_style import _single

    values = _single(source)
    if values.shape != (info.get("height"), info.get("width")):
        raise ValueError("decoded thematic raster dimensions differ from its grid")
    samples = values.astype(np.float64, copy=True)
    samples[~np.isfinite(samples)] = np.nan
    destination = np.full((target["height"], target["width"]), np.nan)
    reproject(samples, destination, src_transform=affine, src_crs=crs, src_nodata=np.nan,
              dst_transform=_affine_from_metadata(target["transform"]), dst_crs=target["crs"],
              dst_nodata=np.nan, resampling=Resampling.nearest)
    return destination


def _mapscene_thematic_surface(recipe: "SceneRecipe", shape: Sequence[int]) -> Any | None:
    styled = [layer for layer in recipe.layers if isinstance(layer, RasterOverlay) and layer.style is not None]
    # This native pass has one colour source, just as its existing colormap
    # path does. Do not silently ignore or screen-composite another source.
    from ._map_scene_rasters import raster_route_blocks
    if blocks := raster_route_blocks(recipe):
        raise MapSceneNativeUnavailable(blocks)
    from ._map_scene_materials import material_surface_stack, drape_physical_vectors
    from .geospatial_materials import MaterialRasterStyle
    if any(isinstance(layer.style, MaterialRasterStyle) for layer in styled):
        result = material_surface_stack(recipe, shape)
        return drape_physical_vectors(recipe, shape, result)
    if styled:
        grid = _terrain_alignment_grid(recipe.terrain, fallback_shape=shape)
        result = _styled_raster_result(styled[0], terrain_grid=grid, target_registration="area")
        from .terrain_materials import TerrainMaterialStyle
        if isinstance(recipe.terrain.style, TerrainMaterialStyle):
            from .raster_style import RasterStyleResult, CategoricalRasterStyle
            if not isinstance(styled[0].style, CategoricalRasterStyle):
                raise ValueError("combined terrain material requires an aligned categorical raster")
            ground = recipe.terrain.style.apply(_load_raw_heightmap(recipe.terrain))
            if result.rgba.shape != ground.rgba.shape:
                raise ValueError("shape_mismatch: categorical raster must match the terrain material grid")
            rgba = ground.rgba.copy()
            valid = result.valid_mask & ground.valid_mask
            rgba[valid] = result.rgba[valid]
            result = RasterStyleResult(rgba, ground.valid_mask, result.legend, heights=ground.heights)
    elif recipe.terrain.style is not None:
        result = recipe.terrain.style.apply(_load_raw_heightmap(recipe.terrain))
    else:
        return drape_physical_vectors(recipe, shape, None)
    if tuple(result.valid_mask.shape) != tuple(shape):
        raise ValueError("shape_mismatch: thematic raster must match the terrain grid; align sources before styling")
    return drape_physical_vectors(recipe, shape, result)


def _load_python_raster_overlays(
    recipe: "SceneRecipe",
    *,
    target_grid: Mapping[str, Any] | None,
) -> tuple[list[tuple["RasterOverlay", Any]], list[dict[str, Any]]]:
    """Load RasterOverlay payloads for the deterministic Python compositor.

    Returns (loaded (layer, rgba) pairs in recipe order, diagnostic blocks).
    A missing or unreadable source is a fatal diagnostic: the compositor is an
    honest CPU implementation for loaded pixels, never a placeholder source.
    """

    raster_layers = [layer for layer in recipe.layers if isinstance(layer, RasterOverlay) and layer.style is None]
    if not raster_layers:
        return [], []
    overlays: list[tuple["RasterOverlay", Any]] = []
    blocks: list[dict[str, Any]] = []
    for layer in raster_layers:
        layer_id = _layer_id(layer, "layer")
        overlay = _load_native_raster_overlay(layer, target_grid=target_grid)
        if overlay is None:
            blocks.append(
                diagnostic_block(
                    layer=layer_id,
                    reason=(
                        "raster overlay data is unavailable (missing path, unreadable "
                        "file, or unsupported format); no placeholder pixels are permitted"
                    ),
                    required_native="readable RasterOverlay source",
                )
            )
            continue
        overlays.append((layer, overlay))
    return overlays, blocks


from .map_scene_frame import (  # noqa: E402 - public result type of MapScene.render
    FRAME_PLANES,
    MapSceneFrame,
    TerrainFrameProjection,
    validate_plane as validate_frame_plane,
)


def _numpy_to_exr_writer() -> Any | None:
    from ._native import get_native_symbol

    return get_native_symbol("numpy_to_exr")


def _write_exr_array(path: Path, array: Any, *, channel_prefix: str) -> None:
    writer = _numpy_to_exr_writer()
    if writer is None:
        raise RuntimeError("EXR output requires the native numpy_to_exr writer")
    import numpy as np

    writer(str(path), np.ascontiguousarray(array, dtype=np.float32), channel_prefix=channel_prefix)


@dataclass
class _MapSceneNativeRenderResult:
    rgba: Any
    aov_frame: Any | None = None
    hdr_frame: Any | None = None
    hdr_overlay_mask: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # VERITAS: per-pixel source-id map + contributing-tile records captured
    # at composite time (populated only when provenance emission is on).
    source_map: Any | None = None
    contributing_tiles: list[dict[str, Any]] | None = None
    # The exact TerrainRenderParams this frame was drawn with, and whether the
    # renderer used the shared (interactive) camera matrices. Together they are
    # the frame's terrain projection; overlays must not rebuild a second set.
    terrain_params: Any | None = None
    projection_shared_frame: bool = False


@dataclass
class _CategoricalRenderHistory:
    previous: Any | None
    previous_sha256: str | None = None
    current: Any | None = None


def _aov_arrays_for_rgba(recipe: "SceneRecipe", rgba: Any, requested: Sequence[str]) -> dict[str, Any]:
    import numpy as np

    rgb = np.asarray(rgba[..., :3], dtype=np.float32) / 255.0
    height, width = rgb.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    denom_x = max(1.0, float(width - 1))
    denom_y = max(1.0, float(height - 1))
    result: dict[str, Any] = {}
    for item in requested:
        name = str(item).lower()
        if name == "albedo":
            result[name] = rgb
        elif name == "normal":
            normal = np.zeros((height, width, 3), dtype=np.float32)
            normal[..., 2] = 1.0
            result[name] = normal
        elif name == "depth":
            result[name] = (yy / denom_y).astype(np.float32)
        elif name == "uv":
            result[name] = np.dstack((xx / denom_x, yy / denom_y)).astype(np.float32)
    return result


def _resize_nearest_array(array: Any, target_shape: Sequence[int], *, pixel_centres: bool = False) -> Any:
    import numpy as np

    arr = np.asarray(array)
    target_h = int(target_shape[0])
    target_w = int(target_shape[1])
    if target_h <= 0 or target_w <= 0 or arr.shape[:2] == (target_h, target_w):
        return np.ascontiguousarray(arr)
    src_h, src_w = arr.shape[:2]
    def indices(source_size, target_size):
        steps = np.arange(target_size)
        if pixel_centres:
            return (2 * steps + 1) * source_size // (2 * target_size)
        return steps * source_size // target_size

    sample_y = indices(src_h, target_h)
    sample_x = indices(src_w, target_w)
    return np.ascontiguousarray(arr[sample_y[:, None], sample_x[None, :]])


def _native_aov_array(aov_frame: Any, name: str, target_shape: Sequence[int], *, pixel_centres: bool = False) -> Any:
    getter = getattr(aov_frame, name, None)
    if getter is None:
        raise RuntimeError(f"Native terrain AOV frame does not expose {name!r}")
    return _resize_nearest_array(getter(), target_shape, pixel_centres=pixel_centres)


def _mapscene_frame_planes(
    recipe: "SceneRecipe", rgba: Any, aov_frame: Any | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The requested AOV planes of one native frame, read once and checked.

    Returns ``(exports, planes)``. ``exports`` are the arrays the AOV files are
    written from, exactly as before (each read from the `AovFrame` that
    produced ``rgba`` and resampled to the output size); ``planes`` are their
    validated, read-only copies in the `MapSceneFrame` layout. A requested
    plane the frame did not produce, or one that fails validation, raises
    before anything is published.
    """
    output = recipe.output
    requested = [name for name in (output.aovs if output is not None else ()) if name != "class_id"]
    if not requested:
        return {}, {}
    unsupported = sorted(set(requested) - set(FRAME_PLANES))
    if unsupported:
        raise RuntimeError(
            "MapScene native AOV export supports albedo, normal, depth, and class_id; "
            f"unsupported: {', '.join(unsupported)}"
        )
    if aov_frame is None:
        raise RuntimeError(
            f"MapScene requested AOV plane(s) {requested}, but the native render returned no AovFrame"
        )
    # The native AovFrame reports each plane with ``has_<name>``; a frame
    # without the flag (an adapter) is read through its getter, which
    # `_native_aov_array` refuses explicitly when absent.
    missing = [name for name in requested if getattr(aov_frame, f"has_{name}", True) is False]
    if missing:
        raise RuntimeError(
            f"MapScene requested AOV plane(s) {missing}, but the native frame did not produce them"
        )
    pixel_centres = _registered_screen_grid(recipe) is not None
    height, width = int(rgba.shape[0]), int(rgba.shape[1])
    exports: dict[str, Any] = {}
    planes: dict[str, Any] = {}
    for name in requested:
        exports[name] = _native_aov_array(aov_frame, name, rgba.shape[:2], pixel_centres=pixel_centres)
        planes[name] = validate_frame_plane(name, exports[name], height, width)
    return exports, planes


def _write_mapscene_aovs(
    target_path: Path,
    recipe: "SceneRecipe",
    rgba: Any,
    *,
    aov_frame: Any | None = None,
    require_native: bool = False,
    arrays: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    output = recipe.output
    if output is None or not output.aovs:
        return {}
    if arrays is not None:
        # Planes already read and checked from this frame's AovFrame.
        arrays = {name: arrays[name] for name in output.aovs if name != "class_id"}
    elif aov_frame is None:
        if require_native:
            raise RuntimeError("MapScene native AOV export requires a renderer AovFrame")
        arrays = _aov_arrays_for_rgba(recipe, rgba, output.aovs)
    else:
        unsupported = sorted(set(output.aovs) - {"albedo", "normal", "depth", "class_id"})
        if unsupported:
            raise RuntimeError(
                "MapScene native AOV export supports albedo, normal, depth, and class_id; "
                f"unsupported: {', '.join(unsupported)}"
            )
        pixel_centres = _registered_screen_grid(recipe) is not None
        arrays = {
            name: _native_aov_array(aov_frame, name, rgba.shape[:2], pixel_centres=pixel_centres)
            for name in output.aovs if name != "class_id"
        }
    written: dict[str, str] = {}
    stem = target_path.with_suffix("")
    if "class_id" in output.aovs:
        import numpy as np
        from ._map_scene_rasters import area_majority_layer
        layer = area_majority_layer(recipe)
        if aov_frame is None or layer is None:
            raise RuntimeError("class_id requires an area-majority native categorical raster frame")
        indices = _native_aov_array(aov_frame, "_class_indices", rgba.shape[:2],
                                    pixel_centres=_registered_screen_grid(recipe) is not None)
        class_ids = np.asarray([0, *layer.style.palette], dtype=np.int64)
        path = stem.parent / f"{stem.name}_aov-class_id.npz"
        np.savez(path, class_id=class_ids[indices], valid=indices != 0)
        written["class_id"] = str(path)
    for name, array in arrays.items():
        path = stem.parent / f"{stem.name}_aov-{name}.exr"
        _write_exr_array(path, array, channel_prefix=name)
        written[name] = str(path)
    return written


def _deep_merge_mapping(base: Mapping[str, Any] | None, updates: Mapping[str, Any] | None) -> dict[str, Any]:
    merged = copy.deepcopy(dict(base or {}))
    for key, value in dict(updates or {}).items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge_mapping(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _mapscene_preset_for_name(name: str) -> dict[str, Any] | None:
    if str(name).strip().lower() in {"", "default", "daylight"}:
        return None
    try:
        from . import presets

        return dict(presets.get(name))
    except Exception:
        return None


def _terrain_scene_diagonal(terrain: "TerrainSource") -> float:
    import numpy as np

    metadata = _metadata_dict(terrain.metadata)
    width = float(metadata.get("width") or metadata.get("cols") or 1.0)
    height = float(metadata.get("height") or metadata.get("rows") or 1.0)
    resolution = _metadata_resolution(metadata)
    if resolution is not None:
        return float(max(max(1.0, width) * resolution[0], max(1.0, height) * resolution[1]))
    grid = _terrain_alignment_grid(terrain)
    if grid is not None:
        from .alignment import _affine_from_metadata, _require_rasterio

        try:
            rasterio = _require_rasterio()
        except ImportError:
            pass
        else:
            try:
                crs = rasterio.crs.CRS.from_user_input(grid["crs"])
                if crs.is_projected and crs.linear_units_factor[1] == 1:
                    transform = _affine_from_metadata(grid["transform"])
                    span = max(
                        grid["width"] * math.hypot(transform.a, transform.d),
                        grid["height"] * math.hypot(transform.b, transform.e),
                    )
                    if math.isfinite(span) and span > 0:
                        return span
            except (ValueError, TypeError, rasterio.errors.CRSError):
                pass
    if terrain.data is not None:
        arr = np.asarray(terrain.data)
        if arr.ndim >= 2:
            return float(max(max(1, arr.shape[1]), max(1, arr.shape[0])))
    return float(max(max(1.0, width), max(1.0, height)))


def _sun_direction_from_preset(sun: Mapping[str, Any]) -> tuple[float, float, float] | None:
    direction = sun.get("direction")
    if isinstance(direction, Sequence) and not isinstance(direction, (str, bytes)) and len(direction) == 3:
        return (float(direction[0]), float(direction[1]), float(direction[2]))
    if "azimuth_deg" not in sun or "elevation_deg" not in sun:
        return None
    azimuth = math.radians(float(sun["azimuth_deg"]))
    elevation = math.radians(float(sun["elevation_deg"]))
    return (
        math.cos(elevation) * math.sin(azimuth),
        math.sin(elevation),
        math.cos(elevation) * math.cos(azimuth),
    )


def _sun_angles_from_direction(direction: Sequence[float] | None) -> tuple[float, float]:
    if direction is None or len(direction) < 3:
        return (135.0, 35.0)
    x, y, z = (float(direction[0]), float(direction[1]), float(direction[2]))
    length = math.sqrt(x * x + y * y + z * z)
    if length <= 1.0e-8:
        return (135.0, 35.0)
    return (
        math.degrees(math.atan2(x, z)),
        math.degrees(math.asin(max(-1.0, min(1.0, y / length)))),
    )


def _heightmap_domain(heightmap: Any) -> tuple[float, float]:
    import numpy as np

    finite = np.asarray(heightmap, dtype=np.float32)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return (0.0, 1.0)
    lo = float(finite.min())
    hi = float(finite.max())
    if lo == hi:
        hi = lo + 1.0
    return (lo, hi)


def _mapscene_nodata_heightmap(heightmap: Any) -> tuple[Any, float | None]:
    """Turn non-finite (no-data) heightmap cells into renderer holes.

    No-data cells are filled just below the lowest valid height, and the
    returned threshold tells the terrain shader to leave every fragment under
    it empty: not shaded, and attributed to no source. Returns the heightmap
    unchanged and ``None`` when every cell is finite.
    """
    import numpy as np

    arr = np.asarray(heightmap, dtype=np.float32)
    valid = np.isfinite(arr)
    if valid.all():
        return heightmap, None
    if not valid.any():
        raise ValueError("MapScene terrain heightmap has no finite heights")
    lo = float(arr[valid].min())
    hi = float(arr[valid].max())
    # The drop below the lowest valid height is 0.1% of the relief, too small
    # to read as a wall, but never under 64 float32 steps at this magnitude so
    # interpolated heights keep valid and no-data cells apart.
    ulp = float(np.spacing(np.float32(max(abs(lo), abs(hi), 1.0))))
    step = max(1e-3 * (hi - lo), 64.0 * ulp)
    filled = np.where(valid, arr, np.float32(lo - step)).astype(np.float32)
    return np.ascontiguousarray(filled), lo - 0.5 * step


def _write_minimal_hdr(path: Path) -> None:
    """A flat 2x2 environment for recipes that name no IBL.

    Goes through the public `forge3d.io.write_hdr` encoder. The radiance
    values are exact 1/256 steps, so the file stays byte-identical to the
    canonical ``[180, 190, 205, 128]`` quad fixture.
    """
    import numpy as np

    from .io import write_hdr

    write_hdr(path, np.full((2, 2, 3), [180 / 256, 190 / 256, 205 / 256], dtype=np.float32))


def _recipe_sky_model(recipe: "SceneRecipe") -> str | None:
    """The requested ``settings['sky']['model']`` of an enabled sky, if any."""
    sky = _metadata_dict(recipe.lighting.settings).get("sky")
    if not isinstance(sky, Mapping) or not bool(sky.get("enabled", False)):
        return None
    return str(sky.get("model", "hosek-wilkie"))


def _requested_ibl_source(recipe: "SceneRecipe") -> Any:
    ibl = _metadata_dict(recipe.lighting.settings).get("ibl")
    if not isinstance(ibl, Mapping):
        return None
    for key in ("path", "hdr_path", "environment_path", "builtin"):
        if ibl.get(key):
            return ibl.get(key)
    return None


def _native_ibl_path(recipe: "SceneRecipe") -> tuple[str, bool]:
    import tempfile

    settings = _metadata_dict(recipe.lighting.settings)
    ibl = settings.get("ibl") if isinstance(settings.get("ibl"), Mapping) else {}
    for key in ("path", "hdr_path", "environment_path"):
        value = ibl.get(key) if isinstance(ibl, Mapping) else None
        if value and Path(str(value)).exists():
            return str(value), False
    builtin = ibl.get("builtin") if isinstance(ibl, Mapping) else None
    if builtin:
        from .terrain_demo import _builtin_ibl_path

        builtin_path = _builtin_ibl_path(builtin, prefer_local_assets=False)
        if builtin_path is not None:
            return str(builtin_path), False
    handle = tempfile.NamedTemporaryFile(suffix=".hdr", delete=False)
    hdr_path = Path(handle.name)
    handle.close()
    _write_minimal_hdr(hdr_path)
    return str(hdr_path), True


def _mapscene_aa_seed(recipe: "SceneRecipe") -> int | None:
    profile = recipe.reproducibility_profile
    return None if profile is None else int(profile.seed)


def _mapscene_denoise_enabled(output: "OutputSpec" | None) -> bool:
    return output is not None and str(output.denoiser).lower() not in {"", "none", "off"}


def _mapscene_aov_settings(
    output: "OutputSpec" | None,
    *,
    force_guidance: bool = False,
) -> Any | None:
    from .terrain_params import AovSettings

    requested = tuple(str(item).lower() for item in (output.aovs if output is not None else ()))
    unsupported = sorted(set(requested) - {"albedo", "normal", "depth", "class_id"})
    if unsupported:
        raise ValueError(
            "MapScene native terrain AOVs support albedo, normal, depth, and class_id; "
            f"unsupported: {', '.join(unsupported)}"
        )
    enabled = bool(requested) or bool(force_guidance)
    return AovSettings(
        enabled=enabled,
        albedo=("albedo" in requested) or force_guidance,
        normal=("normal" in requested) or force_guidance,
        depth=("depth" in requested) or force_guidance,
        format="exr",
    )


def _mapscene_unlit_albedo(recipe: "SceneRecipe") -> bool:
    """Thematic publications can use native unlit albedo as the display frame."""
    return bool(_metadata_dict(recipe.lighting.settings).get("unlit_albedo"))


def _unlit_albedo_rgba(aov_frame: Any, output: "OutputSpec", *, pixel_centres: bool = False) -> Any:
    """Encode the native linear albedo as the opaque sRGB RGBA8 frame."""
    import numpy as np

    if aov_frame is None:
        raise MapSceneNativeUnavailable(diagnostic_block(
            layer="terrain", reason="unlit_albedo requires the native albedo AOV",
            required_native="TerrainRenderer.render_with_aov"))
    linear = _native_aov_array(aov_frame, "albedo", (output.height, output.width),
                               pixel_centres=pixel_centres)[..., :3].astype(np.float64)
    linear = np.clip(linear, 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    rgba = np.full((*linear.shape[:2], 4), 255, np.uint8)
    rgba[..., :3] = np.rint(srgb * 255)
    return rgba


def _mapscene_denoise_settings(output: "OutputSpec" | None) -> Any | None:
    from .terrain_params import DenoiseSettings

    if not _mapscene_denoise_enabled(output):
        return DenoiseSettings(enabled=False, method="none")
    return DenoiseSettings(enabled=True, method=str(output.denoiser).lower())


def _mapscene_offline_settings(output: "OutputSpec") -> Any:
    from .terrain_params import OfflineQualitySettings

    samples = max(1, int(output.samples))
    batch = max(1, min(4, samples))
    return OfflineQualitySettings(
        enabled=True,
        adaptive=False,
        max_samples=samples,
        min_samples=min(4, samples),
        batch_size=batch,
    )


def _mapscene_shadow_settings(shadow_config: Any) -> Any:
    from .terrain_params import ShadowSettings

    settings = ShadowSettings(
        enabled=shadow_config.enabled if shadow_config else True,
        technique=shadow_config.technique.upper() if shadow_config else "PCSS",
        resolution=shadow_config.map_size if shadow_config else 4096,
        cascades=shadow_config.cascades if shadow_config else 3,
        max_distance=4000.0,
        softness=1.5,
        intensity=0.8,
        slope_scale_bias=0.001,
        depth_bias=shadow_config.moment_bias if shadow_config else 0.0005,
        normal_bias=0.0002,
        min_variance=1e-4,
        light_bleed_reduction=0.5,
        evsm_exponent=40.0,
        fade_start=1.0,
        pcss_blocker_radius=shadow_config.pcss_blocker_radius if shadow_config else 6.0,
        pcss_filter_radius=shadow_config.pcss_filter_radius if shadow_config else 4.0,
        light_size=shadow_config.light_size if shadow_config else 1.0,
    )
    settings.validate_for_terrain()
    return settings


def _mapscene_pom_settings(settings: Mapping[str, Any]) -> Any | None:
    """Parallax occlusion mapping from ``lighting.settings["pom"]``.

    Absent keeps the renderer default (POM on). ``False`` or ``{"enabled": False}``
    disables it; a mapping overrides individual PomSettings fields.
    """
    config = settings.get("pom")
    if config is None:
        return None
    from .terrain_params import PomSettings

    fields = {
        "enabled": True,
        "mode": "Occlusion",
        "scale": 0.04,
        "min_steps": 12,
        "max_steps": 40,
        "refine_steps": 4,
        "shadow": True,
        "occlusion": True,
    }
    if isinstance(config, bool):
        fields["enabled"] = config
    elif isinstance(config, Mapping):
        unknown = sorted(set(config) - set(fields))
        if unknown:
            raise ValueError(f"unknown pom settings: {unknown}")
        fields.update(config)
    else:
        raise TypeError("lighting.settings['pom'] must be a bool or a mapping")
    if not fields["enabled"]:
        fields.update(scale=0.0, min_steps=1, max_steps=1, refine_steps=0, shadow=False, occlusion=False)
    return PomSettings(**fields)


def _mapscene_material_settings(recipe: "SceneRecipe") -> Any | None:
    from .terrain_params import MaterialLayerSettings

    metadata = _metadata_dict(recipe.terrain.metadata)
    material_data = metadata.get("material_maps")
    if material_data is None:
        material_data = metadata.get("materials")
    if not isinstance(material_data, Mapping):
        return None

    kwargs: dict[str, Any] = {}
    for field_name, alias in (
        ("normal_path", "normal"),
        ("roughness_path", "roughness"),
        ("mask_path", "mask"),
    ):
        value = material_data.get(field_name)
        if value is None:
            value = material_data.get(alias)
        if value is not None:
            kwargs[field_name] = str(value)

    if "physical_normals" in material_data:
        if not isinstance(material_data["physical_normals"], bool):
            raise ValueError("material physical_normals must be a bool")
        kwargs["physical_normals"] = material_data["physical_normals"]
    return MaterialLayerSettings(**kwargs) if kwargs else None


def _mapscene_water_settings(recipe: "SceneRecipe") -> Any | None:
    from .terrain_params import WaterSettings

    terrain_metadata = _metadata_dict(recipe.terrain.metadata)
    lighting_settings = _metadata_dict(recipe.lighting.settings)
    data = terrain_metadata.get("water") if isinstance(terrain_metadata.get("water"), Mapping) else None
    if data is None:
        data = lighting_settings.get("water") if isinstance(lighting_settings.get("water"), Mapping) else None
    if data is None:
        return None
    return WaterSettings(
        enabled=bool(data.get("enabled", data.get("auto_mask", data.get("mask_path") is not None))),
        auto_mask=bool(data.get("auto_mask", False)),
        mask_path=(str(data.get("mask_path")) if data.get("mask_path") is not None else None),
        level=(float(data.get("level")) if data.get("level") is not None else None),
        slope_threshold=float(data.get("slope_threshold", 0.02)),
    )


def _mapscene_water_mask(recipe: "SceneRecipe", heightmap: Any) -> Any | None:
    import numpy as np

    settings = _mapscene_water_settings(recipe)
    if settings is None or not bool(settings.enabled):
        return None
    if settings.mask_path:
        path = Path(settings.mask_path)
        if path.suffix.lower() == ".npy":
            return np.ascontiguousarray(np.load(path).astype(np.float32, copy=False))
        from ._png import load_png_rgba

        rgba = load_png_rgba(path)
        return np.ascontiguousarray((rgba[..., 0].astype(np.float32) / 255.0))
    if settings.auto_mask:
        from .gis import derive_water_mask

        return derive_water_mask(
            heightmap,
            level=settings.level,
            slope_threshold=settings.slope_threshold,
        )
    return None


def _mapscene_cloud_settings(recipe: "SceneRecipe") -> Any | None:
    from .terrain_params import CloudSettings

    data = _mapscene_cloud_config(recipe)
    if data is None:
        return None
    shadows_enabled = bool(data.get("shadows_enabled", data.get("shadow_enabled", False)))
    return CloudSettings(
        enabled=bool(data.get("enabled", shadows_enabled)),
        shadows_enabled=shadows_enabled,
        coverage=float(data.get("coverage", 0.5)),
        density=float(data.get("density", 0.5)),
        shadow_strength=float(data.get("shadow_strength", data.get("shadow_intensity", 0.35))),
        quality=str(data.get("quality", "medium")),
        shadow_offset_x=float(data.get("shadow_offset_x", data.get("wind_offset_x", 0.0))),
        shadow_offset_y=float(data.get("shadow_offset_y", data.get("wind_offset_y", 0.0))),
    )


def _mapscene_cloud_config(recipe: "SceneRecipe") -> Mapping[str, Any] | None:
    terrain_metadata = _metadata_dict(recipe.terrain.metadata)
    lighting_settings = _metadata_dict(recipe.lighting.settings)
    data = terrain_metadata.get("clouds") if isinstance(terrain_metadata.get("clouds"), Mapping) else None
    if data is None:
        data = lighting_settings.get("clouds") if isinstance(lighting_settings.get("clouds"), Mapping) else None
    if data is None:
        data = lighting_settings.get("cloud") if isinstance(lighting_settings.get("cloud"), Mapping) else None
    if data is None:
        return None
    return data


def _apply_mapscene_cloud_shadow(rgba: Any, recipe: "SceneRecipe") -> tuple[Any, dict[str, Any]]:
    """Legacy non-rendering reference utility; native frames must never call it."""
    settings = _mapscene_cloud_settings(recipe)
    if settings is None or not bool(settings.enabled) or not bool(settings.shadows_enabled):
        return rgba, {}

    import numpy as np

    out = np.ascontiguousarray(np.asarray(rgba, dtype=np.uint8).copy())
    height, width = out.shape[:2]
    cloud_config = _mapscene_cloud_config(recipe) or {}
    offset_x = float(cloud_config.get("shadow_offset_x", cloud_config.get("wind_offset_x", 0.0)))
    offset_y = float(cloud_config.get("shadow_offset_y", cloud_config.get("wind_offset_y", 0.0)))
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    scale = {"low": 2.0, "medium": 3.0, "high": 4.5, "ultra": 6.0}.get(str(settings.quality), 3.0)
    u = xx / max(1.0, float(width - 1)) + offset_x
    v = yy / max(1.0, float(height - 1)) + offset_y
    field = (
        0.55 * np.sin((u * scale + v * 0.7) * 2.0 * np.pi)
        + 0.30 * np.sin((u * 1.7 - v * scale) * 2.0 * np.pi + 0.6)
        + 0.15 * np.sin((u * 5.1 + v * 4.3) * 2.0 * np.pi + 1.7)
    )
    field = (field - field.min()) / max(float(field.max() - field.min()), 1.0e-6)
    coverage_cutoff = 1.0 - float(settings.coverage)
    cloud = np.clip((field - coverage_cutoff) / max(0.05, float(settings.density)), 0.0, 1.0)
    shadow = 1.0 - cloud * float(settings.shadow_strength)
    rgb = out[..., :3].astype(np.float32) * shadow[..., None]
    out[..., :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    return out, {
        "cloud_shadow_backend": "mapscene_numpy_cloud_shadow",
        "cloud_shadow_coverage": float(settings.coverage),
        "cloud_shadow_strength": float(settings.shadow_strength),
        "cloud_shadow_quality": str(settings.quality),
        "cloud_shadow_offset": [offset_x, offset_y],
    }


def _mapscene_screen_space_settings(recipe: "SceneRecipe") -> Any | None:
    from .terrain_params import ScreenSpaceSettings

    settings = _metadata_dict(recipe.lighting.settings)
    data = settings.get("screen_space") if isinstance(settings.get("screen_space"), Mapping) else None
    if data is None:
        data = settings.get("postfx") if isinstance(settings.get("postfx"), Mapping) else None
    if data is None:
        return None

    def child(name: str) -> Mapping[str, Any]:
        value = data.get(name)
        return value if isinstance(value, Mapping) else {}

    ssao = child("ssao")
    gtao = child("gtao")
    if gtao and (gtao.get("enabled", False) or not ssao.get("enabled", False)):
        ssao = gtao
    if child("gtao").get("enabled") and child("ssao").get("enabled"):
        for parameter in ("radius", "intensity"):
            left, right = child("gtao").get(parameter), child("ssao").get(parameter)
            if left is not None and right is not None and float(left) != float(right):
                raise ValueError(f"ssao and gtao name the same native AO pass; conflicting {parameter}")
    ssgi = child("ssgi")
    ssr = child("ssr")
    taa = child("taa")
    enabled = bool(data.get("enabled", False))
    ssao_enabled = bool(ssao.get("enabled", data.get("gtao_enabled", data.get("ssao_enabled", False))))
    ssgi_enabled = bool(ssgi.get("enabled", data.get("ssgi_enabled", False)))
    ssr_enabled = bool(ssr.get("enabled", data.get("ssr_enabled", False)))
    taa_enabled = bool(taa.get("enabled", data.get("taa_enabled", False)))
    return ScreenSpaceSettings(
        enabled=enabled or ssao_enabled or ssgi_enabled or ssr_enabled or taa_enabled,
        ssao_enabled=ssao_enabled,
        ssao_radius=float(ssao.get("radius", data.get("ssao_radius", 1.5))),
        ssao_intensity=float(ssao.get("intensity", data.get("ssao_intensity", 1.0))),
        ssgi_enabled=ssgi_enabled,
        ssgi_intensity=float(ssgi.get("intensity", data.get("ssgi_intensity", 1.0))),
        ssr_enabled=ssr_enabled,
        ssr_intensity=float(ssr.get("intensity", data.get("ssr_intensity", 1.0))),
        taa_enabled=taa_enabled,
        temporal_alpha=float(taa.get("temporal_alpha", data.get("temporal_alpha", 0.1))),
    )


def _apply_mapscene_screen_space(rgba: Any, recipe: "SceneRecipe", heightmap: Any) -> tuple[Any, dict[str, Any]]:
    """Legacy non-rendering reference utility; native frames must never call it."""
    settings = _mapscene_screen_space_settings(recipe)
    if settings is None or not bool(settings.enabled):
        return rgba, {}

    import numpy as np

    out = np.ascontiguousarray(np.asarray(rgba, dtype=np.uint8).copy())
    rgb = out[..., :3].astype(np.float32)
    height, width = out.shape[:2]
    metadata: dict[str, Any] = {"screen_space_backend": "mapscene_numpy_postfx"}
    enabled: list[str] = []

    dem = np.asarray(heightmap, dtype=np.float32)
    if dem.ndim == 2 and dem.size > 0:
        yy = np.linspace(0, dem.shape[0] - 1, height).astype(np.int32)
        xx = np.linspace(0, dem.shape[1] - 1, width).astype(np.int32)
        sampled = dem[np.ix_(yy, xx)].astype(np.float32)
        span = max(float(sampled.max() - sampled.min()), 1.0e-6)
        height_norm = (sampled - float(sampled.min())) / span
    else:
        height_norm = np.zeros((height, width), dtype=np.float32)

    gy, gx = np.gradient(height_norm)
    slope = np.clip(np.sqrt(gx * gx + gy * gy) * max(1.0, float(settings.ssao_radius)), 0.0, 1.0)

    if bool(settings.ssao_enabled):
        occlusion = np.clip((1.0 - height_norm) * 0.55 + slope * 0.45, 0.0, 1.0)
        ao = 1.0 - occlusion * min(0.55, 0.22 * float(settings.ssao_intensity))
        rgb *= ao[..., None]
        enabled.append("ssao")
        metadata["screen_space_ssao_intensity"] = float(settings.ssao_intensity)

    if bool(settings.ssgi_enabled):
        bounce = (1.0 - slope) * height_norm
        warm = np.asarray((1.035, 1.025, 0.985), dtype=np.float32)
        rgb = rgb * (1.0 + bounce[..., None] * min(0.18, 0.06 * float(settings.ssgi_intensity)) * warm)
        enabled.append("ssgi")
        metadata["screen_space_ssgi_intensity"] = float(settings.ssgi_intensity)

    if bool(settings.ssr_enabled):
        water_mask = _mapscene_water_mask(recipe, heightmap)
        if water_mask is not None:
            mask = np.asarray(water_mask, dtype=np.float32)
            if mask.ndim == 2 and mask.size > 0:
                yy = np.linspace(0, mask.shape[0] - 1, height).astype(np.int32)
                xx = np.linspace(0, mask.shape[1] - 1, width).astype(np.int32)
                screen_mask = np.clip(mask[np.ix_(yy, xx)], 0.0, 1.0)
            else:
                screen_mask = np.zeros((height, width), dtype=np.float32)
        else:
            screen_mask = np.clip(1.0 - height_norm * 8.0, 0.0, 1.0)
        reflected = np.flip(rgb, axis=0)
        fresnel = np.linspace(0.25, 0.95, height, dtype=np.float32)[:, None]
        mix = screen_mask * fresnel * min(0.60, 0.32 * float(settings.ssr_intensity))
        rgb = rgb * (1.0 - mix[..., None]) + reflected * mix[..., None]
        enabled.append("ssr")
        metadata["screen_space_ssr_intensity"] = float(settings.ssr_intensity)

    if bool(settings.taa_enabled):
        enabled.append("taa")
        metadata["screen_space_taa_temporal_alpha"] = float(settings.temporal_alpha)

    if not enabled:
        return rgba, {}
    out[..., :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    metadata["screen_space_effects"] = enabled
    return out, metadata


def _mapscene_vt_config(recipe: "SceneRecipe") -> Mapping[str, Any] | None:
    metadata = _metadata_dict(recipe.terrain.metadata)
    config = metadata.get("virtual_texture") or metadata.get("vt")
    return config if isinstance(config, Mapping) else None


def _mapscene_clipmap_config(recipe: "SceneRecipe") -> Mapping[str, Any] | None:
    metadata = _metadata_dict(recipe.terrain.metadata)
    config = metadata.get("terrain_geometry") or metadata.get("geometry") or metadata.get("clipmap")
    if not isinstance(config, Mapping):
        return None
    mode = str(config.get("mode", "clipmap")).lower()
    return config if mode == "clipmap" or bool(config.get("enabled", False)) else None


def _mapscene_clipmap_metadata(recipe: "SceneRecipe", heightmap: Any) -> dict[str, Any]:
    config = _mapscene_clipmap_config(recipe)
    if config is None:
        return {}
    try:
        import numpy as np
        import forge3d as f3d

        arr = np.asarray(heightmap)
        ring_count = int(config.get("levels", config.get("ring_count", 4)))
        ring_resolution = int(config.get("ring_resolution", 64))
        center_resolution = int(config.get("center_resolution", ring_resolution))
        terrain_extent_m = float(config.get("terrain_extent_m", config.get("extent_m", 100_000.0)))
        clip_config = f3d.ClipmapConfig(
            ring_count=ring_count,
            ring_resolution=ring_resolution,
            center_resolution=center_resolution,
            skirt_depth=float(config.get("skirt_depth", 10.0)),
            morph_range=float(config.get("morph_range", 0.3)),
        )
        target = recipe.camera.target or (0.0, 0.0, 0.0)
        center = (float(target[0]), float(target[2] if len(target) > 2 else 0.0))
        mesh = f3d.clipmap_generate_py(clip_config, center, terrain_extent_m)
        resident_height_bytes = ring_count * ring_resolution * ring_resolution * 4
        source_bytes = int(arr.size * arr.dtype.itemsize) if arr.size else 0
        max_resident_bytes = int(config.get("max_resident_height_bytes", resident_height_bytes))
        return {
            "terrain_geometry_backend": "clipmap_indexed_pbr",
            "terrain_geometry_mode": "clipmap",
            "clipmap_ring_count": int(mesh.rings_count),
            "clipmap_ring_resolution": ring_resolution,
            "clipmap_triangle_count": int(mesh.triangle_count),
            "clipmap_vertex_count": int(mesh.vertex_count),
            "clipmap_triangle_reduction_pct": float(mesh.triangle_reduction_percent),
            "clipmap_terrain_extent_m": terrain_extent_m,
            "clipmap_resident_height_bytes": min(resident_height_bytes, max_resident_bytes),
            "clipmap_source_height_bytes": source_bytes,
            "clipmap_bounded_memory": resident_height_bytes <= max_resident_bytes,
        }
    except Exception as exc:
        return {
            "terrain_geometry_backend": "clipmap_planner_unavailable",
            "clipmap_error": f"{type(exc).__name__}: {exc}",
        }


def _mapscene_clipmap_camera_mode(config: Mapping[str, Any] | None) -> str | None:
    if not config:
        return None
    ring_count = int(config.get("ring_count", 4))
    ring_resolution = int(config.get("ring_resolution", 64))
    center_resolution = int(config.get("center_resolution", ring_resolution))
    skirt_depth = float(config.get("skirt_depth", 10.0))
    morph_range = float(config.get("morph_range", 0.3))
    return f"clipmap:{ring_count}:{ring_resolution}:{center_resolution}:{skirt_depth:g}:{morph_range:g}"


def _mapscene_vt_settings(recipe: "SceneRecipe", *, categorical_shape=None) -> Any | None:
    config = _mapscene_vt_config(recipe)
    if config is None:
        return None

    from .terrain_params import TerrainVTSettings, VTLayerFamily

    families = config.get("families") or config.get("layers") or ("albedo",)
    default_virtual_size = config.get("virtual_size_px")
    if default_virtual_size is None:
        if categorical_shape is not None:
            default_virtual_size = (categorical_shape[1], categorical_shape[0])
        else:
            default_virtual_size = (
                config.get("source_size", 512)
                if bool(config.get("procedural_sources", False))
                else (4096, 4096)
            )
    layers = []
    for item in families:
        layer_data = item if isinstance(item, Mapping) else {"family": item}
        virtual_size = layer_data.get("virtual_size_px", default_virtual_size)
        if isinstance(virtual_size, Sequence) and not isinstance(virtual_size, (str, bytes)):
            size_pair = tuple(int(value) for value in list(virtual_size)[:2])
        else:
            size_pair = (int(virtual_size), int(virtual_size))
        family = str(layer_data.get("family", "albedo"))
        fallback = layer_data.get("fallback")
        layers.append(
            VTLayerFamily(
                family=family,
                virtual_size_px=size_pair,  # type: ignore[arg-type]
                tile_size=int(layer_data.get("tile_size", config.get("tile_size", 248))),
                tile_border=int(layer_data.get("tile_border", config.get("tile_border", 4))),
                fallback=(
                    tuple(float(value) for value in fallback)
                    if fallback is not None
                    else None
                ),
            )
        )
    if not layers:
        layers = [VTLayerFamily(family="albedo")]

    default_levels = 8 if categorical_shape is None else (max(categorical_shape) - 1).bit_length() + 1
    return TerrainVTSettings(
        enabled=bool(config.get("enabled", True)),
        layers=layers,
        atlas_size=int(config.get("atlas_size", 4096)),
        residency_budget_mb=float(config.get("residency_budget_mb", 256.0)),
        max_mip_levels=int(config.get("max_mip_levels", default_levels)),
        use_feedback=bool(config.get("use_feedback", True)),
    )


def _procedural_vt_source(
    size: int | tuple[int, int],
    material_index: int,
    family: str,
    pattern: str,
) -> Any:
    import numpy as np

    if isinstance(size, Sequence) and not isinstance(size, (str, bytes)):
        dimensions = list(size)[:2]
        if len(dimensions) != 2:
            raise ValueError("procedural VT size must contain width and height")
        width, height = (max(16, int(value)) for value in dimensions)
    else:
        width = height = max(16, int(size))
    if family == "normal":
        return np.ascontiguousarray(
            np.broadcast_to(
                np.array([128, 128, 255, 255], dtype=np.uint8),
                (height, width, 4),
            ).copy()
        )
    if family == "mask":
        return np.ascontiguousarray(
            np.full((height, width, 4), 255, dtype=np.uint8)
        )

    coords_x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    coords_y = np.linspace(0.0, 1.0, height, dtype=np.float32)
    xx, yy = np.meshgrid(coords_x, coords_y)
    pattern = str(pattern or "checker").lower()
    if pattern == "stripes":
        modulation = 0.45 + 0.55 * (0.5 + 0.5 * np.sin((xx * 18.0 + material_index) * np.pi))
    else:
        checker = ((np.floor(xx * 12.0) + np.floor(yy * 10.0) + material_index) % 2.0).astype(np.float32)
        wave = 0.5 + 0.5 * np.sin((xx * 9.0 + yy * 13.0 + material_index) * np.pi)
        modulation = 0.25 + 0.75 * (0.65 * checker + 0.35 * wave)
    palette = np.array(
        [
            [0.82, 0.22, 0.12],
            [0.18, 0.64, 0.24],
            [0.18, 0.34, 0.82],
            [0.86, 0.76, 0.20],
        ],
        dtype=np.float32,
    )
    base = palette[int(material_index) % len(palette)]
    rgb = np.clip(base * modulation[..., None] + 0.08 * (1.0 - modulation[..., None]), 0.0, 1.0)
    alpha = np.ones((height, width, 1), dtype=np.float32)
    return np.ascontiguousarray(np.round(np.concatenate([rgb, alpha], axis=-1) * 255.0).astype(np.uint8))


def _mapscene_register_vt_sources(renderer: Any, recipe: "SceneRecipe") -> None:
    # Clear unconditionally so a shared renderer cannot leak a previous
    # recipe's VT sources into this render.
    if hasattr(renderer, "clear_material_vt_sources"):
        renderer.clear_material_vt_sources()
    config = _mapscene_vt_config(recipe)
    if config is None or not bool(config.get("enabled", True)):
        return
    if not hasattr(renderer, "register_material_vt_source"):
        return

    import numpy as np

    sources = config.get("sources")
    if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)):
        if bool(config.get("procedural_sources", False)):
            settings = _mapscene_vt_settings(recipe)
            layers = () if settings is None else settings.layers
            configured_families = config.get("families") or config.get("layers") or ()
            explicit_fallbacks = {
                str(item.get("family", "albedo")): item["fallback"]
                for item in configured_families
                if isinstance(item, Mapping) and "fallback" in item
            }
            configured_source_size = config.get("source_size")
            if configured_source_size is not None:
                if isinstance(configured_source_size, Sequence) and not isinstance(
                    configured_source_size, (str, bytes)
                ):
                    source_dimensions = tuple(
                        int(value) for value in list(configured_source_size)[:2]
                    )
                else:
                    source_dimensions = (
                        int(configured_source_size),
                        int(configured_source_size),
                    )
                if len(source_dimensions) != 2 or any(
                    layer.virtual_size_px != source_dimensions for layer in layers
                ):
                    raise ValueError(
                        "procedural VT source_size must match every family's virtual_size_px"
                    )
            sources = [
                {
                    "material_index": int(material_index),
                    "family": layer.family,
                    "pattern": config.get("pattern", "checker"),
                    "size": layer.virtual_size_px,
                    "virtual_size_px": layer.virtual_size_px,
                    **(
                        {"fallback": explicit_fallbacks[layer.family]}
                        if layer.family in explicit_fallbacks
                        else {}
                    ),
                }
                for layer in layers
                for material_index in range(int(config.get("source_count", 4)))
            ]
        else:
            sources = ()

    for source in sources:
        if not isinstance(source, Mapping):
            continue
        material_index = int(source.get("material_index", 0))
        family = str(source.get("family", "albedo"))
        virtual_size = source.get("virtual_size_px", config.get("virtual_size_px", (512, 512)))
        if isinstance(virtual_size, Sequence) and not isinstance(virtual_size, (str, bytes)):
            size_pair = tuple(int(value) for value in list(virtual_size)[:2])
        else:
            size_pair = (int(virtual_size), int(virtual_size))
        if len(size_pair) != 2:
            size_pair = (int(size_pair[0]), int(size_pair[0]))

        path = source.get("path")
        if path is not None:
            path_obj = Path(str(path))
            if path_obj.suffix.lower() == ".npy":
                image = np.asarray(np.load(path_obj), dtype=np.uint8)
            else:
                from ._png import load_png_rgba

                image = np.asarray(load_png_rgba(path_obj), dtype=np.uint8)
        else:
            image = _procedural_vt_source(
                source.get("size", size_pair),
                material_index,
                family,
                str(source.get("pattern", "checker")),
            )

        fallback = source.get("fallback")
        if fallback is None:
            if family == "albedo":
                rgba = np.asarray(image, dtype=np.float32)
                if rgba.ndim == 3 and rgba.shape[-1] >= 3:
                    rgb = rgba[..., :3].mean(axis=(0, 1)) / 255.0
                    fallback = [float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0]
                else:
                    fallback = [0.5, 0.5, 0.5, 1.0]
            else:
                fallback = {
                    "normal": [0.5, 0.5, 1.0, 1.0],
                    "mask": [1.0, 1.0, 1.0, 1.0],
                }.get(family, [0.5, 0.5, 0.5, 1.0])
        renderer.register_material_vt_source(
            material_index,
            family,
            np.ascontiguousarray(image),
            size_pair,
            [float(value) for value in list(fallback)[:4]],
        )


def _mapscene_effective_camera_mode(recipe: "SceneRecipe") -> str:
    settings = _metadata_dict(recipe.lighting.settings)
    camera = settings.get("camera") if isinstance(settings.get("camera"), Mapping) else {}
    cli_params = settings.get("cli_params") if isinstance(settings.get("cli_params"), Mapping) else {}
    camera_mode = str(cli_params.get("camera_mode") or camera.get("camera_mode") or "screen")
    if camera_mode == "screen":
        camera_mode = _mapscene_clipmap_camera_mode(_mapscene_clipmap_config(recipe)) or camera_mode
    return _mapscene_north_up_camera_mode(camera_mode)


def _camera_mode_options(camera_mode: str) -> list[str]:
    return [part.strip().lower() for part in str(camera_mode).split(":")[1:]]


def _mapscene_north_up_camera_mode(camera_mode: str) -> str:
    """3D MapScene views are geographic: +X east, +Y north, +Z up.

    Mesh rows run south along +Y, so a bare ``zup`` camera renders the map
    mirrored north-south. MapScene always adds the native ``north`` option to
    Z-up modes; ``camera.target`` and the camera azimuth are read in that
    north-up frame.
    """
    options = _camera_mode_options(camera_mode)
    if "zup" in options and "north" not in options:
        return f"{camera_mode}:north"
    return camera_mode


def _build_mapscene_terrain_params(
    recipe: "SceneRecipe",
    heightmap: Any,
    render_size: tuple[int, int],
    *,
    emit_source_id: bool = False,
    nodata_height_below: float | None = None,
    chronos_frame_json: str | None = None,
    albedo_path: str | None = None,
    projection_only: bool = False,
    resident_raster: tuple[Any, dict[str, Any], str] | None = None,
    categorical_evidence: dict[str, Any] | None = None,
    categorical_history: _CategoricalRenderHistory | None = None,
) -> Any | None:
    try:
        import forge3d as f3d
        from .config import load_renderer_config
        from .terrain_params import make_terrain_params_config
    except Exception:
        return None

    if not hasattr(f3d, "TerrainRenderParams"):
        return None
    if not projection_only and not all(hasattr(f3d, name) for name in ("Colormap1D", "OverlayLayer")):
        return None

    if nodata_height_below is None:
        domain = _heightmap_domain(heightmap)
    else:
        # No-data fill sits below every valid height; keep it out of the
        # colour/material domain so the bands span only real terrain.
        import numpy as np

        values = np.asarray(heightmap, dtype=np.float32)
        domain = _heightmap_domain(values[values >= nodata_height_below])
    statistical_domain = _metadata_dict(recipe.terrain.metadata).get("statistical_height_domain")
    if statistical_domain is not None:
        if recipe.terrain.style is None:
            raise ValueError("A statistical height domain requires a raster height style")
        low, high = map(float, statistical_domain)
        if low != 0 or not math.isfinite(high) or high <= low:
            raise ValueError("Statistical height domain must start at zero and end at a finite positive height")
        domain = (low, high)
    output = recipe.output
    denoise_enabled = _mapscene_denoise_enabled(output)
    settings = _metadata_dict(recipe.lighting.settings)
    preset_name = settings.get("resolved_preset")
    has_thematic = False
    categorical = None
    categorical_stream_shape = None
    overlays = []
    if not projection_only:
        if preset_name:
            from .terrain_demo import _build_colormap

            colormap = _build_colormap(domain, colormap_name=str(settings.get("colormap", "terrain")), heightmap=heightmap)
        else:
            colormap = f3d.Colormap1D.from_stops(
                stops=[
                    (domain[0], "#243b2f"),
                    ((domain[0] + domain[1]) * 0.5, "#8b7d4d"),
                    (domain[1], "#f5f7fb"),
                ],
                domain=domain,
            )
        overlay = f3d.OverlayLayer.from_colormap1d(
            colormap,
            strength=1.0,
            offset=0.0,
            blend_mode="Alpha",
            domain=domain,
        )
        from ._map_scene_projection import material_style
        authored_style = material_style(recipe)
        if authored_style is not None:
            authored_style.validate_scene(recipe)
        from ._map_scene_rasters import area_majority_layer, categorical_overlay_indices, categorical_storage
        categorical = area_majority_layer(recipe)
        if categorical is not None:
            import numpy as np
            builder = getattr(f3d.OverlayLayer, "_from_categorical_ids", None)
            if not callable(builder):
                raise MapSceneNativeUnavailable(diagnostic_block(
                    layer=str(categorical.layer_id), reason="categorical ID sampling requires rebuilt native bindings",
                    required_native="OverlayLayer._from_categorical_ids"))
            if categorical_history is not None and not callable(
                getattr(getattr(f3d, "AovFrame", None), "_class_history_sha256", None)
            ):
                raise MapSceneNativeUnavailable(diagnostic_block(
                    layer=str(categorical.layer_id),
                    reason="categorical history requires rebuilt native bindings",
                    required_native="AovFrame._class_history_sha256",
                ))
            grid = _terrain_alignment_grid(recipe.terrain, fallback_shape=heightmap.shape)
            classes, mip_levels = categorical_overlay_indices(
                categorical, grid, grid["registration"] if grid else "area", evidence=categorical_evidence,
            )
            if classes.shape != heightmap.shape:
                raise ValueError("shape_mismatch: thematic raster must match the terrain grid; align sources before styling")
            palette = np.asarray([(0, 0, 0, 0), *categorical.style.palette.values()], dtype=np.uint8)
            if categorical_storage(categorical) == "streamed":
                vt = _mapscene_vt_config(recipe)
                if vt is None or not vt.get("enabled", True):
                    raise ValueError("streamed categorical storage requires enabled terrain virtual_texture settings")
                categorical_stream_shape = classes.shape
                overlay = builder(classes, palette, strength=categorical.opacity, mip_levels=mip_levels, streamed=True)
            else:
                history_inputs = ({"temporal": True, "previous": categorical_history.previous}
                                  if categorical_history is not None else {})
                overlay = builder(classes, palette, strength=categorical.opacity, mip_levels=mip_levels,
                                  **history_inputs)
            has_thematic = True
        elif resident_raster is not None:
            overlay = resident_raster[0]
            has_thematic = resident_raster[1] is not None
        else:
            thematic = _mapscene_thematic_surface(recipe, heightmap.shape)
            if thematic is not None:
                if not callable(getattr(f3d.OverlayLayer, "from_raster_rgba", None)):
                    raise MapSceneNativeUnavailable(diagnostic_block(layer="thematic", reason="native thematic terrain color source is unavailable; rebuild the bindings", required_native="OverlayLayer.from_raster_rgba"))
                styled_layers = [layer for layer in recipe.layers if isinstance(layer, RasterOverlay) and layer.style is not None]
                overlay = f3d.OverlayLayer.from_raster_rgba(thematic.rgba, strength=styled_layers[0].opacity if styled_layers else 1.0)
                has_thematic = True
        overlays.append(overlay)
    azimuth, elevation = _sun_angles_from_direction(recipe.lighting.sun_direction)
    # sun_direction carries a compass azimuth (0 = north, 90 = east). The
    # renderer reads a math angle from +X (east) toward +Y in the terrain
    # geometry frame, where +Y runs south (row 0 is north), so compass A maps
    # to A - 90 in every camera mode.
    azimuth = azimuth - 90.0
    renderer_config_data = settings.get("renderer_config") if isinstance(settings.get("renderer_config"), Mapping) else None
    renderer_config = load_renderer_config(renderer_config_data)
    ibl = settings.get("ibl") if isinstance(settings.get("ibl"), Mapping) else {}
    sun = settings.get("sun") if isinstance(settings.get("sun"), Mapping) else {}
    layout_bounds = _uses_layout_bounds(recipe)
    camera_mode = _mapscene_effective_camera_mode(recipe)
    screen_class_raster = (
        categorical is not None
        and camera_mode.split(":", 1)[0] == "screen"
        and _mapscene_unlit_albedo(recipe)
        and all(isinstance(layer, RasterOverlay) for layer in recipe.layers)
        and all(aov == "class_id" for aov in output.aovs)
        and statistical_domain is None
    )
    if screen_class_raster:
        # This unlit screen product addresses the class grid in pixel space.
        # The source affine and CRS already determine the area votes above.
        terrain_span = float(max(heightmap.shape))
        clip = (0.1, max(6000.0, terrain_span * 1.5))
    else:
        terrain_span, clip = _terrain_render_span_and_clip(recipe)
    if statistical_domain is not None:
        # Statistical publications gate the author's camera against this base
        # clip; widening it by camera distance would let a clipped view pass.
        clip = (recipe.camera.near if recipe.camera.near is not None else clip[0],
                recipe.camera.far if recipe.camera.far is not None else clip[1])
    else:
        # The far plane must clear the camera orbit and the *exaggerated*
        # clamp domain the native shader actually renders.
        low, high = map(float, domain)
        z_scale = float(settings.get("exaggeration") or 1.0)
        # Derive the far plane from the native camera's eye and the deepest
        # exaggerated terrain point, not from a scalar relief sum.
        polar = math.radians(90.0 - float(recipe.camera.elevation_deg))
        radius = float(recipe.camera.distance)
        target = _mapscene_camera_target(recipe)
        # Worst case over all azimuths: a camera turn must not change the clip
        # planes, or it resets the temporal history of the shared renderer.
        # Native mesh geometry is centred on the height-range midpoint.
        height_center = (low + high) * 0.5
        deepest_centered = (low - height_center) * z_scale
        vertical_offset = target[2] + radius * math.sin(polar) - deepest_centered
        reach = math.hypot(radius * math.cos(polar), vertical_offset) + 0.5 * terrain_span
        if _mapscene_effective_camera_mode(recipe).split(":", 1)[0] == "screen":
            # Mirror interactive::camera_matrices: screen mode is orthographic
            # with its eye at radius + height_range * z_scale. Measure the
            # deepest sample in the same midpoint-centred coordinates.
            screen_eye_z = radius + abs(high - low) * abs(z_scale)
            reach = max(reach, screen_eye_z - deepest_centered + 1.0)
        # Keep the previous relief-based floor: the eye-to-deepest distance
        # alone can shrink the far plane for positive-only DEMs and change
        # shadow/lighting behaviour that already passed.
        legacy_floor = max(clip[1], radius * 1.2) + (
            max(high, 0.0) - min(low, 0.0)
        ) * z_scale + 0.5 * terrain_span
        if not layout_bounds or reach + 1.0 > clip[1]:
            clip = (clip[0], max(legacy_floor, reach + 1.0, radius * 1.2))
    preset_albedo = "mix" if preset_name else "colormap"
    preset_colormap_strength = 0.5 if preset_name else 1.0
    configured_colormap_strength = settings.get("colormap_strength")
    configured_hue_variation_strength = settings.get("hue_variation_strength")
    configured_material_slope_bias = settings.get("material_slope_bias")
    configured_material_layer_centers = settings.get("material_layer_centers")
    grid = _terrain_alignment_grid(recipe.terrain, fallback_shape=heightmap.shape)
    if grid is not None and grid["registered_raster"]:
        camera_mode += ":registered-raster"
    cli_params = settings.get("cli_params") if isinstance(settings.get("cli_params"), Mapping) else {}
    ignored_sampling = [name for name in ("msaa_samples", "render_scale") if name in cli_params]
    if ignored_sampling:
        # Rendering and projection can reach this helper through different
        # internal stacks. Attribute the warning to the external caller.
        stacklevel = 2
        caller = sys._getframe(1)
        while caller is not None and (
            caller.f_globals.get("__name__") == "forge3d"
            or caller.f_globals.get("__name__", "").startswith("forge3d.")
        ):
            stacklevel += 1
            caller = caller.f_back
        del caller
        warnings.warn(
            "MapScene ignores recipe cli_params " + ", ".join(ignored_sampling)
            + "; rendering uses msaa_samples=1 and render_scale=1.0. "
            "Use TerrainRenderParams directly for sampling controls.",
            UserWarning,
            stacklevel=stacklevel,
        )
    config = make_terrain_params_config(
        size_px=render_size,
        render_scale=1.0,
        terrain_span=terrain_span,
        msaa_samples=1,
        z_scale=float(settings.get("exaggeration") or 1.0),
        exposure=float(renderer_config.lighting.exposure),
        domain=domain,
        albedo_mode=str(settings.get("albedo_mode") or ("mix" if has_thematic else preset_albedo)),
        colormap_strength=float(
            (1.0 if has_thematic else preset_colormap_strength)
            if configured_colormap_strength is None
            else configured_colormap_strength
        ),
        hue_variation_strength=float(
            (0.0 if has_thematic else 0.08)
            if configured_hue_variation_strength is None
            else configured_hue_variation_strength
        ),
        material_slope_bias=float(
            1.0 if configured_material_slope_bias is None else configured_material_slope_bias
        ),
        material_layer_centers=configured_material_layer_centers,
        nodata_height_below=nodata_height_below,
        ibl_enabled="ibl" in renderer_config.gi.modes,
        light_azimuth_deg=azimuth,
        light_elevation_deg=elevation,
        sun_intensity=float(recipe.lighting.intensity),
        sun_color=sun.get("color"),
        ibl_intensity=_mapscene_ibl_intensity(ibl, renderer_config.gi.modes),
        cam_target=_mapscene_camera_target(recipe),
        cam_radius=float(recipe.camera.distance),
        cam_phi_deg=float(recipe.camera.azimuth_deg),
        cam_theta_deg=float(recipe.camera.elevation_deg),
        fov_y_deg=float(recipe.camera.fov_deg),
        camera_mode=camera_mode,
        **_mapscene_lighting_extras(settings),
        clip=clip,
        shadows=_mapscene_shadow_settings(renderer_config.shadows),
        overlays=overlays,
        aa_samples=max(1, int(output.samples if output is not None else 1)),
        aa_seed=_mapscene_aa_seed(recipe),
        aov=_mapscene_aov_settings(
            output,
            force_guidance=denoise_enabled,
        ),
        denoise=_mapscene_denoise_settings(output),
        screen_space=_mapscene_screen_space_settings(recipe),
        water=_mapscene_water_settings(recipe),
        clouds=_mapscene_cloud_settings(recipe),
        materials=_mapscene_material_settings(recipe),
        pom=_mapscene_pom_settings(settings),
        vt=_mapscene_vt_settings(recipe, categorical_shape=categorical_stream_shape),
    )
    from ._map_scene_projection import needs_frame_visibility
    if needs_frame_visibility(recipe):
        config.aov.enabled = True
        config.debug_mode = 0
    from ._map_scene_projection import needs_building_identity
    if needs_building_identity(recipe):
        config.aov.building_id = True
    if albedo_path is not None:
        config.materials.albedo_path = albedo_path
        config.materials.albedo_linear_light = _uses_linear_compositing(recipe)
    if emit_source_id:
        # VERITAS: capture the per-pixel VT source-id map alongside the
        # beauty pass (requires the msaa_samples=1 path used above).
        config.aov.enabled = True
        config.aov.source_id = True
    if _mapscene_unlit_albedo(recipe):
        config.aov.enabled = True
        config.aov.albedo = True
    if chronos_frame_json is not None:
        config.chronos_frame_json = chronos_frame_json
    native_params = f3d.TerrainRenderParams(config)
    if albedo_path is not None and native_params.material_map_paths.get("albedo") != albedo_path:
        raise MapSceneNativeUnavailable([diagnostic_block(
            layer=_layer_id(layer, "layer"), reason="native bindings do not support the terrain-UV albedo input; rebuild bindings",
            required_native="TerrainRenderParams.material_map_paths[albedo]",
        ) for layer in recipe.layers if isinstance(layer, RasterOverlay)])
    if albedo_path is not None and config.materials.albedo_linear_light and not getattr(
        native_params, "_albedo_linear_light", False,
    ):
        raise MapSceneNativeUnavailable([diagnostic_block(
            layer=_layer_id(layer, "layer"), reason="native bindings do not support linear-light terrain drapes; rebuild bindings",
            required_native="TerrainRenderParams._albedo_linear_light",
        ) for layer in recipe.layers if isinstance(layer, RasterOverlay)])
    return native_params


def _mapscene_camera_target(recipe: "SceneRecipe") -> tuple[float, float, float]:
    """``camera.target`` for the renderer (north-up scene metres in 3D modes)."""
    target = recipe.camera.target or (0.0, 0.0, 0.0)
    values = [float(target[i]) if i < len(target) else 0.0 for i in range(3)]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"camera.target must be finite, got {tuple(target)!r}")
    return (values[0], values[1], values[2])


# Public ``LightingPreset.settings`` keys forwarded to native terrain settings.
_MAPSCENE_LIGHTING_EXTRAS = {
    "sky": "SkySettings",
    "sun_visibility": "SunVisibilitySettings",
    "height_ao": "HeightAoSettings",
    "fog": "FogSettings",
    "volumetrics": "VolumetricsSettings",
    "tonemap": "TonemapSettings",
    "bloom": "BloomSettings",
    "triplanar": "TriplanarSettings",
}


def _mapscene_lighting_extras(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Build native sky/haze/shadow/AO/fog/tonemap/bloom settings.

    Each key is either absent (renderer default) or a mapping of that native
    settings class's fields; anything else raises so a misspelled or malformed
    setting can never be silently dropped.
    """
    from . import terrain_params

    extras: dict[str, Any] = {}
    for key, class_name in _MAPSCENE_LIGHTING_EXTRAS.items():
        value = settings.get(key)
        if value is None:
            continue
        if not isinstance(value, Mapping):
            raise TypeError(f"LightingPreset.settings[{key!r}] must be a mapping, got {type(value).__name__}")
        try:
            extras[key] = getattr(terrain_params, class_name)(**dict(value))
        except TypeError as exc:
            raise ValueError(f"LightingPreset.settings[{key!r}] is not a valid {class_name}: {exc}") from exc
    return extras


def _normalized_ibl_intensity(value: Any) -> float:
    """``LightingPreset.settings['ibl']['intensity']`` as the renderer uses it.

    ``None`` (or an absent key) is the default ``1.0``; an explicit ``0`` is
    kept (and ``-0.0`` folds to ``0.0``). Booleans, non-numbers, negative and
    non-finite values raise ``ValueError`` wherever the intensity is read.
    """
    if value is None:
        return 1.0
    if isinstance(value, bool):
        raise ValueError("LightingPreset.settings['ibl']['intensity'] must be a number, not a boolean")
    try:
        intensity = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"LightingPreset.settings['ibl']['intensity'] must be a number, got {value!r}"
        ) from error
    if not math.isfinite(intensity) or intensity < 0.0:
        raise ValueError(
            f"LightingPreset.settings['ibl']['intensity'] must be finite and >= 0, got {value!r}"
        )
    return intensity + 0.0


def _recipe_ibl_intensity(recipe: "SceneRecipe") -> float:
    ibl = _metadata_dict(recipe.lighting.settings).get("ibl")
    return _normalized_ibl_intensity(ibl.get("intensity") if isinstance(ibl, Mapping) else None)


def _mapscene_ibl_intensity(ibl: Mapping[str, Any], gi_modes: Sequence[str]) -> float:
    """IBL intensity only reaches the image when ``gi.modes`` includes ``ibl``."""
    if "intensity" in ibl and "ibl" not in gi_modes:
        raise ValueError(
            "LightingPreset.settings['ibl']['intensity'] has no effect unless "
            "renderer_config.gi.modes includes 'ibl'"
        )
    return _normalized_ibl_intensity(ibl.get("intensity"))


def _frame_to_rgba(frame: Any, output: "OutputSpec", *, pixel_centres: bool = False) -> Any:
    import numpy as np

    rgba = np.asarray(frame.to_numpy())
    if rgba.shape[:2] != (int(output.height), int(output.width)):
        rgba = _resize_nearest_array(rgba, (output.height, output.width), pixel_centres=pixel_centres)
    if rgba.dtype != np.uint8:
        rgba = rgba.astype(np.uint8)
    return np.ascontiguousarray(rgba)


_TERRAIN_PROBE_SUCCEEDED = threading.Event()


def _terrain_renderer_runtime_available() -> bool:
    if (
        os.environ.get("GITHUB_ACTIONS") == "true"
        and platform.system() == "Windows"
        and os.environ.get("FORGE3D_ALLOW_HOSTED_WINDOWS_TERRAIN") != "1"
    ):
        return False

    if _TERRAIN_PROBE_SUCCEEDED.is_set():
        return True

    try:
        import forge3d as f3d
    except Exception:
        return False

    required = ("Session", "TerrainRenderer", "MaterialSet", "IBL", "TerrainRenderParams")
    if not all(hasattr(f3d, name) for name in required):
        return False
    try:
        if hasattr(f3d, "has_gpu") and not f3d.has_gpu():
            return False
    except Exception:
        return False

    env = os.environ.copy()
    package_parent = Path(__file__).resolve().parents[1]
    repo_root = package_parent.parent
    path_entries = [str(package_parent)]
    if env.get("PYTHONPATH"):
        path_entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(path_entries)
    code = (
        "import forge3d as f3d\n"
        "required=('Session','TerrainRenderer','MaterialSet','IBL','TerrainRenderParams')\n"
        "if not all(hasattr(f3d, n) for n in required): raise SystemExit(1)\n"
    )
    code += "s=f3d.Session(window=False); r=f3d.TerrainRenderer(s)\n"
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(repo_root if (repo_root / "pyproject.toml").exists() else package_parent),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if result.returncode != 0:
        return False
    # A lost device or timed-out probe can recover on the next request.
    _TERRAIN_PROBE_SUCCEEDED.set()
    return True


class _TerrainRenderResources:
    """Native terrain render resources shared across a batch of renders.

    ``Session``/``TerrainRenderer``/``MaterialSet`` construction compiles the
    full pipeline set, and ``IBL.from_hdr`` uploads and prefilters the
    environment map; together they dominate per-frame cost in flythrough
    renders. The renderer's draw calls are pure functions of their
    params/heightmap inputs (per-frame seeds travel inside
    ``TerrainRenderParams``), so sharing one renderer preserves CHRONOS
    determinism. Mutable per-render state (scatter batches, VT sources) is
    reset by ``_render_terrain_renderer_result`` before every render.
    """

    def __init__(self, f3d: Any) -> None:
        from ._anamnesis_scene import _gpu_error_epoch

        self._f3d = f3d
        self._gpu_epoch = _gpu_error_epoch()
        self._session = None
        self._renderer = None
        self.material_set = f3d.MaterialSet.terrain_default()
        # (content digest, intensity) -> IBL, least recently used first.
        self._ibl_cache: "collections.OrderedDict[tuple[bytes, float], Any]" = collections.OrderedDict()

    def _discard_invalid_gpu_resources(self) -> None:
        from ._anamnesis_scene import _gpu_error_epoch

        epoch = _gpu_error_epoch()
        if epoch != self._gpu_epoch:
            self._renderer = None
            self._session = None
            self._gpu_epoch = epoch

    @property
    def session(self) -> Any:
        self._discard_invalid_gpu_resources()
        if self._session is None:
            self._session = self._f3d.Session(window=False)
        return self._session

    @property
    def renderer(self) -> Any:
        self._discard_invalid_gpu_resources()
        if self._renderer is None:
            self._renderer = self._f3d.TerrainRenderer(self.session)
        return self._renderer

    def anamnesis_resource_fingerprint(self, environment: Any, *, context_ready: Any = None) -> bytes | None:
        self._discard_invalid_gpu_resources()
        if self._renderer is None:
            return self._f3d.TerrainRenderer._anamnesis_default_resource_fingerprint(
                self.material_set, environment, context_ready,
            )
        if context_ready is not None:
            context_ready.result()
        return self._renderer._anamnesis_resource_fingerprint(self.material_set, environment)

    #: Environments retained per shared renderer. Each entry holds prefiltered
    #: GPU maps, so a long session that sweeps intensities stays bounded.
    IBL_CACHE_CAPACITY = 4

    def env_maps(self, hdr_path: str, intensity: float = 1.0) -> Any:
        """The IBL for this HDR file at this intensity, reused when identical.

        Same-path edits can preserve both size and mtime, so the key is the
        decoded source's content digest. The intensity is part of the IBL the
        renderer shades with, so it is part of the key too: equal bytes and
        intensity reuse one IBL, anything else builds a new one.
        """
        intensity = _normalized_ibl_intensity(intensity)
        digest = hashlib.sha256(Path(hdr_path).read_bytes()).digest()
        cache_key = (digest, intensity)
        env_maps = self._ibl_cache.get(cache_key)
        if env_maps is not None:
            self._ibl_cache.move_to_end(cache_key)
            _MAPSCENE_LOG.debug(
                "ibl reuse path=%s sha256=%s intensity=%r", hdr_path, digest.hex(), intensity,
            )
            return env_maps
        env_maps = self._f3d.IBL.from_hdr(hdr_path, intensity=intensity)
        # The native IBL stores the intensity as float32.
        constructed = float(getattr(env_maps, "intensity", intensity))
        import numpy as np

        if np.float32(constructed) != np.float32(intensity):
            raise RuntimeError(
                f"IBL.from_hdr built intensity {constructed!r}, requested {intensity!r}"
            )
        self._ibl_cache[cache_key] = env_maps
        while len(self._ibl_cache) > self.IBL_CACHE_CAPACITY:
            evicted, _ = self._ibl_cache.popitem(last=False)
            _MAPSCENE_LOG.debug(
                "ibl evict sha256=%s intensity=%r", evicted[0].hex(), evicted[1],
            )
        _MAPSCENE_LOG.debug(
            "ibl build path=%s sha256=%s intensity=%r cached=%d",
            hdr_path, digest.hex(), intensity, len(self._ibl_cache),
        )
        return env_maps


_ACTIVE_TERRAIN_RESOURCES = threading.local()
_MAPSCENE_LOG = logging.getLogger("forge3d.map_scene")


def _terrain_resources_for_recipe(recipe: "SceneRecipe") -> tuple[Any, Any]:
    import forge3d as f3d

    holder = getattr(_ACTIVE_TERRAIN_RESOURCES, "holder", None)
    intensity = _recipe_ibl_intensity(recipe)
    hdr_path, delete_hdr = _native_ibl_path(recipe)
    try:
        if delete_hdr and _recipe_sky_model(recipe) == "hdri":
            raise ValueError(
                "sky model 'hdri' draws the scene's environment map, but no readable HDR was "
                "found: set LightingPreset.settings['ibl']['path'] (or 'builtin') to an existing "
                f".hdr/.exr file; requested {_requested_ibl_source(recipe)!r}"
            )
        if holder:
            resources = holder[0]
        else:
            resources = _TerrainRenderResources(f3d)
            if holder is not None:
                holder.append(resources)
        return resources, resources.env_maps(hdr_path, intensity=intensity)
    except BaseException:
        if holder is not None:
            holder.clear()
        raise
    finally:
        if delete_hdr:
            try:
                Path(hdr_path).unlink(missing_ok=True)
            except OSError:
                pass


@contextlib.contextmanager
def _shared_terrain_render_context() -> Any:
    """Share one native terrain renderer across renders inside this block.

    ``chronos.render_flythrough`` enters this so a multi-frame run pays the
    Session/pipeline/IBL setup cost once instead of per frame. Single renders
    outside the context keep the historical fresh-renderer behavior. If a
    render raises, the shared resources are dropped so the next render
    rebuilds a clean renderer rather than inheriting partially mutated GPU
    state.
    """
    holder: list[_TerrainRenderResources] = []
    previous = getattr(_ACTIVE_TERRAIN_RESOURCES, "holder", None)
    _ACTIVE_TERRAIN_RESOURCES.holder = holder
    try:
        with material_preparation_context():
            yield
    finally:
        _ACTIVE_TERRAIN_RESOURCES.holder = previous


def _mapscene_native_effects(recipe: "SceneRecipe") -> tuple[str, ...]:
    """Return requested GPU work; this is a request, never a support claim."""
    screen = _mapscene_screen_space_settings(recipe)
    effects: list[str] = []
    if screen is not None:
        for name in ("ssao", "ssgi", "ssr", "taa"):
            if bool(getattr(screen, f"{name}_enabled")):
                effects.append(name)
    clouds = _mapscene_cloud_settings(recipe)
    if clouds is not None and clouds.enabled and clouds.shadows_enabled:
        effects.append("cloud_shadows")
    extras = _mapscene_lighting_extras(_metadata_dict(recipe.lighting.settings))
    if extras.get("volumetrics") is not None and extras["volumetrics"].enabled:
        effects.append("volumetrics")
    if effects:
        if extras.get("height_ao") is not None and extras["height_ao"].enabled:
            effects.append("height_ao")
        sky, fog = extras.get("sky"), extras.get("fog")
        if (fog is not None and fog.density > 0.0) or (sky is not None and sky.enabled and sky.aerial_perspective):
            effects.append("atmosphere")
    return tuple(effects)


def _mapscene_pipeline_block(effects: tuple[str, ...], reason: str) -> None:
    from ._map_scene_validation import diagnostic_block

    raise MapSceneNativeUnavailable([
        diagnostic_block(
            layer="lighting",
            reason=reason,
            required_native=f"TerrainRenderer.render_interactive ({', '.join(effects)})",
        )
    ])


def _render_terrain_renderer_result(
    recipe: "SceneRecipe", heightmap: Any, *, emit_provenance: bool = False,
    nodata_height_below: float | None = None, chronos_frame_json: str | None = None,
    native_label_batches: Sequence[Mapping[str, Any]] | None = None,
    native_vector_batches: Sequence[Mapping[str, Any]] | None = None,
    native_furniture_batches: Sequence[Mapping[str, Any]] | None = None,
    native_point_batches: Sequence[Mapping[str, Any]] | None = None,
    resident_raster: tuple[Any, dict[str, Any], str] | None = None,
    categorical_history: _CategoricalRenderHistory | None = None,
) -> _MapSceneNativeRenderResult | None:
    from ._map_scene_rasters import terrain_raster_drape, material_surface_maps

    with material_surface_maps(recipe) as surface_recipe, terrain_raster_drape(recipe, heightmap) as (albedo_path, layer_count):
        result = _render_terrain_renderer_result_impl(
            surface_recipe, heightmap, emit_provenance=emit_provenance,
            nodata_height_below=nodata_height_below,
            chronos_frame_json=chronos_frame_json, albedo_path=albedo_path,
            native_label_batches=native_label_batches,
            native_vector_batches=native_vector_batches, native_furniture_batches=native_furniture_batches,
            native_point_batches=native_point_batches,
            **({"resident_raster": resident_raster} if resident_raster is not None else {}),
            **({"categorical_history": categorical_history} if categorical_history is not None else {}),
        )
        if result is not None:
            from ._map_scene_materials import physical_vector
            if any(isinstance(layer, VectorOverlay) and physical_vector(layer) for layer in recipe.layers):
                result.metadata["physical_vector_backend"] = "native_terrain_uv_albedo"
            if resident_raster is not None:
                result.metadata["raster_overlay_backend"] = "native_terrain_rgba_cells"
                result.metadata["raster_overlay_layer_count"] = 1
            elif layer_count:
                result.metadata["raster_overlay_backend"] = "native_terrain_uv"
                result.metadata["raster_overlay_layer_count"] = layer_count
            elif any(isinstance(layer, RasterOverlay) and layer.style is not None for layer in recipe.layers):
                result.metadata["raster_overlay_backend"] = "native_terrain_rgba_cells"
                result.metadata["raster_overlay_layer_count"] = 1
            if _is_3d_camera_mode(_mapscene_effective_camera_mode(recipe)):
                result.metadata["terrain_camera_projection"] = "native_terrain_camera"
        return result


def _render_terrain_renderer_result_impl(
    recipe: "SceneRecipe",
    heightmap: Any,
    *,
    emit_provenance: bool = False,
    nodata_height_below: float | None = None,
    chronos_frame_json: str | None = None,
    albedo_path: str | None = None,
    native_label_batches: Sequence[Mapping[str, Any]] | None = None,
    native_vector_batches: Sequence[Mapping[str, Any]] | None = None,
    native_furniture_batches: Sequence[Mapping[str, Any]] | None = None,
    native_point_batches: Sequence[Mapping[str, Any]] | None = None,
    resident_raster: tuple[Any, dict[str, Any], str] | None = None,
    categorical_history: _CategoricalRenderHistory | None = None,
) -> _MapSceneNativeRenderResult | None:
    try:
        import forge3d as f3d
    except Exception:
        return None

    heightmap, detected_nodata = _mapscene_nodata_heightmap(heightmap)
    if detected_nodata is not None:
        nodata_height_below = detected_nodata

    required = ("Session", "TerrainRenderer", "MaterialSet", "IBL", "TerrainRenderParams")
    if not all(hasattr(f3d, name) for name in required):
        return None
    if not _terrain_renderer_runtime_available():
        return None

    import numpy as np

    output = recipe.output
    assert output is not None
    requested_effects = _mapscene_native_effects(recipe)
    from ._map_scene_rasters import area_majority_layer, categorical_sampling_evidence, categorical_storage
    categorical = area_majority_layer(recipe)
    if categorical_history is not None and (categorical is None or categorical_storage(categorical) != "resident"):
        raise ValueError("categorical_history requires a resident area-majority raster")
    if "class_id" in output.aovs and categorical is None:
        raise ValueError("class_id requires CategoricalRasterStyle(display_sampling='area_majority')")
    if categorical is not None and (
        requested_effects or output.samples > 1 or _mapscene_denoise_enabled(output)
        or output.hdr or output.format.lower() == "exr" or emit_provenance or resident_raster is not None
    ):
        raise MapSceneNativeUnavailable(diagnostic_block(
            layer=str(categorical.layer_id),
            reason="area-majority display sampling is available for one-shot terrain rendering",
            required_native="one-shot terrain categorical raster",
        ))
    if requested_effects and (int(output.width) < 64 or int(output.height) < 64):
        _mapscene_pipeline_block(
            requested_effects,
            "shared interactive effects require an output viewport of at least "
            f"64x64 pixels; requested {output.width}x{output.height}",
        )
    render_size = ((int(output.width), int(output.height)) if requested_effects or categorical is not None
                   else (max(64, int(output.width)), max(64, int(output.height))))
    categorical_evidence = categorical_sampling_evidence(categorical) if categorical is not None else None
    if categorical_history is not None:
        categorical_evidence["temporal_history"] = {
            "rule": "retain the previous screen-pixel class if its source cell was valid and it still "
                    "wins at a minifying level no coarser than the footprint level",
            "fallback": "finest covered minifying level over valid source cells, footprint level elsewhere",
            "coverage": "footprint level",
            "reset": "first frame, changed aligned pyramid or palette, changed viewport or device",
            "supplied_history_sha256": categorical_history.previous_sha256,
        }
    params = _build_mapscene_terrain_params(
        recipe,
        heightmap,
        render_size,
        emit_source_id=emit_provenance,
        nodata_height_below=nodata_height_below,
        chronos_frame_json=chronos_frame_json,
        albedo_path=albedo_path,
        **({"categorical_evidence": categorical_evidence} if categorical_evidence is not None else {}),
        **({"categorical_history": categorical_history} if categorical_history is not None else {}),
        **({"resident_raster": resident_raster} if resident_raster is not None else {}),
    )
    if params is None:
        return None

    resources, env_maps = _terrain_resources_for_recipe(recipe)
    holder = getattr(_ACTIVE_TERRAIN_RESOURCES, "holder", None)
    try:
        renderer = resources.renderer
        if requested_effects and not callable(getattr(renderer, "render_interactive", None)):
            _mapscene_pipeline_block(
                requested_effects,
                "requested effects require the shared native depth/HDR pipeline",
            )
        if native_point_batches and not json.loads(renderer.interactive_pipeline_info()).get("compiled_features",{}).get("weighted_oit"):
            _mapscene_pipeline_block(requested_effects,"transparent point commands require the compiled weighted-oit feature")
        material_set = resources.material_set
        _mapscene_register_vt_sources(renderer, recipe)
        sample_count = max(1, int(output.samples))
        output_format = str(output.format).lower()
        needs_hdr = output_format == "exr" or bool(output.hdr)
        needs_offline = sample_count > 1 or _mapscene_denoise_enabled(output) or needs_hdr
        water_mask = _mapscene_water_mask(recipe, heightmap)
        building_scatter = (
            _terrain_scatter_building_batches_for_recipe(recipe, heightmap, shared_frame=bool(requested_effects))
            if hasattr(renderer, "set_scatter_batches")
            else None
        )
        # Label occlusion is already frozen by compile_plan()'s serialized
        # camera/terrain sampler. Never retain a live GPU depth AOV merely
        # because labels request terrain occlusion; render must be a pure
        # consumer of that compiled plan.
        from ._map_scene_projection import needs_building_identity, needs_frame_visibility
        from .offline import _visibility_reference_params
        visibility_required = needs_frame_visibility(recipe)
        unlit_albedo = _mapscene_unlit_albedo(recipe)
        if unlit_albedo:
            mode = _mapscene_effective_camera_mode(recipe)
            if needs_offline or requested_effects or mode not in {"screen", "mesh:zup:north"}:
                raise ValueError("unlit_albedo supports only one-shot screen or mesh:zup:north views without effects")
            if mode == "mesh:zup:north" and recipe.terrain.style is None:
                from ._map_scene_projection import flat_ground_footprint_uv
                flat_ground_footprint_uv(recipe, heightmap, params)
        needs_aov = (bool(output.aovs) or emit_provenance or unlit_albedo or visibility_required
                     or categorical_history is not None)
        if requested_effects and int(output.bit_depth)!=8:
            _mapscene_pipeline_block(requested_effects,"interactive output uses RGBA8; the requested bit depth has no matching GPU output transform")
        if requested_effects:
            if sample_count > 1 or _mapscene_denoise_enabled(output) or output.aovs or emit_provenance:
                _mapscene_pipeline_block(requested_effects,
                    "shared interactive effects support one-shot beauty, scene-linear HDR and terrain visibility; accumulation, denoise, public AOVs and provenance are unavailable")
            if visibility_required and (needs_building_identity(recipe) or native_label_batches or
                    native_vector_batches or native_point_batches or any(
                        isinstance(layer, VectorOverlay) and (layer.metadata or {}).get("material_presentation") == "protected feature paint"
                        for layer in recipe.layers)):
                _mapscene_pipeline_block(requested_effects,
                    "protected paint with shared effects requires terrain/raster ownership without protected buildings or native labels, vectors or point overlays")
            if needs_hdr or visibility_required:
                if "taa" in requested_effects:
                    _mapscene_pipeline_block(requested_effects, "HDR and protected paint require an unjittered one-shot frame; disable TAA")
                if not callable(getattr(getattr(f3d, "Frame", None), "_take_interactive_exports", None)):
                    _mapscene_pipeline_block(requested_effects, "native post-effect HDR and visibility outputs are unavailable; rebuild the bindings")
                if visibility_required and not callable(getattr(getattr(f3d, "AovFrame", None), "_interactive_surface_kind", None)):
                    _mapscene_pipeline_block(requested_effects, "native surface ownership output is unavailable; rebuild the bindings")
        if emit_provenance and needs_offline:
            raise RuntimeError(
                "MapScene provenance emission requires the one-shot render path: "
                "set output.samples=1 and disable denoise/HDR output"
            )
        aov_frame = None
        hdr_frame = None
        metadata: dict[str, Any] = {
            "samples_used": 1,
            "target_samples": sample_count,
            "denoiser_used": "none",
            "adaptive": False,
        }
        thematic = _mapscene_thematic_surface(recipe, heightmap.shape) if categorical is None else None
        if categorical is not None:
            metadata["thematic_backend"] = "native_terrain_categorical_ids"
            metadata["thematic_legend"] = categorical.style.legend()
            metadata["categorical_sampling"] = categorical_evidence
        elif resident_raster is not None:
            metadata["thematic_backend"] = "native_terrain_rgba_cells"
            metadata["thematic_legend"] = resident_raster[1]
            metadata["raster_recipe_identity"] = resident_raster[2]
        elif thematic is not None:
            metadata["thematic_backend"] = "native_terrain_rgba_cells"
            metadata["thematic_legend"] = thematic.legend
        metadata.update(_mapscene_clipmap_metadata(recipe, heightmap))
        if building_scatter is not None:
            scatter_batches, scatter_metadata = building_scatter
            renderer.set_scatter_batches(scatter_batches)
            metadata.update(scatter_metadata)
        elif holder is not None and hasattr(renderer, "set_scatter_batches"):
            # Shared renderer: drop batches left over from a previous render's
            # recipe so they cannot leak into this frame.
            renderer.set_scatter_batches([])
        if needs_offline and not requested_effects:
            from .offline import render_offline, _scatter_terrain_reference

            reference_aov = None
            denoise_terrain_mask = None
            if building_scatter is not None and scatter_batches and (
                _mapscene_denoise_enabled(output) or visibility_required
            ):
                # Accumulation's guides describe terrain only. Native scene
                # depth identifies where those guides belong to the visible
                # surface; preserve accumulated scatter instead of filtering
                # it using the albedo/normal of the ground underneath.
                # Exact paint uses this same unjittered output-centre reference
                # with denoising both on and off at fixed MapScene sampling.
                denoise_terrain_mask, reference_aov = _scatter_terrain_reference(
                    renderer, material_set, env_maps, params, heightmap, water_mask,
                )
            t0 = time.perf_counter()
            offline_result = render_offline(
                renderer,
                material_set,
                env_maps,
                params,
                heightmap,
                settings=_mapscene_offline_settings(output),
                progress_callback=None,
                water_mask=water_mask,
                # Every native building batch needs terrain-only guide coverage,
                # including the legacy palette and protected presentation.
                **({"_denoise_terrain_mask": denoise_terrain_mask}
                   if denoise_terrain_mask is not None else {}),
            )
            metadata["offline_accumulation_ms"] = (time.perf_counter() - t0) * 1000.0
            metadata["timing_source"] = "python_perf_counter"
            frame = offline_result.frame
            hdr_frame = offline_result.hdr_frame
            aov_frame = offline_result.aov_frame
            metadata.update(dict(offline_result.metadata or {}))
            if visibility_required:
                # Accumulated colour has jittered subpixel samples. Exact paint
                # uses the pixel-centre visibility of this identical camera,
                # geometry and material state, after tonemap and denoise.
                if reference_aov is None:
                    _, reference_aov = renderer.render_with_aov(
                        material_set=material_set, env_maps=env_maps,
                        params=_visibility_reference_params(params),
                        heightmap=heightmap, water_mask=water_mask,
                    )
                aov_frame = reference_aov
                metadata["visibility_sampling"] = "unjittered same-camera reference; exact paint after offline resolve"
        elif requested_effects:
            t0 = time.perf_counter()
            exports = {"_export_hdr": needs_hdr, "_export_visibility": visibility_required} if needs_hdr or visibility_required else {}
            try:
                frame = renderer.render_interactive(
                    material_set=material_set, env_maps=env_maps, params=params,
                    heightmap=heightmap, water_mask=water_mask,
                    clouds=_mapscene_cloud_settings(recipe), label_batches=native_label_batches,
                    vector_batches=native_vector_batches,
                    furniture_batches=None if visibility_required else native_furniture_batches,
                    point_batches=native_point_batches, **exports,
                )
                if exports:
                    hdr_frame, aov_frame = frame._take_interactive_exports()
                    if (needs_hdr and hdr_frame is None) or (visibility_required and aov_frame is None):
                        raise RuntimeError("native effects renderer omitted a requested HDR or visibility output")
            except RuntimeError as error:
                _mapscene_pipeline_block(requested_effects, str(error))
            metadata["terrain_main_pass_ms"] = (time.perf_counter() - t0) * 1000.0
            metadata["timing_source"] = "python_perf_counter"
            pipeline = json.loads(renderer.interactive_pipeline_info())
            if pipeline.get("image_readbacks_before_output") != 0:
                _mapscene_pipeline_block(requested_effects,"requested GPU resources performed an intermediate image transfer")
            if pipeline.get("output_size") != [int(output.width),int(output.height)]:
                _mapscene_pipeline_block(requested_effects,"native output resolution differs from the cartographic viewport")
            from . import _forge3d as native
            execution = json.loads(native.render_execution_report())
            labels = {item["label"] for item in execution.get("passes", ())}
            required_pass = {"ssao": "concordia.ao", "ssgi": "concordia.ssgi",
                             "ssr": "concordia.ssr", "taa": "concordia.temporal",
                             "cloud_shadows": "concordia.cloud_shadows", "height_ao": "concordia.ao",
                             "atmosphere": "concordia.atmosphere", "volumetrics": "concordia.froxels"}
            missing = [effect for effect in requested_effects if required_pass[effect] not in labels]
            if missing:
                _mapscene_pipeline_block(tuple(missing), "native execution did not record the requested GPU passes")
            pipeline["execution_report"] = execution
            metadata["native_pipeline"] = pipeline
            if pipeline.get("transparent_point_layers", 0) and "concordia.transparent_points" in labels:
                metadata["point_cloud_backend"] = "native_oit_points"
                if pipeline.get("point_edl_layers", 0):
                    metadata["point_cloud_edl_backend"] = "weighted_oit_depth_edl"
            screen_effects = [effect for effect in requested_effects if effect in ("ssao", "ssgi", "ssr", "taa")]
            if screen_effects:
                metadata["screen_space_backend"] = "native_concordia"
                metadata["screen_space_effects"] = screen_effects
            if "cloud_shadows" in requested_effects:
                metadata["cloud_shadow_backend"] = "native_concordia"
                cloud_parameters=pipeline["cloud_parameters"]
                metadata["cloud_shadow_strength"]=cloud_parameters["shadow_strength"]
                metadata["cloud_shadow_coverage"]=cloud_parameters["coverage"]
                metadata["cloud_shadow_offset"]=cloud_parameters["offset"]
        elif needs_aov and hasattr(renderer, "render_with_aov"):
            t0 = time.perf_counter()
            frame, aov_frame = renderer.render_with_aov(
                material_set=material_set,
                env_maps=env_maps,
                params=params,
                heightmap=heightmap,
                water_mask=water_mask,
            )
            metadata["terrain_main_pass_ms"] = (time.perf_counter() - t0) * 1000.0
            metadata["timing_source"] = "python_perf_counter"
        else:
            t0 = time.perf_counter()
            frame = renderer.render_terrain_pbr_pom(
                material_set=material_set,
                env_maps=env_maps,
                params=params,
                heightmap=heightmap,
                target=None,
                water_mask=water_mask,
            )
            metadata["terrain_main_pass_ms"] = (time.perf_counter() - t0) * 1000.0
            metadata["timing_source"] = "python_perf_counter"
        if requested_effects and tuple(frame.size) != (int(output.width),int(output.height)):
            _mapscene_pipeline_block(requested_effects,"native frame dimensions would require a CPU resize")
        pixel_centres = _registered_screen_grid(recipe) is not None
        rgba = _frame_to_rgba(frame, output, pixel_centres=pixel_centres)
        if unlit_albedo:
            rgba = _unlit_albedo_rgba(aov_frame, output, pixel_centres=pixel_centres)
            metadata["frame_color_source"] = "native_albedo_srgb"
        if requested_effects:
            readback_info = json.loads(renderer.interactive_pipeline_info())
            metadata["native_pipeline"].update(readback_info)
            if readback_info.get("beauty_readbacks") != 1:
                _mapscene_pipeline_block(requested_effects, "native final beauty readback count was not exactly one")
        source_map = None
        contributing_tiles = None
        if emit_provenance:
            # VERITAS: co-emitted at composite time â€” the source map and the
            # image describe the same frame. No silent fallback: a missing
            # source-id AOV here is a hard error.
            if aov_frame is None or not getattr(aov_frame, "has_source_id", False):
                raise RuntimeError(
                    "MapScene provenance emission did not produce a source-id AOV; "
                    "the native renderer must support AovSettings.source_id"
                )
            source_map = np.asarray(aov_frame.source_id(), dtype=np.uint32)
            contributing_tiles = list(renderer.read_contributing_tiles())
        if building_scatter is not None and hasattr(renderer, "get_scatter_stats"):
            metadata["building_scatter_stats"] = dict(renderer.get_scatter_stats())
        if hasattr(renderer, "get_material_vt_stats"):
            metadata["material_vt_stats"] = dict(renderer.get_material_vt_stats())
    except BaseException:
        if holder is not None:
            holder.clear()
        raise
    return _MapSceneNativeRenderResult(
        rgba=rgba,
        aov_frame=aov_frame,
        hdr_frame=hdr_frame,
        metadata=metadata,
        source_map=source_map,
        contributing_tiles=contributing_tiles,
        terrain_params=params,
        # Same rule as TerrainProjector: the interactive route and registered
        # screen grids draw with the shared camera matrices.
        projection_shared_frame=bool(requested_effects) or _registered_screen_grid(recipe) is not None,
    )


def _replayed_terrain_params(recipe: "SceneRecipe", compiled: "CompiledScenePlan") -> Any | None:
    """The terrain projection params a native render of ``recipe`` draws with.

    Mirrors `_render_native_offscreen_result` and
    `_render_terrain_renderer_result_impl` up to `_build_mapscene_terrain_params`:
    the same terrain samples and no-data floor, the same CHRONOS frame and the
    same internal render size. Used when a cache replay publishes a frame
    without drawing it; camera, clip and size equal those of the drawn frame.
    """
    if recipe.output is None:
        return None
    heightmap = _load_native_heightmap(recipe.terrain)
    if heightmap is None:
        return None
    heightmap, nodata_height_below = _mapscene_nodata_heightmap(heightmap)
    frame = getattr(compiled, "frame", None)
    from ._map_scene_rasters import area_majority_layer

    output = recipe.output
    exact_size = bool(_mapscene_native_effects(recipe)) or area_majority_layer(recipe) is not None
    render_size = ((int(output.width), int(output.height)) if exact_size
                   else (max(64, int(output.width)), max(64, int(output.height))))
    return _build_mapscene_terrain_params(
        recipe, heightmap, render_size,
        nodata_height_below=nodata_height_below,
        chronos_frame_json=frame.to_json() if frame is not None else None,
        projection_only=True,
    )


def _render_terrain_renderer_rgba(recipe: "SceneRecipe", heightmap: Any) -> Any | None:
    result = _render_terrain_renderer_result(recipe, heightmap)
    return None if result is None else result.rgba


def _rgba01(color: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
    return (
        float(color[0]) / 255.0,
        float(color[1]) / 255.0,
        float(color[2]) / 255.0,
        float(color[3]) / 255.0,
    )


def _pixel_to_ndc(point: tuple[int, int], width: int, height: int) -> tuple[float, float]:
    if getattr(point, "terrain_projected", False):
        # Native terrain pixels use the viewport extent, not width/height - 1.
        return (float(point[0]) * 2.0 / width - 1.0,
                1.0 - float(point[1]) * 2.0 / height)
    x = -1.0 if width <= 1 else (float(point[0]) / float(width - 1)) * 2.0 - 1.0
    y = 1.0 if height <= 1 else 1.0 - (float(point[1]) / float(height - 1)) * 2.0
    return (max(-1.0, min(1.0, x)), max(-1.0, min(1.0, y)))


def _vector_point_to_pixel(point: Sequence[Any], layer: "VectorOverlay", width: int, height: int) -> tuple[int, int]:
    grid = _metadata_dict(layer.metadata).get("preparation_grid")
    if grid is None or getattr(point, "terrain_projected", False):
        # Camera-projected terrain pixels already carry the native viewport convention.
        return _render_point_to_pixel(point, width, height)
    from .alignment import _affine_from_metadata
    column, row = ~_affine_from_metadata(grid["geotransform"]) * (float(point[0]), float(point[1]))
    # Prepared vectors keep geographic coordinates in the recipe. Only this
    # explicit display seam converts them to the shared target-grid footprint.
    if "registration" not in grid:
        return (int(round(column / grid["width"] * (width - 1))),
                int(round(row / grid["height"] * (height - 1))))
    from .raster_registration import corner_to_node_uv

    u, v = corner_to_node_uv(column, row, grid["width"], grid["height"])
    return (int(round(u * width - 0.5)), int(round(v * height - 0.5)))


def _vector_layer_requires_precise_raster(layer: "VectorOverlay") -> bool:
    """Return True when the layer needs the deterministic Python stroke path.

    Dash arrays, non-round joins, and explicit miter limits are beyond the
    native OIT vector bridge. SUTURA permits the existing precise Python
    compositor when its backend is identified explicitly in render metadata.
    """
    if (layer.metadata or {}).get("material_presentation") == "protected feature paint":
        return True
    line_paint = _render_paint(layer, "line")
    line_layout = _render_layout(layer, "line")
    dash_array = getattr(layer, "dash_array", None) or line_paint.get("line-dasharray")
    line_join = str(line_layout.get("line-join") or getattr(layer, "line_join", "round") or "round").lower()
    if dash_array:
        return True
    for feature in layer.features or ():
        geometry = feature.get("geometry") if isinstance(feature, Mapping) else None
        if not isinstance(geometry, Mapping):
            continue
        geometry_type = str(geometry.get("type", "")).lower()
        if "polygon" in geometry_type and line_join != "round":
            if any(getattr(point, "terrain_projected", False)
                   for polygon in _render_geometry_polygon_rings(geometry)
                   for ring in polygon for point in ring):
                return True
        if "polygon" not in geometry_type and (line_join != "round" or "line-miter-limit" in line_layout):
            if len(_render_geometry_points(geometry)) > 2:
                return True
    return False


def _alpha_composite_rgba(bottom: Any, top: Any, *, linear_light: bool = False) -> Any:
    import numpy as np

    dst = np.asarray(bottom, dtype=np.uint8)
    src = np.asarray(top, dtype=np.uint8)
    if src.ndim != 3 or src.shape != dst.shape or src.shape[2] != 4:
        raise RuntimeError("native vector compositor returned an invalid RGBA image")
    if linear_light:
        return over_srgb8(src, dst)
    return _alpha_composite_rgba_legacy(dst, src)


def _alpha_composite_rgba_legacy(dst: Any, src: Any) -> Any:
    import numpy as np

    alpha = src[..., 3:4].astype(np.float32) / 255.0
    out = dst.copy()
    out[..., :3] = np.clip(
        dst[..., :3].astype(np.float32) * (1.0 - alpha) + src[..., :3].astype(np.float32) * alpha,
        0.0,
        255.0,
    ).astype(np.uint8)
    out[..., 3] = np.maximum(dst[..., 3], src[..., 3])
    return np.ascontiguousarray(out)


def _vector_has_fill_only_style(layer: "VectorOverlay") -> bool:
    # A styled fill without a line must not acquire a fallback outline whose
    # color changes with the number of features in the recipe.
    return (
        bool(_render_style_layers(layer, "fill"))
        and not _render_style_layers(layer, "line")
        and "fill-outline-color" not in _render_paint(layer, "fill")
        and layer.width_px is None
        and layer.width_world is None
        and not layer.dash_array
    )


def _native_vector_payload_for_layer(
    layer: "VectorOverlay", width: int, height: int, *, linear_light: bool = False,
) -> tuple[list[Any], list[Any], list[Any], list[Any], list[Any], list[Any]] | None:
    line_paint = _render_paint(layer, "line")
    from .style import evaluate_color_expr, evaluate_number_expr

    fill_only = linear_light and _vector_has_fill_only_style(layer)
    fallback_rgb = _render_rgb(layer.to_dict(), salt="vector")
    line_color_value = line_paint.get("line-color")
    line_color = (
        (*fallback_rgb, 255)
        if isinstance(line_color_value, list)
        else _render_color(line_color_value, (*fallback_rgb, 255))
    )
    line_opacity_value = line_paint.get("line-opacity")
    line_opacity = (
        line_color[3] / 255.0
        if isinstance(line_opacity_value, list)
        else _render_number(line_opacity_value, line_color[3] / 255.0)
    )
    line_rgba = _rgba01((line_color[0], line_color[1], line_color[2], max(0, min(255, int(round(line_opacity * 255.0))))))
    line_width_value = (
        getattr(layer, "width_px", None)
        if getattr(layer, "width_px", None) is not None
        else line_paint.get(
            "line-width",
            getattr(layer, "width_world", None)
            if getattr(layer, "width_world", None) is not None
            else 2.0,
        )
    )
    line_width = max(1.0, 2.0 if isinstance(line_width_value, list) else _render_number(line_width_value, 2.0))
    dash_array = getattr(layer, "dash_array", None) or line_paint.get("line-dasharray")

    points_xy: list[tuple[float, float]] = []
    point_rgba_values: list[tuple[float, float, float, float]] = []
    point_sizes: list[float] = []
    polylines: list[list[tuple[float, float]]] = []
    polyline_rgba: list[tuple[float, float, float, float]] = []
    stroke_width: list[float] = []

    def append_line(points, rgba, stroke):
        # The native OIT bridge counts polylines as draw instances. A projected
        # path is densified along the DEM, so give each segment its own instance
        # to ensure the complete path is drawn. Legacy screen payloads stay intact.
        paths = (zip(points, points[1:]) if any(
            getattr(point, "terrain_projected", False) for point in points) else (points,))
        for path in paths:
            polylines.append([_pixel_to_ndc(point, width, height) for point in path])
            polyline_rgba.append(rgba)
            stroke_width.append(stroke)

    for feature in layer.features or ():
        geometry = feature.get("geometry") if isinstance(feature, Mapping) else None
        if not isinstance(geometry, Mapping):
            continue
        properties = feature.get("properties") if isinstance(feature.get("properties"), Mapping) else {}
        feature_rgba = line_rgba
        if "line-color" in line_paint:
            evaluated = evaluate_color_expr(line_paint.get("line-color"), dict(properties))
            if evaluated is not None:
                feature_rgba = tuple(float(value) for value in evaluated)
        if "line-opacity" in line_paint:
            opacity = evaluate_number_expr(line_paint.get("line-opacity"), dict(properties))
            if opacity is not None:
                feature_rgba = (
                    feature_rgba[0],
                    feature_rgba[1],
                    feature_rgba[2],
                    max(0.0, min(1.0, feature_rgba[3] * float(opacity))),
                )
        feature_width = feature.get("_projected_width_px", line_width)
        if "_projected_width_px" not in feature and getattr(layer, "width_px", None) is None and "line-width" in line_paint:
            evaluated_width = evaluate_number_expr(line_paint.get("line-width"), dict(properties))
            if evaluated_width is not None:
                feature_width = max(1.0, float(evaluated_width))
        geometry_type = str(geometry.get("type", "")).lower()
        if "polygon" in geometry_type:
            if fill_only or feature.get("_terrain_fill_only"):
                continue
            for polygon_rings in _render_geometry_polygon_rings(geometry):
                for ring in polygon_rings:
                    points = [_vector_point_to_pixel(point, layer, width, height) for point in ring]
                    if len(points) < 2:
                        continue
                    if points[0] != points[-1]:
                        points.append(points[0])
                    append_line(points, feature_rgba, feature_width)
            continue
        points = [_vector_point_to_pixel(point, layer, width, height) for point in _render_geometry_points(geometry)]
        if geometry_type == "point" and points:
            points_xy.append(_pixel_to_ndc(points[0], width, height))
            point_rgba_values.append(feature_rgba)
            point_sizes.append(feature_width)
            continue
        if len(points) < 2:
            continue
        segments = _render_dash_segments(points, dash_array) if dash_array else [points]
        for segment in segments:
            if len(segment) < 2:
                continue
            append_line(segment, feature_rgba, feature_width)

    return points_xy, point_rgba_values, point_sizes, polylines, polyline_rgba, stroke_width


def _native_polygon_payload_for_layers(
    layers: Sequence["VectorOverlay"],
    width: int,
    height: int,
    *,
    linear_light: bool = False,
) -> tuple[list[Any], list[Any], list[tuple[float, float, float, float]]] | None:
    import numpy as np

    exteriors: list[Any] = []
    holes: list[Any] = []
    fill_rgba: list[tuple[float, float, float, float]] = []

    for layer in layers:
        fill_paint = _render_paint(layer, "fill")
        fallback_rgb = _render_rgb(layer.to_dict(), salt="vector")
        fill_color_value = fill_paint.get("fill-color")
        fill_color = (
            (*fallback_rgb, 255)
            if isinstance(fill_color_value, list)
            else _render_color(fill_color_value, (*fallback_rgb, 96))
        )
        fill_opacity_value = fill_paint.get("fill-opacity")
        fill_opacity = (
            fill_color[3] / 255.0
            if isinstance(fill_opacity_value, list)
            else _render_number(fill_opacity_value, fill_color[3] / 255.0)
        )
        for feature in layer.features or ():
            geometry = feature.get("geometry") if isinstance(feature, Mapping) else None
            if not isinstance(geometry, Mapping):
                continue
            geometry_type = str(geometry.get("type", "")).lower()
            if "polygon" not in geometry_type:
                continue
            properties = feature.get("properties") if isinstance(feature.get("properties"), Mapping) else {}
            feature_fill_color = _render_feature_color(fill_color_value, properties, fill_color)
            feature_fill_opacity = _render_feature_number(fill_opacity_value, properties, fill_opacity)
            if linear_light:
                if not math.isfinite(feature_fill_opacity):
                    raise ValueError("fill-opacity must be finite")
                alpha = max(0.0, min(1.0, feature_fill_opacity))
            else:
                alpha = max(0, min(255, round(feature_fill_opacity * 255.0))) / 255.0
            red, green, blue, _ = _rgba01(feature_fill_color)
            for polygon_rings in _render_geometry_polygon_rings(geometry):
                if not polygon_rings:
                    continue
                exterior = [_pixel_to_ndc(_vector_point_to_pixel(point, layer, width, height), width, height) for point in polygon_rings[0]]
                if len(exterior) < 3:
                    continue
                exteriors.append(np.asarray(exterior, dtype=np.float64))
                hole_set = []
                for ring in polygon_rings[1:]:
                    hole = [_pixel_to_ndc(_vector_point_to_pixel(point, layer, width, height), width, height) for point in ring]
                    if len(hole) >= 3:
                        hole_set.append(np.asarray(hole, dtype=np.float64))
                holes.append(hole_set)
                fill_rgba.append((red, green, blue, alpha))

    if not exteriors:
        return None
    return exteriors, holes, fill_rgba


def _composite_python_precise_vector_layers(
    base: Any,
    recipe: "SceneRecipe",
    vector_layers: list["VectorOverlay"],
    *,
    clip_to_geometry: bool = False,
    fallback_rgb: tuple[int, int, int] | None = None,
    linear_light: bool = False,
) -> tuple[Any, bool]:
    """Composite precise styles; native coverage authoring clips each primitive's support."""

    import numpy as np

    tagged_base = isinstance(base, RgbaLayer)
    if linear_light:
        if tagged_base:
            working = to_linear_premultiplied(base)
            out = RgbaLayer(working.data.copy(), "linear", "premultiplied")
        else:
            out = to_linear_premultiplied(RgbaLayer(base, "srgb", "straight"))
        clip_to_geometry = True
    else:
        out = np.ascontiguousarray(base.copy())

    def style_alpha(opacity: float) -> float:
        value = opacity * 255.0
        return max(0, min(255, value if linear_light else int(round(value))))

    height, width = out.shape[:2]
    for layer in vector_layers:
        line_paint = _render_paint(layer, "line")
        line_layout = _render_layout(layer, "line")
        fill_paint = _render_paint(layer, "fill")
        layer_rgb = fallback_rgb if fallback_rgb is not None else _render_rgb(layer.to_dict(), salt="vector")
        line_color_value = line_paint.get("line-color")
        line_color = (
            (*layer_rgb, 255)
            if _render_is_style_expression(line_color_value)
            else _render_color(line_color_value, (*layer_rgb, 255))
        )
        line_opacity_value = line_paint.get("line-opacity")
        line_opacity = (
            line_color[3] / 255.0
            if _render_is_style_expression(line_opacity_value)
            else _render_number(line_opacity_value, line_color[3] / 255.0)
        )
        line_color = (
            line_color[0],
            line_color[1],
            line_color[2],
            style_alpha(line_opacity),
        )
        line_width = _render_resolve_line_width_px(layer, line_paint, recipe, width, height)
        line_cap = str(
            line_layout.get("line-cap") or getattr(layer, "line_cap", "butt") or "butt"
        ).lower()
        line_join = str(
            line_layout.get("line-join") or getattr(layer, "line_join", "miter") or "miter"
        ).lower()
        miter_limit = _render_number(line_layout.get("line-miter-limit"), 4.0)
        dash_array = getattr(layer, "dash_array", None) or line_paint.get("line-dasharray")
        fill_color_value = fill_paint.get("fill-color")
        fill_color = (
            (*layer_rgb, 160)
            if _render_is_style_expression(fill_color_value)
            else _render_color(fill_color_value, (*layer_rgb, 160))
        )
        fill_opacity_value = fill_paint.get("fill-opacity")
        fill_opacity = (
            fill_color[3] / 255.0
            if _render_is_style_expression(fill_opacity_value)
            else _render_number(fill_opacity_value, fill_color[3] / 255.0)
        )
        fill_color = (
            fill_color[0],
            fill_color[1],
            fill_color[2],
            style_alpha(fill_opacity),
        )
        for feature in layer.features or ():
            geometry = feature.get("geometry") if isinstance(feature, Mapping) else None
            if not isinstance(geometry, Mapping):
                continue
            properties = _render_properties(feature)
            feature_line_color = _render_feature_color(
                line_color_value, properties, line_color
            )
            feature_line_opacity = _render_feature_number(
                line_opacity_value, properties, feature_line_color[3] / 255.0
            )
            feature_line_color = (
                feature_line_color[0],
                feature_line_color[1],
                feature_line_color[2],
                style_alpha(feature_line_opacity),
            )
            feature_line_width = feature.get("_projected_width_px", line_width)
            if "_projected_width_px" not in feature and getattr(layer, "width_px", None) is None and _render_is_style_expression(
                line_paint.get("line-width")
            ):
                feature_line_width = max(
                    1.0,
                    _render_feature_number(
                        line_paint.get("line-width"), properties, line_width
                    ),
                )
            feature_fill_color = _render_feature_color(
                fill_color_value, properties, fill_color
            )
            feature_fill_opacity = _render_feature_number(
                fill_opacity_value, properties, feature_fill_color[3] / 255.0
            )
            feature_fill_color = (
                feature_fill_color[0],
                feature_fill_color[1],
                feature_fill_color[2],
                style_alpha(feature_fill_opacity),
            )
            geometry_type = str(geometry.get("type", "")).lower()
            if geometry_type in {"polygon", "multipolygon"}:
                for polygon_rings in _render_geometry_polygon_rings(geometry):
                    pixel_rings = [
                        [_vector_point_to_pixel(point, layer, width, height) for point in ring]
                        for ring in polygon_rings
                        if len(ring) >= 3
                    ]
                    if not pixel_rings:
                        continue
                    if not feature.get("_terrain_stroke_only"):
                        _render_draw_polygon_fill(out, pixel_rings, feature_fill_color,
                                                  clip_to_geometry=clip_to_geometry)
                    for ring_points in (() if feature.get("_terrain_fill_only") else pixel_rings):
                        if ring_points and ring_points[0] != ring_points[-1]:
                            ring_points = [*ring_points, ring_points[0]]
                        if len(ring_points) >= 2:
                            _render_draw_polyline(
                                out,
                                ring_points,
                                feature_line_color,
                                width_px=feature_line_width,
                                cap=line_cap,
                                join=line_join,
                                dash_array=dash_array,
                                miter_limit=miter_limit,
                                clip_to_geometry=clip_to_geometry,
                            )
                continue
            points = [
                _vector_point_to_pixel(point, layer, width, height)
                for point in _render_geometry_points(geometry)
            ]
            if len(points) == 1:
                _render_draw_pixel_block(
                    out,
                    points[0][0],
                    points[0][1],
                    feature_line_color,
                    radius=max(1, int(round(feature_line_width))),
                )
            elif len(points) >= 2:
                _render_draw_polyline(
                    out,
                    points,
                    feature_line_color,
                    width_px=feature_line_width,
                    cap=line_cap,
                    join=line_join,
                    dash_array=dash_array,
                    miter_limit=miter_limit,
                    clip_to_geometry=clip_to_geometry,
                )
    return (to_srgb8(out).data if linear_light and not tagged_base else out), True


def _composite_native_vector_layers(base: Any, recipe: "SceneRecipe", *, linear_light: bool | None = None) -> tuple[Any, bool]:
    from ._map_scene_materials import physical_vector
    vector_layers = [layer for layer in recipe.layers if isinstance(layer, VectorOverlay) and not physical_vector(layer)]
    if not vector_layers:
        return base, False

    import numpy as np

    linear_light = _uses_linear_compositing(recipe) if linear_light is None else linear_light
    if any(_vector_layer_requires_precise_raster(layer) for layer in vector_layers):
        return _composite_python_precise_vector_layers(base, recipe, vector_layers, linear_light=linear_light)

    try:
        import forge3d as f3d
    except Exception:
        return base, False

    vector_render = getattr(f3d, "vector_render_oit_py", None)
    polygon_render = getattr(f3d, "vector_render_polygons_fill_py", None)

    height, width = base.shape[:2]
    composited = False
    linear_native = linear_light and _uses_linear_compositing(recipe)
    native_options = {"linear_light": True} if linear_native else {}
    tagged_base = isinstance(base, RgbaLayer)
    working = (to_linear_premultiplied(base if tagged_base else RgbaLayer(base, "srgb", "straight"))
               if linear_native else None)

    def composite(destination, overlay, alpha_mode):
        nonlocal working
        if working is None:
            return _alpha_composite_rgba(destination, overlay)
        source = np.asarray(overlay)
        if source.shape != working.shape:
            raise RuntimeError("native vector compositor returned an invalid RGBA image")
        if source.dtype != np.float32:
            raise RuntimeError("linear native vector compositor must return float32 RGBA")
        working = over(to_linear_premultiplied(RgbaLayer(source, "linear", alpha_mode)), working)
        return destination

    def finish(destination, drawn):
        if not drawn or working is None:
            return destination, drawn
        return (working if tagged_base else to_srgb8(working).data), drawn


    polygon_payload = _native_polygon_payload_for_layers(
        vector_layers, int(width), int(height), linear_light=linear_native,
    )
    if polygon_payload is not None:
        if polygon_render is None:
            return base, False
        polygon_overlay = polygon_render(
            int(width),
            int(height),
            polygon_payload[0],
            polygon_payload[1],
            fill_rgba_list=polygon_payload[2],
            coordinates_are_ndc=True,
            **native_options,
        )
        base = composite(base, polygon_overlay, "premultiplied")
        composited = True

    if vector_render is None:
        return finish(base, composited)

    points_xy: list[tuple[float, float]] = []
    point_rgba: list[tuple[float, float, float, float]] = []
    point_size: list[float] = []
    polylines: list[list[tuple[float, float]]] = []
    polyline_rgba: list[tuple[float, float, float, float]] = []
    stroke_width: list[float] = []

    for layer in vector_layers:
        payload = _native_vector_payload_for_layer(
            layer, int(width), int(height), linear_light=linear_native,
        )
        if payload is None:
            return base, False
        layer_points, layer_point_rgba, layer_point_size, layer_lines, layer_line_rgba, layer_widths = payload
        points_xy.extend(layer_points)
        point_rgba.extend(layer_point_rgba)
        point_size.extend(layer_point_size)
        polylines.extend(layer_lines)
        polyline_rgba.extend(layer_line_rgba)
        stroke_width.extend(layer_widths)

    if not points_xy and not polylines:
        return finish(base, composited)

    overlay = vector_render(
        int(width),
        int(height),
        points_xy=points_xy or None,
        point_rgba=point_rgba or None,
        point_size=point_size or None,
        polylines=polylines or None,
        polyline_rgba=polyline_rgba or None,
        stroke_width=stroke_width or None,
        **native_options,
    )
    return finish(composite(base, overlay, "straight"), True)


def _pointcloud_payload_for_layer(
    layer: "PointCloudLayer",
    width: int,
    height: int,
) -> tuple[list[tuple[float, float]], list[tuple[float, float, float, float]], list[float]] | None:
    metadata = _metadata_dict(layer.metadata)
    return _point_payload(
        metadata.get("positions"),
        metadata.get("colors"),
        metadata,
        width,
        height,
        path=Path(layer.path) if layer.path is not None else None,
        point_count=layer.point_count,
    )


def _edl_settings(metadata: Mapping[str, Any] | None) -> tuple[bool, float, float]:
    data = _metadata_dict(metadata)
    enabled = bool(data.get("edl")) or str(data.get("shading", "")).lower() == "edl"
    strength = max(0.0, _render_number(data.get("edl_strength"), 1.5))
    radius = max(1.0, _render_number(data.get("edl_radius_px"), 1.0))
    return enabled, strength, radius


def _point_payload(
    positions: Any,
    colors: Any,
    metadata: dict[str, Any],
    width: int,
    height: int,
    *,
    path: Path | None = None,
    point_count: int | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[float, float, float, float]], list[float]] | None:
    import numpy as np

    if positions is None:
        if path is None:
            return None
        try:
            from . import pointcloud as pointcloud_mod

            dataset = pointcloud_mod.open_pointcloud(path)
            budget = int(metadata.get("point_budget", point_count or 100_000))
            data = dataset.read_points(budget=budget)
            positions = data.positions
            colors = data.colors
            if metadata.get("bounds") is None and getattr(dataset, "bounds", None) is not None:
                bounds_obj = dataset.bounds
                metadata["bounds"] = (
                    bounds_obj.min[0],
                    bounds_obj.min[1],
                    bounds_obj.max[0],
                    bounds_obj.max[1],
                )
        except Exception:
            return None
    points = np.asarray(positions, dtype=np.float64).reshape((-1, 3))
    if points.size == 0:
        return None
    points_xy = _project_world_xy(points, metadata, width, height)
    if points_xy is None:
        return None
    color = _rgba01(_render_color(metadata.get("color"), (255, 255, 255, 220)))
    if colors is not None:
        color_arr = np.asarray(colors, dtype=np.uint8).reshape((-1, 3))
        point_rgba = [(float(r) / 255.0, float(g) / 255.0, float(b) / 255.0, color[3]) for r, g, b in color_arr[: len(points_xy)]]
    else:
        point_rgba = [color] * len(points_xy)
    size = max(1.0, _render_number(metadata.get("point_size"), 4.0))
    return points_xy, point_rgba, [size] * len(points_xy)


def _project_world_xy(
    points: Any,
    metadata: Mapping[str, Any],
    width: int,
    height: int,
) -> list[tuple[float, float]] | None:
    """Project one shared f64 scene extent; callers must not normalize per tile."""
    import numpy as np

    points = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    if points.size == 0 or not np.isfinite(points).all():
        return None
    xy = points[:, :2]
    bounds = metadata.get("bounds")
    if bounds is not None and len(bounds) >= 4:
        x0, y0, x1, y1 = (float(value) for value in list(bounds)[:4])
        span = np.asarray([max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)], dtype=np.float64)
        uv = (xy - np.asarray([x0, y0], dtype=np.float64)) / span
    else:
        lo = xy.min(axis=0)
        hi = xy.max(axis=0)
        uv = (xy - lo) / np.maximum(hi - lo, 1e-9)
    uv = np.clip(uv, 0.0, 1.0)
    return [_pixel_to_ndc((float(x) * (width - 1), float(y) * (height - 1)), width, height) for x, y in uv]


def _transform_tiles3d_positions(positions: Any, transform: Any) -> Any:
    """Apply a column-major 3D Tiles content transform in f64."""
    import numpy as np

    points = np.asarray(positions, dtype=np.float64).reshape((-1, 3))
    matrix = np.asarray(transform, dtype=np.float64).reshape((4, 4), order="F")
    homogeneous = np.concatenate(
        [points, np.ones((len(points), 1), dtype=np.float64)], axis=1
    )
    transformed = homogeneous @ matrix.T
    w = transformed[:, 3:4]
    if not np.isfinite(transformed).all() or np.any(np.abs(w) <= np.finfo(np.float64).tiny):
        raise ValueError("3D Tiles transform produced a non-finite or zero homogeneous coordinate")
    return transformed[:, :3] / w


def _project_tiles3d_perspective(
    points: Any,
    metadata: Mapping[str, Any],
    width: int,
    height: int,
) -> list[tuple[float, float]] | None:
    """Perspective-project one f64 3D-Tiles scene after scene-anchor subtraction."""
    import numpy as np

    world = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    if world.size == 0 or not np.isfinite(world).all():
        return None
    lo = world.min(axis=0)
    hi = world.max(axis=0)
    scene_anchor = (lo + hi) * 0.5
    span = max(float(np.max(hi - lo)), 1.0)
    target = np.asarray(metadata.get("camera_target", scene_anchor), dtype=np.float64).reshape(3)
    if "camera_position" in metadata:
        eye = np.asarray(metadata["camera_position"], dtype=np.float64).reshape(3)
    else:
        eye = scene_anchor + np.asarray([span * 1.5, span * 1.2, span * 1.5])
    forward = target - eye
    forward_length = float(np.linalg.norm(forward))
    if not np.isfinite(forward_length) or forward_length <= np.finfo(np.float64).eps:
        raise ValueError("3D Tiles camera eye and target must be distinct")
    forward /= forward_length
    up_hint = np.asarray(metadata.get("camera_up", (0.0, 1.0, 0.0)), dtype=np.float64).reshape(3)
    right = np.cross(forward, up_hint)
    if np.linalg.norm(right) <= np.finfo(np.float64).eps:
        up_hint = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
        right = np.cross(forward, up_hint)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    # Subtract one f64 scene/frame anchor before any display-space narrowing.
    relative = world - eye
    camera_x = relative @ right
    camera_y = relative @ up
    camera_z = relative @ forward
    fov_y = np.deg2rad(float(metadata.get("fov_y_deg", 45.0)))
    if not 0.0 < fov_y < np.pi:
        raise ValueError("3D Tiles fov_y_deg must be between 0 and 180")
    focal = 1.0 / np.tan(fov_y * 0.5)
    aspect = max(float(width), 1.0) / max(float(height), 1.0)
    visible = camera_z > max(float(metadata.get("near", 1.0e-6)), np.finfo(np.float64).eps)
    safe_z = np.where(visible, camera_z, 1.0)
    ndc_x = camera_x * focal / (safe_z * aspect)
    ndc_y = camera_y * focal / safe_z
    return [
        (float(x), float(y)) if is_visible else (float("nan"), float("nan"))
        for x, y, is_visible in zip(ndc_x, ndc_y, visible)
    ]


def _pick_tiles3d_projected(
    points: Any,
    metadata: Mapping[str, Any],
    width: int,
    height: int,
    screen_ndc: tuple[float, float],
    *,
    tolerance_ndc: float = 0.02,
) -> int | None:
    """Pick the nearest visible 3D-Tiles point in the same shared projection."""
    import numpy as np

    projected = _project_tiles3d_perspective(points, metadata, width, height)
    if projected is None:
        return None
    xy = np.asarray(projected, dtype=np.float64)
    visible = np.isfinite(xy).all(axis=1) & (np.abs(xy[:, 0]) <= 1.0) & (np.abs(xy[:, 1]) <= 1.0)
    if not np.any(visible):
        return None
    delta = xy - np.asarray(screen_ndc, dtype=np.float64)
    distance = np.linalg.norm(delta, axis=1)
    distance[~visible] = np.inf
    index = int(np.argmin(distance))
    return index if distance[index] <= float(tolerance_ndc) else None


def _tiles3d_layer_has_native_geometry(layer: "Tiles3DLayer") -> bool:
    path = _source_path(layer.source)
    return bool(path and str(path).lower().endswith((".pnts", ".b3dm", "tileset.json")))


def _decoded_pnts_payload(
    decoded: Mapping[str, Any],
    metadata: dict[str, Any],
    width: int,
    height: int,
) -> tuple[list[tuple[float, float]], list[tuple[float, float, float, float]], list[float]] | None:
    return _point_payload(
        decoded.get("positions"),
        decoded.get("colors"),
        metadata,
        width,
        height,
        point_count=int(decoded.get("point_count", 0)),
    )


def _tiles3d_position_source_bytes(positions: Any) -> int:
    import numpy as np

    return int(np.asarray(positions, dtype=np.float64).reshape((-1, 3)).nbytes)


def _decoded_b3dm_payload(
    decoded: Mapping[str, Any],
    metadata: dict[str, Any],
    width: int,
    height: int,
) -> tuple[list[list[tuple[float, float]]], list[tuple[float, float, float, float]], list[float]] | None:
    import numpy as np

    positions = decoded.get("positions")
    if positions is None:
        return None
    mesh_metadata = dict(metadata)
    mesh_metadata["color"] = metadata.get("mesh_color", metadata.get("color", "#f8fafc"))
    point_payload = _point_payload(positions, None, mesh_metadata, width, height)
    if point_payload is None:
        return None
    vertices = point_payload[0]
    raw_indices = decoded.get("indices")
    if raw_indices is None:
        indices = np.arange(len(vertices), dtype=np.int64)
    else:
        indices = np.asarray(raw_indices, dtype=np.int64).reshape((-1,))
    if len(indices) < 3:
        return None
    triangles = indices[: (len(indices) // 3) * 3].reshape((-1, 3))
    color = _rgba01(_render_color(mesh_metadata.get("color"), (248, 250, 252, 230)))
    width_px = max(1.0, _render_number(metadata.get("mesh_width", metadata.get("line_width", 2.0)), 2.0))
    polylines: list[list[tuple[float, float]]] = []
    for a, b, c in triangles:
        if min(a, b, c) < 0 or max(a, b, c) >= len(vertices):
            continue
        polylines.append([vertices[int(a)], vertices[int(b)], vertices[int(c)], vertices[int(a)]])
    if not polylines:
        return None
    return polylines, [color] * len(polylines), [width_px] * len(polylines)


def _tiles3d_payload_for_content(
    path: Path,
    metadata: dict[str, Any],
    width: int,
    height: int,
    tiles3d: Any,
) -> tuple[
    list[tuple[float, float]],
    list[tuple[float, float, float, float]],
    list[float],
    list[list[tuple[float, float]]],
    list[tuple[float, float, float, float]],
    list[float],
    bool,
    bool,
    int,
] | None:
    suffix = str(path).lower()
    if suffix.endswith(".pnts"):
        decoded = tiles3d.decode_pnts(path.read_bytes())
        payload = _decoded_pnts_payload(decoded, metadata, width, height)
        if payload is None:
            return None
        points, rgba, sizes = payload
        return points, rgba, sizes, [], [], [], True, True, _tiles3d_position_source_bytes(decoded.get("positions"))
    if suffix.endswith(".b3dm"):
        decoded = tiles3d.decode_b3dm(path.read_bytes())
        payload = _decoded_b3dm_payload(decoded, metadata, width, height)
        if payload is None:
            return None
        polylines, rgba, widths = payload
        return [], [], [], polylines, rgba, widths, False, True, _tiles3d_position_source_bytes(decoded.get("positions"))
    return None


def _tiles3d_render_payload_for_layer(
    layer: "Tiles3DLayer",
    width: int,
    height: int,
) -> tuple[
    list[tuple[float, float]],
    list[tuple[float, float, float, float]],
    list[float],
    list[list[tuple[float, float]]],
    list[tuple[float, float, float, float]],
    list[float],
    bool,
    bool,
    int,
] | None:
    path = _source_path(layer.source)
    if not path or not str(path).lower().endswith((".pnts", ".b3dm", "tileset.json")):
        return None
    metadata = _metadata_dict(layer.metadata)
    try:
        from . import tiles3d
    except Exception:
        return None
    if str(path).lower().endswith((".pnts", ".b3dm")):
        try:
            return _tiles3d_payload_for_content(Path(path), metadata, width, height, tiles3d)
        except Exception:
            return None

    try:
        dataset = tiles3d.Tiles3dDataset.from_tileset_json(path)
        camera = metadata.get("camera_position", (0.0, 0.0, 0.0))
        visible = dataset.traverse(
            tuple(float(value) for value in camera),
            sse_threshold=float(metadata.get("sse_threshold", 16.0)),
            max_depth=int(metadata.get("max_depth", 32)),
        )
    except Exception:
        return None

    import numpy as np

    point_chunks: list[tuple[Any, Any]] = []
    mesh_chunks: list[tuple[Any, Any]] = []
    source_bytes = 0
    for tile in visible:
        tile_path = str(tile.get("resolved_path") or tile.get("uri") or "")
        if not tile_path.lower().endswith((".pnts", ".b3dm")):
            continue
        try:
            transform = tile.get("world_transform") or np.eye(4, dtype=np.float64).reshape(16, order="F")
            raw = Path(tile_path).read_bytes()
            if tile_path.lower().endswith(".pnts"):
                decoded = tiles3d.decode_pnts(raw)
                positions = _transform_tiles3d_positions(decoded.get("positions"), transform)
                source_bytes += _tiles3d_position_source_bytes(positions)
                colors = decoded.get("colors")
                if colors is None and decoded.get("colors_rgba") is not None:
                    colors = np.asarray(decoded["colors_rgba"], dtype=np.uint8).reshape((-1, 4))[:, :3]
                point_chunks.append((positions, colors))
            else:
                decoded = tiles3d.decode_b3dm(raw)
                positions = _transform_tiles3d_positions(decoded.get("positions"), transform)
                source_bytes += _tiles3d_position_source_bytes(positions)
                indices = np.asarray(decoded.get("indices"), dtype=np.int64).reshape((-1,))
                mesh_chunks.append((positions, indices))
        except Exception:
            continue
    if not point_chunks and not mesh_chunks:
        return None

    # One scene-wide projection preserves the relative placement of every tile.
    world_chunks = [chunk[0] for chunk in point_chunks] + [chunk[0] for chunk in mesh_chunks]
    world_positions = np.concatenate(world_chunks, axis=0)
    projected = _project_tiles3d_perspective(world_positions, metadata, width, height)
    if projected is None:
        return None

    point_color_default = _rgba01(_render_color(metadata.get("color"), (255, 255, 255, 220)))
    mesh_color = _rgba01(
        _render_color(metadata.get("mesh_color", metadata.get("color")), (248, 250, 252, 230))
    )
    point_size = max(1.0, _render_number(metadata.get("point_size"), 4.0))
    mesh_width = max(1.0, _render_number(metadata.get("mesh_width", metadata.get("line_width", 2.0)), 2.0))
    all_points: list[tuple[float, float]] = []
    all_rgba: list[tuple[float, float, float, float]] = []
    all_sizes: list[float] = []
    all_lines: list[list[tuple[float, float]]] = []
    offset = 0
    for positions, colors in point_chunks:
        count = len(positions)
        chunk_projected = projected[offset:offset + count]
        visible_indices = [
            index
            for index, (x, y) in enumerate(chunk_projected)
            if np.isfinite(x) and np.isfinite(y) and abs(x) <= 1.0 and abs(y) <= 1.0
        ]
        all_points.extend(chunk_projected[index] for index in visible_indices)
        if colors is None:
            all_rgba.extend([point_color_default] * len(visible_indices))
        else:
            rgb = np.asarray(colors, dtype=np.uint8).reshape((-1, 3))
            all_rgba.extend(
                (
                    float(rgb[index, 0]) / 255.0,
                    float(rgb[index, 1]) / 255.0,
                    float(rgb[index, 2]) / 255.0,
                    point_color_default[3],
                )
                for index in visible_indices
            )
        all_sizes.extend([point_size] * len(visible_indices))
        offset += count
    for positions, indices in mesh_chunks:
        count = len(positions)
        vertices = projected[offset:offset + count]
        offset += count
        for triangle in indices[: (len(indices) // 3) * 3].reshape((-1, 3)):
            a, b, c = (int(value) for value in triangle)
            if min(a, b, c) < 0 or max(a, b, c) >= count:
                continue
            if not all(
                np.isfinite(vertices[index][0])
                and np.isfinite(vertices[index][1])
                and abs(vertices[index][0]) <= 1.0
                and abs(vertices[index][1]) <= 1.0
                for index in (a, b, c)
            ):
                continue
            all_lines.append([vertices[a], vertices[b], vertices[c], vertices[a]])
    return (
        all_points,
        all_rgba,
        all_sizes,
        all_lines,
        [mesh_color] * len(all_lines),
        [mesh_width] * len(all_lines),
        bool(point_chunks),
        True,
        source_bytes,
    )


def _composite_native_point_cloud_layers(base: Any, recipe: "SceneRecipe") -> tuple[Any, bool, dict[str, Any]]:
    layers = [layer for layer in recipe.layers if isinstance(layer, (PointCloudLayer, Tiles3DLayer))]
    if not layers:
        return base, False, {}
    try:
        import forge3d as f3d
        import numpy as np
    except Exception:
        return base, False, {}
    edl_requested = False
    edl_strength = 1.5
    edl_radius = 1.0
    for layer in layers:
        enabled, strength, radius = _edl_settings(getattr(layer, "metadata", None))
        if enabled:
            edl_requested = True
            edl_strength = strength
            edl_radius = radius
            break
    vector_render = getattr(f3d, "vector_render_oit_edl_py", None) if edl_requested else getattr(f3d, "vector_render_oit_py", None)
    if vector_render is None:
        return base, False, {}
    height, width = base.shape[:2]
    points_xy: list[tuple[float, float]] = []
    point_rgba: list[tuple[float, float, float, float]] = []
    point_size: list[float] = []
    polylines: list[list[tuple[float, float]]] = []
    polyline_rgba: list[tuple[float, float, float, float]] = []
    stroke_width: list[float] = []
    has_point_clouds = False
    has_tiles = False
    tiles3d_source_bytes = 0
    for layer in layers:
        if isinstance(layer, PointCloudLayer):
            payload = _pointcloud_payload_for_layer(layer, int(width), int(height))
            if payload is not None:
                layer_points, layer_rgba, layer_sizes = payload
                points_xy.extend(layer_points)
                point_rgba.extend(layer_rgba)
                point_size.extend(layer_sizes)
                has_point_clouds = True
        else:
            tiles_payload = _tiles3d_render_payload_for_layer(layer, int(width), int(height))
            if tiles_payload is None:
                continue
            (
                layer_points,
                layer_rgba,
                layer_sizes,
                layer_lines,
                layer_line_rgba,
                layer_widths,
                payload_has_points,
                payload_has_tiles,
                payload_source_bytes,
            ) = tiles_payload
            points_xy.extend(layer_points)
            point_rgba.extend(layer_rgba)
            point_size.extend(layer_sizes)
            polylines.extend(layer_lines)
            polyline_rgba.extend(layer_line_rgba)
            stroke_width.extend(layer_widths)
            has_point_clouds = has_point_clouds or payload_has_points
            has_tiles = has_tiles or payload_has_tiles
            tiles3d_source_bytes += int(payload_source_bytes)
    if not points_xy and not polylines:
        return base, False, {}
    render_kwargs = {
        "points_xy": points_xy or None,
        "point_rgba": point_rgba or None,
        "point_size": point_size or None,
        "polylines": polylines or None,
        "polyline_rgba": polyline_rgba or None,
        "stroke_width": stroke_width or None,
    }
    if edl_requested:
        render_kwargs["edl_strength"] = edl_strength
        render_kwargs["edl_radius_px"] = edl_radius
    linear_light = _uses_linear_compositing(recipe)
    if linear_light:
        render_kwargs["linear_light"] = True
    overlay = vector_render(int(width), int(height), **render_kwargs)
    metadata: dict[str, Any] = {}
    if has_point_clouds:
        metadata["point_cloud_backend"] = "native_oit_points"
    if has_tiles:
        metadata["tiles3d_backend"] = "native_oit_geometry"
        metadata["tiles3d_source_bytes"] = tiles3d_source_bytes
    if edl_requested:
        metadata["point_cloud_edl_backend"] = "weighted_oit_depth_edl"
    if linear_light:
        source = np.asarray(overlay)
        if source.shape != base.shape or source.dtype != np.float32:
            raise RuntimeError("linear native point-cloud compositor must return float32 RGBA")
        backdrop = display_working_layer(base)
        layer = to_linear_premultiplied(RgbaLayer(source, "linear", "straight"))
        rgba = display_result(over(layer, backdrop), base)
    else:
        rgba = _alpha_composite_rgba(base, overlay)
    return rgba, True, metadata


# Cap height of the packaged Noto Sans default, in em; used to centre a label's
# glyph block vertically on its solver box.
_LABEL_CAP_HEIGHT_EM = 0.714


def _label_pen_origin(
    accepted: Any,
    positioned: Sequence[Mapping[str, Any]],
    render_size: float,
    width: int,
    height: int,
) -> tuple[float, float]:
    """Pen origin that centres a label's glyph block on its solver box.

    The declutter solver reserves ``candidate.bounds``, a box centred on the
    candidate anchor. Glyph origins are relative to the pen (left end of the
    baseline), so drawing from the anchor itself would shift the text half a
    label right of the box the solver kept clear. Geometry-authority labels
    (curved and line) carry glyph origins already laid out around their
    anchor and are drawn from it unchanged.
    """
    candidate = getattr(accepted, "candidate", None)
    details = dict(getattr(candidate, "details", None) or {})
    bounds = getattr(candidate, "bounds", None) or getattr(accepted, "screen_bounds", None)
    if details.get("geometry_authority") or not bounds or len(bounds) < 4 or not positioned:
        return _render_label_anchor(accepted, width, height)
    xs: list[float] = []
    ys: list[float] = []
    try:
        for glyph in positioned:
            origin = glyph.get("origin") or (0.0, 0.0)
            advance = glyph.get("advance") or (0.0, 0.0)
            xs.extend((float(origin[0]), float(origin[0]) + float(advance[0])))
            ys.append(float(origin[1]))
    except (AttributeError, IndexError, TypeError, ValueError):
        # Malformed glyphs are reported by the compositor's own validation.
        return _render_label_anchor(accepted, width, height)
    if not all(math.isfinite(value) for value in (*xs, *ys)):
        return _render_label_anchor(accepted, width, height)
    centre_x, centre_y = _render_point_to_pixel(
        ((float(bounds[0]) + float(bounds[2])) * 0.5, (float(bounds[1]) + float(bounds[3])) * 0.5),
        width,
        height,
    )
    block_centre_x = (min(xs) + max(xs)) * 0.5 * render_size
    cap_height = _LABEL_CAP_HEIGHT_EM * render_size
    block_centre_y = ((min(ys) * render_size - cap_height) + max(ys) * render_size) * 0.5
    return centre_x - block_centre_x, centre_y - block_centre_y


def _chronos_label_plans(frame: Any) -> dict[str, Any]:
    from .label_plan import LabelPlan

    payload = json.loads(frame.to_json())
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in payload.get("labels") or []:
        if not isinstance(record, Mapping) or not record.get("visible"):
            continue
        label_payload = dict(record.get("payload") or {})
        typography = dict(label_payload.get("typography") or {})
        typography["chronos_alpha"] = float(record.get("alpha", 1.0))
        label_payload["typography"] = typography
        grouped.setdefault(str(record.get("layer_id") or ""), []).append(label_payload)
    return {
        layer_id: LabelPlan(accepted=accepted, rejected=[])
        for layer_id, accepted in grouped.items()
    }


def _fade_label_run(base: Any, opaque: Any, alpha: float, *, linear_light: bool = False) -> Any:
    """Composite a label run drawn at full opacity over ``base`` at ``alpha``.

    For a layer L over base B, ``over(alpha * L, B) == B + alpha * (over(L, B) - B)``,
    so the faded frame is one interpolation rounded once, rather than one
    8-bit rounding per overlapping glyph quad.
    """
    if linear_light:
        return fade_composited_srgb8(base, opaque, alpha)
    return _fade_label_run_legacy(base, opaque, alpha)


def _fade_label_run_legacy(base: Any, opaque: Any, alpha: float) -> Any:
    import numpy as np

    below = np.asarray(base, dtype=np.float64)
    above = np.asarray(opaque, dtype=np.float64)
    faded = np.rint(below + float(alpha) * (above - below))
    return np.ascontiguousarray(np.clip(faded, 0.0, 255.0).astype(np.uint8))


def _native_glyph_box(
    anchor: tuple[int, int], origin: Sequence[float], glyph: Mapping[str, Any],
    render_size: float, atlas_font_size: float,
) -> tuple[float, float, float, float]:
    scale = render_size / atlas_font_size
    x = float(anchor[0]) + float(origin[0]) * render_size + float(glyph["ox"]) * scale
    y = float(anchor[1]) + float(origin[1]) * render_size + float(glyph["oy"]) * scale
    return x, y, float(glyph["w"]) * scale, float(glyph["h"]) * scale


def _label_atlas_paths(layer: "LabelLayer") -> tuple[Path, Path, bool]:
    from .text_atlas import default_latin_atlas_paths

    atlas = _metadata_dict(layer.glyph_atlas)
    image_path = atlas.get("image_path")
    metrics_path = atlas.get("metrics_path") or atlas.get("source_path")
    if image_path and metrics_path and Path(str(image_path)).exists() and Path(str(metrics_path)).exists():
        return Path(str(image_path)), Path(str(metrics_path)), True
    return (*default_latin_atlas_paths(), False)


def _compiled_label_render_style(accepted, layer_id, width, height, default_size):
    typography = accepted.typography or {}
    fill = _render_color(typography.get("color") or typography.get("text_color"), (255, 255, 255, 255))
    halo = _render_color(
        typography.get("halo_color") or typography.get("text_halo_color"), (0, 0, 0, 190),
    )
    alpha = _render_number(typography.get("chronos_alpha"), 1.0)
    alpha = min(max(alpha if math.isfinite(alpha) else 1.0, 0.0), 1.0)
    halo_width = _render_number(
        typography.get("halo_width_px", typography.get("halo_width", typography.get("text_halo_width"))),
        1.0,
    )
    size = _render_number(
        typography.get("font_size", typography.get("size", typography.get("text_size"))),
        default_size,
    )
    positioned = tuple(accepted.positioned_glyphs or ())
    reason = None
    if not math.isfinite(size) or size <= 0.0:
        reason = "invalid_text_size"
    elif not math.isfinite(halo_width) or halo_width < 0.0:
        reason = "invalid_halo_width"
    elif not positioned:
        reason = "missing_positioned_glyphs"
    if reason:
        raise MapSceneTextLayoutError({
            "status": "diagnostic_block", "reason": reason,
            "layer": layer_id, "object_id": accepted.label_id,
        })
    origin = _label_pen_origin(accepted, positioned, size, width, height)
    return positioned, origin, size, fill, halo, halo_width, alpha


def _mapscene_native_label_batches(
    recipe: "SceneRecipe", plans: Mapping[str, Any], width: int, height: int, *,
    atlas_sources: Mapping[str, tuple[Path, Path, bool]] | None = None,
    atlas_data: Mapping[str, tuple[Any, Mapping[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Compile immutable accepted glyphs into upload-only native commands.

    This authoring step never renders, reads back a texture, or changes a plan.
    The ordinary compositor and the unified frame share this exact glyph stream.
    """
    from numpy import float32
    from .text_atlas import _load_atlas_image, load_atlas_metrics

    batches: list[dict[str, Any]] = []
    for layer in (item for item in recipe.layers if isinstance(item, LabelLayer)):
        layer_id = _layer_id(layer, "layer")
        plan = plans.get(layer_id)
        if plan is None or not plan.accepted:
            continue

        atlas_png, atlas_json, custom_atlas_bound = (
            atlas_sources[layer_id] if atlas_sources is not None else _label_atlas_paths(layer)
        )

        try:
            if atlas_data is None:
                metrics = load_atlas_metrics(atlas_json)
                atlas = _load_atlas_image(atlas_png, metrics)
            else:
                atlas, metrics = atlas_data[layer_id]
        except (OSError, ValueError) as error:
            raise MapSceneTextLayoutError({
                "status": "diagnostic_block", "reason": "invalid_text_atlas",
                "layer": layer_id, "object_id": None, "message": str(error),
            }) from error
        glyphs_by_id = metrics.get("glyphs_by_id")
        if not isinstance(glyphs_by_id, Mapping) or not glyphs_by_id:
            raise MapSceneTextLayoutError({
                "status": "diagnostic_block",
                "reason": "shaped_atlas_required",
                "layer": layer_id,
                "object_id": None,
                "required_metadata": "glyphs_by_id",
            })
        atlas_h, atlas_w = atlas.shape[:2]
        atlas_font_size = float(metrics.get("font_size", 1.0))
        if not math.isfinite(atlas_font_size) or atlas_font_size <= 0.0:
            raise MapSceneTextLayoutError({
                "status": "diagnostic_block",
                "reason": "invalid_atlas_font_size",
                "layer": layer_id,
                "object_id": None,
            })
        atlas_hashes = tuple(str(value).lower() for value in metrics.get("font_sha256", ()))
        if not atlas_hashes:
            raise MapSceneTextLayoutError({
                "status": "diagnostic_block",
                "reason": "missing_atlas_font_identity",
                "layer": layer_id,
                "object_id": None,
                "required_metadata": "font_sha256",
            })

        # (chronos_alpha, rect) in plan order; rects carry full-opacity colors.
        pending_text_rects: list[tuple[float, str, tuple[float, ...]]] = []
        for accepted in plan.accepted:
            typography = dict(getattr(accepted, "typography", None) or {})
            shaped_hashes = tuple(
                str(value).lower() for value in typography.get("font_sha256", ())
            )
            if shaped_hashes != atlas_hashes:
                raise MapSceneTextLayoutError({
                    "status": "diagnostic_block",
                    "reason": "atlas_font_mismatch",
                    "layer": layer_id,
                    "object_id": accepted.label_id,
                    "expected_sha256": list(shaped_hashes),
                    "atlas_sha256": list(atlas_hashes),
                })
            positioned, (anchor_x, anchor_y), render_size, fill, halo, halo_width, chronos_alpha = (
                _compiled_label_render_style(
                    accepted, layer_id, width, height, atlas_font_size if custom_atlas_bound else 12.0,
                )
            )
            if metrics["channels"] == 4:
                # The signed field encodes half the declared range on either
                # side of the outline. Coverage needs the halo and a pixel's
                # half diagonal, expressed on the same f32 bake scale.
                radius = halo_width if halo[3] else 0.0
                required_range = float(float32(2.0 * (radius + math.sqrt(0.5)) * atlas_font_size / render_size))
                if float(metrics["px_range"]) < required_range:
                    raise MapSceneTextLayoutError({
                        "status": "diagnostic_block",
                        "reason": "insufficient_atlas_range",
                        "layer": layer_id,
                        "object_id": accepted.label_id,
                        "px_range": metrics["px_range"],
                        "required_px_range": required_range,
                        "font_size": render_size,
                        "halo_width_px": radius,
                    })
            text_color, halo_color = _rgba01(fill), _rgba01(halo)
            atlas_scale = render_size / atlas_font_size
            for positioned_glyph in positioned:
                font_index = int(positioned_glyph["font_index"])
                glyph_id = int(positioned_glyph["glyph_id"])
                identity = f"{font_index}:{glyph_id}"
                glyph = glyphs_by_id.get(identity)
                if glyph is None:
                    raise MapSceneTextLayoutError({
                        "status": "diagnostic_block",
                        "reason": "missing_shaped_glyph",
                        "layer": layer_id,
                        "object_id": accepted.label_id,
                        "font_index": font_index,
                        "glyph_id": glyph_id,
                        "identity": identity,
                    })
                if not bool(positioned_glyph.get("has_outline", True)):
                    continue
                origin = positioned_glyph.get("origin")
                if not isinstance(origin, Sequence) or len(origin) < 2:
                    raise MapSceneTextLayoutError({
                        "status": "diagnostic_block",
                        "reason": "invalid_positioned_glyph",
                        "layer": layer_id,
                        "object_id": accepted.label_id,
                        "identity": identity,
                    })
                try:
                    glyph_x = float(glyph["x"])
                    glyph_y = float(glyph["y"])
                    glyph_w = float(glyph["w"])
                    glyph_h = float(glyph["h"])
                    x, y, w, h = _native_glyph_box(
                        (anchor_x, anchor_y), origin, glyph, render_size, atlas_font_size
                    )
                    rotation = float(positioned_glyph.get("rotation",0.0))
                    if rotation:
                        # The shader rotates around the rectangle centre. Move
                        # that centre so the glyph instead follows its baseline.
                        c,s = math.cos(rotation),math.sin(rotation)
                        ox = float(glyph["ox"])*atlas_scale+w*0.5
                        oy = float(glyph["oy"])*atlas_scale+h*0.5
                        pen_x = float(anchor_x)+float(origin[0])*render_size
                        pen_y = float(anchor_y)+float(origin[1])*render_size
                        x = pen_x+ox*c-oy*s-w*0.5
                        y = pen_y+ox*s+oy*c-h*0.5

                    u0 = glyph_x / float(atlas_w)
                    v0 = glyph_y / float(atlas_h)
                    u1 = (glyph_x + glyph_w) / float(atlas_w)
                    v1 = (glyph_y + glyph_h) / float(atlas_h)
                    halo_width_px = float(halo_width)
                    rect = (
                        x,
                        y,
                        w,
                        h,
                        u0,
                        v0,
                        u1,
                        v1,
                        *text_color,
                        *halo_color,
                        halo_width_px,
                    )
                    if rotation:
                        rect = (*rect, rotation)
                    invalid_rect = (
                        not all(math.isfinite(value) for value in rect)
                        or w <= 0.0
                        or h <= 0.0
                        or not (0.0 <= u0 < u1 <= 1.0)
                        or not (0.0 <= v0 < v1 <= 1.0)
                        or halo_width_px < 0.0
                    )
                except (TypeError, ValueError, KeyError):
                    invalid_rect = True
                    rect = ()
                if invalid_rect:
                    raise MapSceneTextLayoutError({
                        "status": "diagnostic_block",
                        "reason": "invalid_text_rect",
                        "layer": layer_id,
                        "object_id": accepted.label_id,
                        "identity": identity,
                    })
                pending_text_rects.append((chronos_alpha, accepted.label_id, rect))

        if not pending_text_rects:
            raise MapSceneTextLayoutError({
                "status": "diagnostic_block",
                "reason": "empty_positioned_render_stream",
                "layer": layer_id,
                "object_id": None,
            })
        for alpha, run in itertools.groupby(pending_text_rects, key=lambda item: item[0]):
            rects = []
            label_starts = []
            previous_label = None
            for _, label_id, rect in run:
                if label_id != previous_label:
                    label_starts.append(len(rects))
                    previous_label = label_id
                rects.append(rect)
            if alpha > 0.0:
                batches.append({
                    "layer": layer_id, "atlas": atlas,
                    "channels": int(metrics.get("channels", 1)),
                    "alpha": alpha, "rects": rects, "label_starts": label_starts,
                    "px_range": float(metrics.get("px_range", 8.0)),
                })
    return batches


def _composite_native_label_layers(
    base: Any, recipe: "SceneRecipe", plans: Mapping[str, Any], *,
    atlas_sources: Mapping[str, tuple[Path, Path, bool]] | None = None,
    scene_factory: Any | None = None,
    atlas_data: Mapping[str, tuple[Any, Mapping[str, Any]]] | None = None,
) -> tuple[Any, bool]:
    if not _needs_native_label_composite(recipe, plans):
        return base, False
    linear_light = _uses_linear_compositing(recipe)
    if linear_light:
        from ._native import get_native_symbol

        prepare_linear = get_native_symbol("_anamnesis_prepare_label_scene")
        if prepare_linear is None:
            raise MapSceneNativeUnavailable(diagnostic_block(
                layer="labels", reason="linear-light label compositor requires rebuilt native bindings",
                required_native="_anamnesis_prepare_label_scene(linear_light=True)",
            ))
    scene_cls = _native_scene_class()
    if scene_cls is None and not linear_light:
        return base, False
    import numpy as np

    height, width = base.shape[:2]
    composited = base if linear_light else np.ascontiguousarray(base, dtype=np.uint8)
    working = display_working_layer(base) if linear_light else None
    rendered_any = False
    required = ("set_raster_overlay", "set_native_text_atlas", "enable_native_text",
                "add_native_text_rect_uv_halo", "render_rgba")
    for batch in _mapscene_native_label_batches(recipe, plans, int(width), int(height),
                                               atlas_sources=atlas_sources, atlas_data=atlas_data):
        if linear_light:
            native_scene = prepare_linear(int(width), int(height), linear_light=True)
            if not hasattr(native_scene, "_render_rgba_linear"):
                raise MapSceneNativeUnavailable(diagnostic_block(
                    layer="labels", reason="linear-light label compositor requires float RGBA readback",
                    required_native="_LabelCompositor._render_rgba_linear",
                ))
        else:
            native_scene = (scene_cls(int(width), int(height)) if scene_factory is None else
                            scene_factory(scene_cls, int(width), int(height)))
        if not all(hasattr(native_scene, name) for name in required):
            break
        if hasattr(native_scene, "disable_terrain"):
            native_scene.disable_terrain()
        if working is None:
            native_scene.set_raster_overlay(composited, 1.0, None, None)
        native_scene.set_native_text_atlas(
            batch["atlas"], batch["channels"], 1.0, px_range=batch["px_range"],
        )
        native_scene.enable_native_text()
        label_starts = set(batch["label_starts"])
        for index, rect in enumerate(batch["rects"]):
            if index in label_starts and hasattr(native_scene, "begin_native_text_label"):
                native_scene.begin_native_text_label()
            native_scene.add_native_text_rect_uv_halo(*rect)
        rgba = np.asarray(native_scene._render_rgba_linear() if working is not None
                          else native_scene.render_rgba())
        if rgba.shape != (height, width, 4):
            raise RuntimeError("MapScene native text compositor returned an invalid RGBA image")
        if working is not None:
            if rgba.dtype != np.float32:
                raise RuntimeError("linear native text compositor must return float32 RGBA")
            source = to_linear_premultiplied(
                RgbaLayer(rgba, "linear", "premultiplied"), coverage=batch["alpha"],
            )
            working = over(source, working)
        else:
            opaque = np.ascontiguousarray(rgba.astype(np.uint8, copy=False))
            composited = opaque if batch["alpha"] >= 1.0 else _fade_label_run(composited, opaque, batch["alpha"])
        rendered_any = True
    if working is not None and rendered_any:
        composited = display_result(working, base)
    return composited, rendered_any


def _needs_native_vector_composite(recipe: "SceneRecipe") -> bool:
    from ._map_scene_materials import physical_vector
    return any(isinstance(layer, VectorOverlay) and not physical_vector(layer) and
               bool(layer.features or layer.path) for layer in recipe.layers)


def _needs_native_label_composite(recipe: "SceneRecipe", plans: Mapping[str, Any]) -> bool:
    return any(
        isinstance(layer, LabelLayer)
        and bool(plans.get(_layer_id(layer, "layer")))
        and bool(plans[_layer_id(layer, "layer")].accepted)
        for layer in recipe.layers
    )


def _building_scene_bounds(layers: Sequence["BuildingLayer"]) -> tuple[float, float, float, float] | None:
    xs: list[float] = []
    ys: list[float] = []
    for layer in layers:
        for feature in _render_building_features(layer):
            geometry = feature.get("geometry") if isinstance(feature.get("geometry"), Mapping) else {}
            for ring in _render_building_rings(geometry):
                for point in ring:
                    if isinstance(point, Sequence) and len(point) >= 2:
                        xs.append(float(point[0]))
                        ys.append(float(point[1]))
    if not xs or not ys:
        return None
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if min_x == max_x:
        max_x = min_x + 1.0
    if min_y == max_y:
        max_y = min_y + 1.0
    return (min_x, min_y, max_x, max_y)


def _building_point_to_scene(
    point: Sequence[Any],
    bounds: tuple[float, float, float, float],
    transform: Any = None,
    shape: Sequence[int] | None = None,
    registration: str | None = None,
) -> tuple[float, float]:
    if transform is not None and shape is not None:
        # The inverse affine gives raster row/column even for a rotated grid.
        column, row = ~transform * (float(point[0]), float(point[1]))
        if registration == "point":
            u = (column - 0.5) / max(float(shape[0]) - 1.0, 1.0)
            v = (row - 0.5) / max(float(shape[1]) - 1.0, 1.0)
        else:
            u = column / max(float(shape[0]), 1.0e-9)
            v = row / max(float(shape[1]), 1.0e-9)
        return (u * 1.7 - 0.85, v * 1.7 - 0.85)
    min_x, min_y, max_x, max_y = bounds
    x = (float(point[0]) - min_x) / max(max_x - min_x, 1.0e-9)
    y = (float(point[1]) - min_y) / max(max_y - min_y, 1.0e-9)
    return (x * 1.7 - 0.85, (1.0 - y) * 1.7 - 0.85)


def _append_roof_triangle(
    positions: list[list[float]],
    normals: list[list[float]],
    indices: list[list[int]],
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
) -> None:
    import numpy as np

    pa = np.asarray(a, dtype=np.float32)
    pb = np.asarray(b, dtype=np.float32)
    pc = np.asarray(c, dtype=np.float32)
    normal = np.cross(pb - pa, pc - pa)
    length = float(np.linalg.norm(normal))
    if length <= 1.0e-8:
        normal = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    else:
        normal = normal / length
        if normal[1] < 0.0:
            pa, pc = pc, pa
            normal = -normal
    start = len(positions)
    positions.extend([pa.tolist(), pb.tolist(), pc.tolist()])
    normals.extend([normal.tolist(), normal.tolist(), normal.tolist()])
    indices.append([start, start + 1, start + 2])


def _append_roof_geometry(
    positions: list[list[float]],
    normals: list[list[float]],
    indices: list[list[int]],
    footprint: Sequence[Sequence[float]],
    wall_height: float,
    roof_type: str,
    *,
    metric_scaled: bool = False,
) -> None:
    if roof_type == "flat" or len(footprint) < 3:
        return
    xs = [float(point[0]) for point in footprint]
    zs = [float(point[1]) for point in footprint]
    min_x, max_x = min(xs), max(xs)
    min_z, max_z = min(zs), max(zs)
    cx = (min_x + max_x) * 0.5
    cz = (min_z + max_z) * 0.5
    # A fixed scene-unit minimum put a 40 m gabled roof's ridge at ~589 units
    # on the metric path. Scale it with the walls there; keep the old minimum
    # only for synthetic scenes with no measured span.
    roof_h = wall_height * 0.25 if metric_scaled else max(0.05, wall_height * 0.25)
    y0 = wall_height
    y1 = wall_height + roof_h
    corners = [
        [min_x, y0, min_z],
        [max_x, y0, min_z],
        [max_x, y0, max_z],
        [min_x, y0, max_z],
    ]
    if roof_type == "pyramidal":
        apex = [cx, y1, cz]
        for left, right in zip(corners, [*corners[1:], corners[0]]):
            _append_roof_triangle(positions, normals, indices, left, right, apex)
    elif roof_type == "hipped":
        if (max_x - min_x) >= (max_z - min_z):
            ridge = [[min_x * 0.7 + max_x * 0.3, y1, cz], [min_x * 0.3 + max_x * 0.7, y1, cz]]
        else:
            ridge = [[cx, y1, min_z * 0.7 + max_z * 0.3], [cx, y1, min_z * 0.3 + max_z * 0.7]]
        _append_roof_triangle(positions, normals, indices, corners[0], corners[1], ridge[0])
        _append_roof_triangle(positions, normals, indices, corners[1], corners[2], ridge[1])
        _append_roof_triangle(positions, normals, indices, corners[2], corners[3], ridge[1])
        _append_roof_triangle(positions, normals, indices, corners[3], corners[0], ridge[0])
        _append_roof_triangle(positions, normals, indices, ridge[0], corners[1], ridge[1])
        _append_roof_triangle(positions, normals, indices, ridge[0], ridge[1], corners[3])
    elif roof_type == "gabled":
        if (max_x - min_x) >= (max_z - min_z):
            ridge = [[min_x, y1, cz], [max_x, y1, cz]]
            _append_roof_triangle(positions, normals, indices, corners[0], corners[1], ridge[1])
            _append_roof_triangle(positions, normals, indices, corners[0], ridge[1], ridge[0])
            _append_roof_triangle(positions, normals, indices, corners[3], ridge[0], ridge[1])
            _append_roof_triangle(positions, normals, indices, corners[3], ridge[1], corners[2])
            _append_roof_triangle(positions, normals, indices, corners[0], ridge[0], corners[3])
            _append_roof_triangle(positions, normals, indices, corners[1], corners[2], ridge[1])
        else:
            ridge = [[cx, y1, min_z], [cx, y1, max_z]]
            _append_roof_triangle(positions, normals, indices, corners[0], ridge[0], ridge[1])
            _append_roof_triangle(positions, normals, indices, corners[0], ridge[1], corners[3])
            _append_roof_triangle(positions, normals, indices, corners[1], corners[2], ridge[1])
            _append_roof_triangle(positions, normals, indices, corners[1], ridge[1], ridge[0])
            _append_roof_triangle(positions, normals, indices, corners[0], corners[1], ridge[0])
            _append_roof_triangle(positions, normals, indices, corners[3], ridge[1], corners[2])


def _terrain_grid_frame(
    terrain: "TerrainSource",
) -> tuple[tuple[float, ...] | None, str | None, float | None, Any, tuple[int, int] | None]:
    """Resolve bounds, CRS, metric span and grid geometry once, in metres.

    Explicit metadata wins; otherwise spacing metadata or the full file-backed
    affine supplies the span. Projected CRS units are converted to metres, and
    the affine is returned so footprints can be placed with its inverse.
    """
    metadata = _metadata_dict(terrain.metadata)
    raw_bounds = metadata.get("bounds")
    bounds = (
        tuple(float(value) for value in raw_bounds)
        if isinstance(raw_bounds, Sequence)
        and not isinstance(raw_bounds, (str, bytes))
        and len(raw_bounds) == 4
        else None
    )
    crs = str(metadata.get("target_crs") or metadata.get("crs") or terrain.crs or "") or None
    raw_span = metadata.get("terrain_span")
    try:
        span = float(raw_span) if raw_span is not None else None
    except (TypeError, ValueError):
        span = None
    if span is not None and (not math.isfinite(span) or span <= 0.0):
        span = None
    explicit_span = span is not None

    missing_width = metadata.get("width") is None and metadata.get("cols") is None
    missing_height = metadata.get("height") is None and metadata.get("rows") is None
    width_value = metadata.get("width") if metadata.get("width") is not None else metadata.get("cols")
    height_value = metadata.get("height") if metadata.get("height") is not None else metadata.get("rows")
    width = 1.0 if missing_width else float(width_value)
    height = 1.0 if missing_height else float(height_value)
    array_shape = getattr(terrain.data, "shape", None)
    if array_shape is not None and len(array_shape) >= 2:
        if missing_width:
            width = float(array_shape[1])
        if missing_height:
            height = float(array_shape[0])
    transform = None
    shape: tuple[int, int] | None = None
    # Resolve each missing dimension independently. Explicit metadata,
    # including its affine, wins; the file header only fills absent axes.
    grid = _terrain_alignment_grid(
        terrain, target_crs=crs, fallback_shape=(int(height), int(width))
    )
    path_grid = None
    if terrain.path and (missing_width or missing_height):
        path_grid = _raster_grid_from_path(Path(str(terrain.path)), target_crs=crs)
        if path_grid is not None:
            if grid is None:
                grid = dict(path_grid)
            else:
                grid = dict(grid)
            grid["width"] = int(path_grid["width"] if missing_width else width)
            grid["height"] = int(path_grid["height"] if missing_height else height)
    if grid is not None:
        if crs is None:
            crs = str(grid.get("crs") or "") or None
        width, height = float(grid["width"]), float(grid["height"])
        shape = (int(width), int(height))
        transform = _usable_affine(grid["transform"])
        if transform is None and path_grid is not None:
            transform = _usable_affine(path_grid["transform"])

    if transform is not None:
        # Affine columns are (a, d) and rows are (b, e).
        span_x = width * math.hypot(float(transform.a), float(transform.d))
        span_y = height * math.hypot(float(transform.b), float(transform.e))
        if bounds is None:
            corners = [
                transform * (0.0, 0.0), transform * (width, 0.0),
                transform * (0.0, height), transform * (width, height),
            ]
            bounds = (
                min(point[0] for point in corners), min(point[1] for point in corners),
                max(point[0] for point in corners), max(point[1] for point in corners),
            )
        if span is None:
            span = max(span_x, span_y)
    elif span is None and (resolution := _metadata_resolution(
        metadata, fallback_shape=(int(height), int(width))
    )) is not None:
        span = max(width * resolution[0], height * resolution[1])

    if span is not None and not explicit_span and crs:
        try:
            try:
                from .gis import _crs_metadata

                crs_info = _crs_metadata(crs)
                kind = str(crs_info.get("kind") or "")
                factor = float(crs_info.get("linear_unit_to_meters") or 1.0)
            except Exception:
                # Native CRS metadata covers the engine's own projection set;
                # a full Rasterio install covers the remaining PROJ database.
                import rasterio

                raster_crs = rasterio.crs.CRS.from_user_input(crs)
                kind = "projected" if raster_crs.is_projected else "geographic" if raster_crs.is_geographic else ""
                factor = float(raster_crs.linear_units_factor[1]) if kind == "projected" else 1.0
            if kind == "projected":
                span *= factor
            elif kind == "geographic":
                from pyproj import Geod

                geod = Geod(ellps="WGS84")
                if transform is not None:
                    # Measure along the raster edges, not the axis-aligned bbox:
                    # a rotated degree grid's diagonal overstates its span.
                    origin = transform * (0.0, 0.0)
                    col_end = transform * (width, 0.0)
                    row_end = transform * (0.0, height)
                    _, _, span_x = geod.inv(origin[0], origin[1], col_end[0], col_end[1])
                    _, _, span_y = geod.inv(origin[0], origin[1], row_end[0], row_end[1])
                elif bounds is not None:
                    west, south, east, north = bounds
                    _, _, span_x = geod.inv(west, south, east, south)
                    _, _, span_y = geod.inv(west, south, west, north)
                else:
                    span_x = span_y = 0.0
                if not all(math.isfinite(value) and value >= 0.0 for value in (span_x, span_y)):
                    raise ValueError("terrain span conversion produced a nonfinite geodesic edge")
                span = max(span_x, span_y)
            if not math.isfinite(span) or span <= 0.0:
                raise ValueError("terrain span conversion produced a nonfinite or nonpositive value")
        except Exception as error:
            raise MapSceneNativeUnavailable(
                diagnostic_block(
                    layer="terrain",
                    reason=f"could not convert terrain span to metres: {error}",
                    required_native="rasterio/pyproj CRS transform",
                )
            ) from error
    if span is not None:
        if not math.isfinite(span) or span <= 0.0:
            span = None
        else:
            # Renderer, buildings and preset cameras must share one scale.
            span = max(1.0, span)
    return bounds, crs, span, transform, shape


def _terrain_frame(terrain: "TerrainSource") -> tuple[tuple[float, ...] | None, str | None, float | None]:
    """Bounds, CRS and metric span — the three-value view used by most callers."""
    bounds, crs, span, _transform, _shape = _terrain_grid_frame(terrain)
    return bounds, crs, span


def _uses_layout_bounds(recipe: "SceneRecipe") -> bool:
    terrain = recipe.terrain
    metadata = _metadata_dict(terrain.metadata)
    return (
        not terrain.path
        and metadata.get("bounds") is not None
        and not any(metadata.get(key) is not None for key in (
            "terrain_span", "transform", "geotransform", "resolution", "pixel_size",
            "spacing", "resolution_x", "resolution_y",
        ))
        # Bounds alone locate the layout without setting the render scale.
        # CRS-declared footprints also use the bounds as a world frame.
        and not any(
            isinstance(layer, BuildingLayer) and _building_layer_crs(layer) is not None
            for layer in recipe.layers
        )
    )


def _terrain_render_span_and_clip(recipe: "SceneRecipe") -> tuple[float, tuple[float, float]]:
    """The renderer's terrain span and clip, from the same frame as buildings.

    A measured country span must not become 256 grid cells with a 6 km far
    clip while the camera sits 24 km away.
    """
    _bounds, _crs, metric_span = _terrain_frame(recipe.terrain)
    # Bounds attached to an unregistered layout still locate furniture and
    # vectors. They do not rescale the original sample-space render camera.
    if _uses_layout_bounds(recipe) or metric_span is None:
        metric_span = _terrain_scene_diagonal(recipe.terrain)
    span = max(1.0, metric_span)
    return span, (0.1, max(6000.0, span * 1.5))


def _building_terrain_scale(recipe: "SceneRecipe") -> tuple[tuple[float, ...] | None, float | None]:
    """Backward-compatible view of the terrain frame used by building helpers."""
    bounds, _crs, span = _terrain_frame(recipe.terrain)
    return bounds, span


def _building_layer_crs(layer: "BuildingLayer") -> str | None:
    """The CRS of a layer's footprints; GeoJSON is WGS84 unless declared otherwise."""
    metadata = _metadata_dict(layer.metadata)
    source = layer.source if isinstance(layer.source, Mapping) else {}
    for key in ("source_crs", "crs", "crs_epsg"):
        value = source.get(key) or metadata.get(key)
        if value is not None and str(value) != "":
            return str(value)
    fmt = str(source.get("source_format") or metadata.get("source_format") or "").lower()
    # GeoJSON is WGS84 by contract — both public forms: source=path and
    # source={"path": path}. No source_format is required.
    plain_path = layer.source if isinstance(layer.source, str) else str(source.get("path") or "")
    if fmt == "geojson" or plain_path.lower().endswith((".geojson", ".json")):
        return "EPSG:4326"
    return None


def _building_points_in_terrain_crs(
    points: Sequence[Sequence[Any]], source_crs: str | None, terrain_crs: str | None,
    layer_id: str,
) -> list[tuple[float, float]]:
    out = [(float(point[0]), float(point[1])) for point in points]
    if not all(math.isfinite(value) for point in out for value in point):
        raise MapSceneNativeUnavailable(
            diagnostic_block(
                layer=layer_id,
                reason="building footprint contains nonfinite coordinates",
                required_native="finite footprint coordinates",
            )
        )
    if source_crs is None or terrain_crs is None or source_crs == terrain_crs:
        return out
    try:
        from pyproj import Transformer

        transform = Transformer.from_crs(source_crs, terrain_crs, always_xy=True)
        projected = [tuple(transform.transform(x, y)) for x, y in out]  # type: ignore[misc]
        if not all(math.isfinite(value) for point in projected for value in point):
            raise MapSceneNativeUnavailable(
                diagnostic_block(
                    layer=layer_id,
                    reason=f"CRS transform from {source_crs} to {terrain_crs} produced nonfinite coordinates",
                    required_native="pyproj CRS transform",
                )
            )
        return projected
    except Exception as error:
        raise MapSceneNativeUnavailable(
            diagnostic_block(
                layer=layer_id,
                reason=f"cannot transform building footprints from {source_crs} to {terrain_crs}: {error}",
                required_native="pyproj CRS transform",
            )
        ) from error


def _native_building_mesh_batches_for_layers(
    layers: Sequence["BuildingLayer"],
    terrain_bounds: Sequence[float] | None = None,
    metric_span: float | None = None,
    terrain_crs: str | None = None,
    terrain_transform: Any = None,
    terrain_shape: Sequence[int] | None = None,
    terrain_registration: str | None = None,
    *,
    point_to_scene: Any = None,
    material_point_to_scene: Any = None,
    wall_height_scale: float | None = None,
) -> list[dict[str, Any]] | None:
    # CRS-tagged footprints use the terrain frame. Unreferenced inline
    # geometry keeps its established layer-relative size and placement.
    anchored_bounds = (
        tuple(float(value) for value in terrain_bounds)
        if terrain_bounds is not None and len(terrain_bounds) == 4
        else None
    )
    layers_with_crs = [(layer, _building_layer_crs(layer)) for layer in layers]
    fallback_bounds = _building_scene_bounds(
        layers if anchored_bounds is None else
        [layer for layer, crs in layers_with_crs if crs is None]
    )
    try:
        import numpy as np
        from .geometry import extrude_polygon
    except Exception:
        return None

    batches: list[dict[str, Any]] = []
    feature_counter = 0
    for layer, source_crs in layers_with_crs:
        anchored = source_crs is not None or point_to_scene is not None
        bounds = anchored_bounds if anchored and anchored_bounds is not None else fallback_bounds
        if bounds is None:
            continue
        layer_span = metric_span if anchored else None
        units_per_extent = (
            1.7 / layer_span if layer_span is not None and layer_span > 0.0 else 1.0 / 45.0
        )
        frame = (terrain_transform, terrain_shape, terrain_registration)
        if not anchored:
            frame = (None, None, None)
        for feature in _render_building_features(layer):
            feature_counter += 1
            geometry = feature.get("geometry") if isinstance(feature.get("geometry"), Mapping) else {}
            properties = _render_building_properties(feature)
            if not properties and isinstance(feature.get("properties"), Mapping):
                properties = feature["properties"]  # type: ignore[assignment]
            fill = _render_building_fill_color(properties)
            color = (fill[0] / 255.0, fill[1] / 255.0, fill[2] / 255.0, fill[3] / 255.0)
            if isinstance(properties.get("forge3d:material"), Mapping):
                from .terrain_materials import _linear
                # C01 declares palette/albedo colours as sRGB bytes. Native
                # lighting multiplies linear surface factors; legacy palettes
                # retain their established interpretation.
                color = (*tuple(float(value) for value in _linear(np.asarray(fill[:3]) / 255.0)), fill[3] / 255.0)
            height_metres = _render_building_height(properties)
            scaled_height = height_metres * units_per_extent
            # Synthetic scenes have no measured span: keep the old city-scale
            # minimum so a 2 m building does not collapse to 0.044 units.
            wall_height = (
                height_metres * wall_height_scale
                if wall_height_scale is not None
                else max(1e-5, scaled_height)
                if layer_span is not None
                else max(0.08, min(1.4, scaled_height))
            )
            roof_type = _render_building_roof_type(properties)
            feature_id = str(
                feature.get("id")
                or properties.get("id")
                or properties.get("source_id")
                or f"{getattr(layer, 'layer_id', 'buildings')}-{feature_counter}"
            )
            all_positions: list[list[float]] = []
            all_normals: list[list[float]] = []
            all_indices: list[list[int]] = []
            for ring in _render_building_rings(geometry):
                if len(ring) < 3:
                    continue
                in_terrain_crs = _building_points_in_terrain_crs(
                    ring, source_crs, terrain_crs, str(layer.layer_id)
                )
                projector = (material_point_to_scene if material_point_to_scene is not None and
                             isinstance(properties.get("forge3d:material"), Mapping) else point_to_scene)
                footprint = [
                    (projector(point) if projector is not None else
                     _building_point_to_scene(point, bounds, *frame))
                    for point in in_terrain_crs
                ]
                if len(footprint) >= 2 and footprint[0] == footprint[-1]:
                    footprint = footprint[:-1]
                if len(footprint) < 3:
                    continue
                try:
                    mesh = extrude_polygon(np.asarray(footprint, dtype=np.float32), wall_height)
                except Exception:
                    continue
                offset = len(all_positions)
                all_positions.extend(np.asarray(mesh.positions, dtype=np.float32).tolist())
                normals = np.asarray(mesh.normals, dtype=np.float32)
                if normals.shape[:1] != (mesh.positions.shape[0],):
                    normals = np.zeros_like(mesh.positions, dtype=np.float32)
                    normals[:, 1] = 1.0
                all_normals.extend(normals.tolist())
                all_indices.extend((np.asarray(mesh.indices, dtype=np.uint32).reshape(-1, 3) + offset).astype(int).tolist())
                _append_roof_geometry(
                    all_positions, all_normals, all_indices, footprint, wall_height, roof_type,
                    metric_scaled=layer_span is not None,
                )
            if all_positions and all_indices:
                batches.append(
                    {
                        "feature_id": feature_id,
                        "roof_type": roof_type,
                        "wall_height": float(wall_height),
                        "positions": np.ascontiguousarray(all_positions, dtype=np.float32),
                        "indices": np.ascontiguousarray(all_indices, dtype=np.uint32),
                        "normals": np.ascontiguousarray(all_normals, dtype=np.float32),
                        "color": color,
                        "physical_color": isinstance(properties.get("forge3d:material"), Mapping),
                        "protected_rgba": (properties["forge3d:material"]["rgba"]
                            if isinstance(properties.get("forge3d:material"), Mapping) and
                            properties["forge3d:material"].get("presentation") == "protected" else None),
                    }
                )

    return batches or None


def _terrain_scatter_building_batches_for_recipe(
    recipe: "SceneRecipe",
    heightmap: Any, *, shared_frame: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    building_layers = [layer for layer in recipe.layers if isinstance(layer, BuildingLayer)]
    if not building_layers:
        return None
    terrain_bounds, terrain_crs, metric_span, terrain_transform, terrain_shape = _terrain_grid_frame(recipe.terrain)
    if terrain_bounds is None and metric_span is None:
        # A synthetic DEM has a CRS label but no geospatial frame; its
        # footprint coordinates are already scene units, not degrees.
        terrain_crs = None

    try:
        import numpy as np
        from .geometry import MeshBuffers
        from .terrain_scatter import (
            TerrainContactSettings,
            TerrainMeshBlendSettings,
            TerrainScatterBatch,
            TerrainScatterLevel,
            TerrainScatterSource,
            make_transform_row_major,
        )
    except Exception:
        return None

    arr = np.asarray(heightmap, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return None
    terrain_width = float(max(arr.shape))
    settings = _metadata_dict(recipe.lighting.settings)
    z_scale = float(settings.get("exaggeration") or 1.0)
    source = TerrainScatterSource(arr, z_scale=z_scale, terrain_width=terrain_width)
    scene_to_contract = terrain_width / 1.7
    # CRS-tagged buildings share the terrain sample-centre frame. The legacy
    # screen compositor's independent building-bounds normalization would make
    # a single footprint fill the entire map and scale its height with the DEM.
    coordinate_space = "legacy_building_bounds"
    point_to_scene = None
    material_point_to_scene = None
    height_scale = None
    crs = terrain_crs or recipe.target_crs or recipe.terrain.crs
    grid = _terrain_alignment_grid(recipe.terrain, target_crs=crs, fallback_shape=arr.shape)
    terrain_registration = grid["registration"] if grid is not None else None
    declared = [_metadata_dict(layer.metadata).get("crs") for layer in building_layers]
    if any(declared):
        if crs is None or not all(declared):
            raise ValueError("georeferenced buildings require a terrain CRS and a CRS on every declared layer")
        if grid is not None:
            from .alignment import _affine_from_metadata
            inverse = ~_affine_from_metadata(grid["transform"])
            def point_to_scene(point):
                col, row = inverse * (float(point[0]), float(point[1]))
                return ((col - .5) / max(arr.shape[1]-1, 1) * 1.7 - .85,
                        (row - .5) / max(arr.shape[0]-1, 1) * 1.7 - .85)
            def material_point_to_scene(point):
                col, row = inverse * (float(point[0]), float(point[1]))
                return (col / arr.shape[1] * 1.7 - .85,
                        row / arr.shape[0] * 1.7 - .85)
        else:
            bounds = terrain_bounds
            if bounds is None:
                raise ValueError("georeferenced buildings require the prepared terrain grid or bounds")
            def point_to_scene(point):
                return _building_point_to_scene(point, bounds, terrain_transform, terrain_shape, terrain_registration)
        height_scale = z_scale / scene_to_contract
        coordinate_space = "terrain_crs"
    batches = _native_building_mesh_batches_for_layers(
        building_layers, terrain_bounds, metric_span, terrain_crs,
        terrain_transform, terrain_shape, terrain_registration,
        point_to_scene=point_to_scene, material_point_to_scene=material_point_to_scene,
        wall_height_scale=height_scale,
    )
    if not batches:
        return None
    scatter_batches: list[dict[str, Any]] = []
    batch_ids: dict[str, int] = {}
    protected_swatches: dict[str, list[int]] = {}
    roof_types: dict[str, str] = {}
    contact_distance = max(0.25, terrain_width * 0.015)

    for batch in batches:
        positions = np.asarray(batch["positions"], dtype=np.float32)
        indices = np.asarray(batch["indices"], dtype=np.uint32).reshape(-1, 3)
        normals = np.asarray(batch["normals"], dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] == 0:
            continue
        contract = np.empty_like(positions, dtype=np.float32)
        contract[:, 0] = (positions[:, 0] + 0.85) * scene_to_contract
        contract[:, 1] = positions[:, 1] * scene_to_contract
        contract[:, 2] = (positions[:, 2] + 0.85) * scene_to_contract
        center_x = float((np.min(contract[:, 0]) + np.max(contract[:, 0])) * 0.5)
        center_z = float((np.min(contract[:, 2]) + np.max(contract[:, 2])) * 0.5)
        local = contract.copy()
        local[:, 0] -= center_x
        local[:, 2] -= center_z
        if shared_frame:
            # Native packing maps the Y-up local mesh into terrain Z-up.
            # Retain the shared frame's winding under that axis reflection.
            indices = indices[:, [0, 2, 1]]
        row, col = source.contract_to_pixel(center_x, center_z)
        if batch.get("physical_color"):
            # Match the native height texture's pixel-area/GL bilinear sample.
            row = center_z / terrain_width * arr.shape[0] - .5
            col = center_x / terrain_width * arr.shape[1] - .5
        base_y = source.sample_scaled_height(row, col)
        if batch.get("physical_color"):
            # The native scatter packer maps the translation from its Y-up
            # placement contract, but local mesh axes are already world Z-up.
            # Its uniform scale handles XY; authored heights are metres and
            # must not receive that scale again. Keep legacy batches intact.
            scale_xy = max(1.0, metric_span if metric_span is not None else _terrain_scene_diagonal(recipe.terrain)) / terrain_width
            local = local[:, [0, 2, 1]]
            local[:, 2] /= scale_xy
            normals = normals[:, [0, 2, 1]].copy()
            normals[:, 2] *= scale_xy
            lengths = np.linalg.norm(normals, axis=1, keepdims=True)
            np.divide(normals, lengths, out=normals, where=lengths > 0)
            indices = indices[:, [0, 2, 1]]
        mesh = MeshBuffers(
            positions=np.ascontiguousarray(local, dtype=np.float32),
            normals=np.ascontiguousarray(normals, dtype=np.float32),
            uvs=np.empty((0, 2), dtype=np.float32),
            indices=np.ascontiguousarray(indices, dtype=np.uint32),
        )
        scatter = TerrainScatterBatch(
            name=f"building:{batch['feature_id']}",
            color=tuple(float(value) for value in batch["color"]),
            transforms=np.asarray(
                [make_transform_row_major((center_x, base_y, center_z))],
                dtype=np.float32,
            ),
            terrain_blend=TerrainMeshBlendSettings(enabled=False),
            terrain_contact=TerrainContactSettings(
                enabled=True,
                distance=contact_distance,
                strength=0.24,
                vertical_weight=0.85,
            ),
            levels=[TerrainScatterLevel(mesh=mesh)],
        )
        feature_id = str(batch["feature_id"])
        batch_ids[feature_id] = len(scatter_batches)
        if batch.get("protected_rgba") is not None:
            protected_swatches[str(len(scatter_batches) + 1)] = list(batch["protected_rgba"])
        roof_types[feature_id] = str(batch["roof_type"])
        native_batch = scatter.to_native_dict()
        native_batch["surface_depth"] = True
        if batch.get("physical_color"):
            native_batch["physical_color"] = True
        scatter_batches.append(native_batch)

    if not scatter_batches:
        return None
    return scatter_batches, {
        "building_backend": "terrain_scatter_instanced_mesh",
        "building_batch_count": len(scatter_batches),
        "building_batch_ids": batch_ids,
        "building_roof_types": roof_types,
        "building_shadow_model": "terrain_csm_mesh_cast_receive",
        "building_coordinate_space": coordinate_space,
        **({"building_protected_swatches": protected_swatches} if protected_swatches else {}),
    }


def _native_building_mesh_for_layers(
    layers: Sequence["BuildingLayer"],
) -> tuple[Any, Any, Any, tuple[float, float, float, float]] | None:
    batches = _native_building_mesh_batches_for_layers(layers)
    if not batches:
        return None

    import numpy as np

    all_positions: list[Any] = []
    all_normals: list[Any] = []
    all_indices: list[Any] = []
    color = tuple(float(value) for value in batches[-1]["color"])
    for batch in batches:
        offset = sum(len(np.asarray(item)) for item in all_positions)
        positions = np.asarray(batch["positions"], dtype=np.float32)
        all_positions.append(positions)
        all_normals.append(np.asarray(batch["normals"], dtype=np.float32))
        all_indices.append(np.asarray(batch["indices"], dtype=np.uint32) + offset)
    return (
        np.ascontiguousarray(np.vstack(all_positions), dtype=np.float32),
        np.ascontiguousarray(np.vstack(all_indices), dtype=np.uint32),
        np.ascontiguousarray(np.vstack(all_normals), dtype=np.float32),
        color,  # type: ignore[return-value]
    )


def _native_building_projected_shadow_mesh(
    batches: Sequence[Mapping[str, Any]],
    light_dir: Sequence[float] | None,
) -> tuple[Any, Any, Any] | None:
    try:
        import numpy as np
    except Exception:
        return None
    light_values = list(light_dir or (0.3, 0.7, 0.2))
    while len(light_values) < 3:
        light_values.append(0.0)
    lx, ly, lz = (float(light_values[0]), float(light_values[1]), float(light_values[2]))
    y_denom = max(abs(ly), 0.25)
    positions_out: list[list[float]] = []
    normals_out: list[list[float]] = []
    indices_out: list[list[int]] = []
    for batch in batches:
        positions = np.asarray(batch.get("positions"), dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] == 0:
            continue
        min_x = float(np.min(positions[:, 0]))
        max_x = float(np.max(positions[:, 0]))
        min_z = float(np.min(positions[:, 2]))
        max_z = float(np.max(positions[:, 2]))
        max_y = max(0.0, float(np.max(positions[:, 1])))
        if max_x <= min_x or max_z <= min_z or max_y <= 0.0:
            continue
        shift_x = float(np.clip((lx / y_denom) * max_y * 0.55, -0.55, 0.55))
        shift_z = float(np.clip((lz / y_denom) * max_y * 0.55, -0.55, 0.55))
        shadow_min_x = min(min_x, min_x + shift_x)
        shadow_max_x = max(max_x, max_x + shift_x)
        shadow_min_z = min(min_z, min_z + shift_z)
        shadow_max_z = max(max_z, max_z + shift_z)
        y = 0.012
        quad = [
            [shadow_min_x, y, shadow_min_z],
            [shadow_max_x, y, shadow_min_z],
            [shadow_max_x, y, shadow_max_z],
            [shadow_min_x, y, shadow_max_z],
        ]
        offset = len(positions_out)
        positions_out.extend(quad)
        normals_out.extend([[0.0, 1.0, 0.0]] * 4)
        indices_out.extend([[offset, offset + 1, offset + 2], [offset, offset + 2, offset + 3]])
    if not positions_out:
        return None
    return (
        np.ascontiguousarray(positions_out, dtype=np.float32),
        np.ascontiguousarray(indices_out, dtype=np.uint32),
        np.ascontiguousarray(normals_out, dtype=np.float32),
    )


def _composite_native_building_layers(base: Any, recipe: "SceneRecipe") -> tuple[Any, bool, dict[str, Any]]:
    building_layers = [layer for layer in recipe.layers if isinstance(layer, BuildingLayer)]
    if not building_layers:
        return base, False, {}
    scene_cls = _native_scene_class()
    if scene_cls is None:
        return base, False, {}
    terrain_bounds, terrain_crs, metric_span, terrain_transform, terrain_shape = _terrain_grid_frame(recipe.terrain)
    if terrain_bounds is None and metric_span is None:
        # A synthetic DEM has a CRS label but no geospatial frame; its
        # footprint coordinates are already scene units, not degrees.
        terrain_crs = None
    grid = _terrain_alignment_grid(recipe.terrain, target_crs=terrain_crs, fallback_shape=base.shape)
    terrain_registration = grid["registration"] if grid is not None else None
    batches = _native_building_mesh_batches_for_layers(
        building_layers, terrain_bounds, metric_span, terrain_crs,
        terrain_transform, terrain_shape, terrain_registration,
    )
    if not batches:
        return base, False, {}

    import numpy as np

    height, width = base.shape[:2]
    native_scene = scene_cls(int(width), int(height))
    required = ("add_instanced_mesh", "render_rgba")
    if not all(hasattr(native_scene, name) for name in required):
        return base, False, {}
    if hasattr(native_scene, "disable_terrain"):
        native_scene.disable_terrain()
    if hasattr(native_scene, "set_camera_look_at"):
        _apply_native_camera(native_scene, recipe.camera, distance_override=3.2, target_override=(0.0, 0.35, 0.0))
    transforms = np.eye(4, dtype=np.float32).reshape(1, 16)
    light_dir = recipe.lighting.sun_direction or (0.3, 0.7, 0.2)
    batch_ids: dict[str, int] = {}
    roof_types: dict[str, str] = {}
    for batch in batches:
        batch_index = native_scene.add_instanced_mesh(
            batch["positions"],
            batch["indices"],
            transforms,
            normals=batch["normals"],
            color=tuple(float(value) for value in batch["color"]),
            light_dir=tuple(float(value) for value in light_dir),
            light_intensity=float(recipe.lighting.intensity),
        )
        feature_id = str(batch["feature_id"])
        batch_ids[feature_id] = int(batch_index)
        roof_types[feature_id] = str(batch["roof_type"])
    mesh_rgba = np.asarray(native_scene.render_rgba())
    if mesh_rgba.ndim != 3 or mesh_rgba.shape[2] != 4:
        raise RuntimeError("MapScene native building compositor returned an invalid RGBA image")

    working = display_working_layer(base) if _uses_linear_compositing(recipe) else None
    out = working.data.copy() if working is not None else np.ascontiguousarray(base, dtype=np.uint8).copy()
    shadow_mesh = _native_building_projected_shadow_mesh(batches, light_dir)
    if shadow_mesh is not None:
        shadow_positions, shadow_indices, shadow_normals = shadow_mesh
        shadow_scene = scene_cls(int(width), int(height))
        if hasattr(shadow_scene, "disable_terrain"):
            shadow_scene.disable_terrain()
        if hasattr(shadow_scene, "set_camera_look_at"):
            _apply_native_camera(shadow_scene, recipe.camera, distance_override=3.2, target_override=(0.0, 0.35, 0.0))
        shadow_scene.add_instanced_mesh(
            shadow_positions,
            shadow_indices,
            transforms,
            normals=shadow_normals,
            color=(1.0, 1.0, 1.0, 1.0),
            light_dir=(0.0, -1.0, 0.0),
            light_intensity=1.0,
        )
        shadow_rgba = np.asarray(shadow_scene.render_rgba())
        if shadow_rgba.ndim == 3 and shadow_rgba.shape[2] == 4:
            shadow_rgb_max = np.max(shadow_rgba[..., :3].astype(np.float32), axis=2)
            shadow_mask = np.where(shadow_rgb_max > 8.0, shadow_rgb_max / 255.0, 0.0).clip(0.0, 1.0)
            if np.any(shadow_mask > 0.01):
                transmittance = 1.0 - 0.34 * shadow_mask[..., None]
                if working is not None:
                    out[..., :3] *= transmittance
                else:
                    rgb = out[..., :3].astype(np.float32)
                    rgb *= transmittance
                    out[..., :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)

    mesh_rgb = mesh_rgba[..., :3].astype(np.uint8, copy=False)
    mesh_mask = np.any(mesh_rgb > 8, axis=2)
    if np.any(mesh_mask):
        mesh_pixels = mesh_rgba[mesh_mask].astype(np.uint8)
        mesh_pixels[:, 3] = 255
        out[mesh_mask] = display_working_layer(mesh_pixels).data if working is not None else mesh_pixels
    metadata = {
        "building_backend": "native_instanced_mesh",
        "building_batch_count": len(batches),
        "building_batch_ids": batch_ids,
        "building_roof_types": roof_types,
        "building_shadow_model": "projected_native_shadow_mesh",
    }
    if working is not None:
        out = display_result(RgbaLayer(out, "linear", "premultiplied"), base)
    return out, True, metadata


def _building_textured_material_intents(layer: "BuildingLayer") -> list[dict[str, Any]]:
    metadata = _metadata_dict(layer.metadata)
    intents = metadata.get("textured_materials")
    if intents is None:
        single = metadata.get("textured_material") or metadata.get("texture_material")
        intents = [single] if isinstance(single, Mapping) else []
    if not isinstance(intents, Sequence) or isinstance(intents, (str, bytes)):
        return []
    return [_metadata(item) for item in intents if isinstance(item, Mapping)]


def _building_gltf_path(layer: "BuildingLayer") -> str | None:
    """World geometry only — a footprint file is not a glTF, in either source form."""
    metadata = _metadata_dict(layer.metadata)
    for key in ("gltf_path", "glb_path", "asset_path"):
        value = metadata.get(key)
        if value:
            return str(value)

    source_format = str(metadata.get("source_format", "")).lower()
    if isinstance(layer.source, Mapping):
        value = layer.source.get("path") or layer.source.get("gltf_path") or layer.source.get("glb_path")
        source_format = str(layer.source.get("source_format", source_format)).lower()
    elif layer.source is not None:
        value = str(layer.source)
    else:
        value = None
    if not value:
        return None
    if source_format and source_format not in {"mesh", "gltf", "glb"}:
        return None
    if source_format in {"mesh", "gltf", "glb"}:
        return str(value)
    return str(value) if str(value).lower().endswith((".gltf", ".glb")) else None


def _screen_rect_pixels(rect: Sequence[float] | None, *, width: int, height: int) -> tuple[int, int, int, int]:
    values = list(rect or (0.30, 0.18, 0.70, 0.72))
    while len(values) < 4:
        values.append(values[-1] if values else 0.0)
    x0, y0, x1, y1 = (float(value) for value in values[:4])
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.0:
        x0, x1 = x0 * width, x1 * width
        y0, y1 = y0 * height, y1 * height
    left = max(0, min(width - 1, int(round(min(x0, x1)))))
    right = max(left + 1, min(width, int(round(max(x0, x1)))))
    top = max(0, min(height - 1, int(round(min(y0, y1)))))
    bottom = max(top + 1, min(height, int(round(max(y0, y1)))))
    return left, top, right, bottom


def _composite_textured_landmark_layers(base: Any, recipe: "SceneRecipe") -> tuple[Any, bool, dict[str, Any]]:
    building_layers = [layer for layer in recipe.layers if isinstance(layer, BuildingLayer)]
    if not building_layers:
        return base, False, {}

    import numpy as np

    working = display_working_layer(base) if _uses_linear_compositing(recipe) else None
    out = None if working is not None else np.ascontiguousarray(base, dtype=np.uint8).copy()
    height, width = base.shape[:2]
    rendered = 0
    material_count = 0
    primitive_count = 0
    asset_ids: list[str] = []
    for layer in building_layers:
        intents = _building_textured_material_intents(layer)
        if not intents:
            continue
        gltf_path = _building_gltf_path(layer)
        if not gltf_path:
            continue
        try:
            from . import io

            mesh, materials, primitive_materials = io.import_gltf(gltf_path, with_materials=True)
        except Exception:
            continue
        texture_path = intents[0].get("albedo_texture") or intents[0].get("texture_path")
        if not texture_path:
            continue
        try:
            from ._png import load_png_rgba

            texture = np.asarray(load_png_rgba(texture_path), dtype=np.uint8)
        except Exception:
            continue
        if texture.ndim != 3 or texture.shape[2] != 4 or texture.shape[0] == 0 or texture.shape[1] == 0:
            continue
        rect = _metadata_dict(layer.metadata).get("screen_rect") or _metadata_dict(layer.metadata).get("landmark_screen_rect")
        rect_values = rect if isinstance(rect, Sequence) and not isinstance(rect, (str, bytes)) else None
        left, top, right, bottom = _screen_rect_pixels(rect_values, width=width, height=height)
        target_h = bottom - top
        target_w = right - left
        shade = np.linspace(1.08, 0.78, target_h, dtype=np.float32)[:, None]
        opacity = float(intents[0].get("opacity", 1.0))
        if working is None:
            _composite_landmark_texture_legacy(out[top:bottom, left:right], texture, shade, opacity)
        else:
            sampled = _prepare_landmark_texture_linear(texture, (target_w, target_h), shade, opacity)
            target = working.region(slice(top, bottom), slice(left, right))
            target.data[...] = over(sampled, target).data
        rendered += 1
        material_count += len(materials)
        primitive_count += len(primitive_materials) if primitive_materials else int(np.asarray(mesh.indices).reshape(-1, 3).shape[0])
        asset_ids.append(str(_metadata_dict(layer.metadata).get("source_id") or Path(gltf_path).stem))

    if rendered == 0:
        return base, False, {}
    if working is not None:
        out = display_result(working, base)
    return out, True, {
        "gltf_textured_backend": "mapscene_textured_landmark",
        "gltf_textured_layer_count": rendered,
        "gltf_material_count": material_count,
        "gltf_primitive_count": primitive_count,
        "gltf_asset_ids": asset_ids,
    }


def _composite_landmark_texture_legacy(destination: Any, texture: Any, shade: Any, opacity: float) -> None:
    import numpy as np

    height, width = destination.shape[:2]
    yy = np.linspace(0, texture.shape[0] - 1, height).astype(np.int32)
    xx = np.linspace(0, texture.shape[1] - 1, width).astype(np.int32)
    sampled = texture[np.ix_(yy, xx)].astype(np.float32)
    sampled[..., :3] *= shade[..., None]
    alpha = (sampled[..., 3:4] / 255.0) * opacity
    region = destination[..., :3].astype(np.float32)
    region = region * (1.0 - alpha) + sampled[..., :3] * alpha
    destination[..., :3] = np.clip(region, 0.0, 255.0).astype(np.uint8)
    destination[..., 3] = 255


def _prepare_landmark_texture_linear(texture: Any, size: tuple[int, int], shade: Any, opacity: float) -> RgbaLayer:
    import numpy as np

    source = to_linear_premultiplied(RgbaLayer(texture, "srgb", "straight"),
                                     coverage=float(np.clip(opacity, 0, 1)))
    sampled = resize(source, size)
    sampled.data[..., :3] = np.minimum(sampled.data[..., :3] * shade[..., None], sampled.data[..., 3:4])
    return sampled


def _apply_native_camera(
    native_scene: Any,
    camera: "OrbitCamera",
    *,
    distance_override: float | None = None,
    target_override: Sequence[float] | None = None,
) -> None:
    if not hasattr(native_scene, "set_camera_look_at"):
        return

    import math

    target_values = list(target_override if target_override is not None else camera.target or (0.0, 0.0, 0.0))
    while len(target_values) < 3:
        target_values.append(0.0)
    target = tuple(float(value) for value in target_values[:3])
    distance = max(1.0e-3, float(distance_override if distance_override is not None else camera.distance))
    azimuth = math.radians(float(camera.azimuth_deg))
    elevation = math.radians(float(camera.elevation_deg))
    horizontal = distance * math.cos(elevation)
    eye = (
        target[0] + horizontal * math.sin(azimuth),
        target[1] + distance * math.sin(elevation),
        target[2] + horizontal * math.cos(azimuth),
    )
    near = float(camera.near) if camera.near is not None else max(0.01, distance * 0.001)
    far = float(camera.far) if camera.far is not None else max(distance * 4.0, near * 2.0)
    native_scene.set_camera_look_at(eye, target, (0.0, 1.0, 0.0), float(camera.fov_deg), near, far)


def _needs_native_building_composite(recipe: "SceneRecipe") -> bool:
    building_layers = [layer for layer in recipe.layers if isinstance(layer, BuildingLayer)]
    if not building_layers:
        return False
    return _building_scene_bounds(building_layers) is not None


def _is_3d_camera_mode(camera_mode: str) -> bool:
    return str(camera_mode).split(":", 1)[0].strip().lower() in {"mesh", "clipmap"}


def _screen_space_layer_blocks_for_3d(recipe: "SceneRecipe") -> list[dict[str, Any]]:
    """Block layers that are only placed in 2D screen space when the camera is 3D.

    RasterOverlay pixels are resized to the whole frame and vector geometry is
    mapped from its bounds to the frame, ignoring the terrain camera. In a
    perspective view that draws them in the wrong place, so they block until
    they are draped/projected through the terrain camera (SUTURA: block,
    never draw wrong).
    """
    if not _is_3d_camera_mode(_mapscene_effective_camera_mode(recipe)):
        return []
    blocks: list[dict[str, Any]] = []
    for layer in recipe.layers:
        if isinstance(layer, RasterOverlay) and layer.style is None:
            kind, required = "RasterOverlay", "terrain-UV raster drape (SUTURA stage 2)"
        elif isinstance(layer, VectorOverlay):
            kind, required = "VectorOverlay", "vector projection through the terrain camera (SUTURA stage 3)"
        else:
            continue
        blocks.append(
            diagnostic_block(
                layer=_layer_id(layer, "layer"),
                reason=(
                    f"{kind} is composited in 2D screen space, which is only correct for a "
                    "top-down screen camera; in a 3D camera mode it would be drawn in the "
                    "wrong place"
                ),
                required_native=required,
            )
        )
    return blocks


def _native_composite_blocks(
    recipe: "SceneRecipe",
    *,
    native_labels: bool,
    native_vectors: bool,
    native_buildings: bool,
    native_point_clouds: bool,
    plans: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Structured diagnostic blocks for every layer that could not composite natively."""
    blocks: list[dict[str, Any]] = []
    labels_needed = _needs_native_label_composite(recipe, plans) and not native_labels
    vectors_needed = _needs_native_vector_composite(recipe) and not native_vectors
    buildings_needed = _needs_native_building_composite(recipe) and not native_buildings
    for layer in recipe.layers:
        if isinstance(layer, LabelLayer) and labels_needed:
            blocks.append(
                diagnostic_block(
                    layer=_layer_id(layer, "layer"),
                    reason="native label compositing is unavailable or produced no output; "
                    "CPU placeholder label drawing has been removed",
                    required_native="Scene.enable_native_text",
                )
            )
        elif isinstance(layer, VectorOverlay) and vectors_needed:
            blocks.append(
                diagnostic_block(
                    layer=_layer_id(layer, "layer"),
                    reason="native vector OIT compositing is unavailable; "
                    "CPU placeholder vector drawing has been removed",
                    required_native=", ".join(required_native_symbols("vector")),
                )
            )
        elif isinstance(layer, BuildingLayer) and buildings_needed:
            blocks.append(
                diagnostic_block(
                    layer=_layer_id(layer, "layer"),
                    reason="native building mesh compositing is unavailable; "
                    "CPU placeholder building drawing has been removed",
                    required_native="Scene.add_instanced_mesh",
                )
            )
        elif isinstance(layer, PointCloudLayer) and not native_point_clouds:
            blocks.append(
                diagnostic_block(
                    layer=_layer_id(layer, "layer"),
                    reason="native point-cloud OIT compositing is unavailable and the CPU "
                    "fallback compositor does not render point clouds",
                    required_native=", ".join(required_native_symbols("point_cloud")),
                )
            )
        elif (
            isinstance(layer, Tiles3DLayer)
            and _tiles3d_layer_has_native_geometry(layer)
            and not native_point_clouds
        ):
            blocks.append(
                diagnostic_block(
                    layer=_layer_id(layer, "layer"),
                    reason="native 3D Tiles OIT compositing is unavailable and the CPU "
                    "fallback compositor does not render tile geometry",
                    required_native=", ".join(required_native_symbols("tiles3d")),
                )
            )
    return blocks


def _mapscene_paint_protected_surface(base, recipe, visibility, metadata, paint_mask):
    from ._map_scene_projection import composite_protected_material, material_style

    base = composite_protected_material(base, recipe, visibility, paint_mask=paint_mask)
    metadata["surface_visibility"] = "native_same_frame_depth32"
    metadata["class_boundary_rule"] = "pixel-centre cell; no blending; terrain wins exact depth ties"
    style = material_style(recipe)
    if style is not None and style.recipe.relief_strength:
        metadata["material_shading"] = "physical lighting plus declared cartographic relief"
    return base


def _mapscene_exact_hdr_mask(rgba, paint, coverage, metadata, hdr_frame):
    import numpy as np

    mask = coverage & np.all(rgba == paint, axis=-1)
    if hdr_frame is not None and np.any(mask):
        metadata["hdr_overlay_encoding"] = "linear sRGB of unchanged exact display swatches, applied after denoise/tonemap; physical pixels retain scene radiance; later overlays retain scene radiance"
    return mask


def _render_native_offscreen_result(
    recipe: "SceneRecipe",
    compiled: "CompiledScenePlan",
    *,
    emit_provenance: bool = False,
    resident_raster: tuple[Any, dict[str, Any], str] | None = None,
    resident_grid_shape: tuple[int, int] | None = None,
    categorical_history: _CategoricalRenderHistory | None = None,
) -> _MapSceneNativeRenderResult | None:
    if not isinstance(compiled, CompiledScenePlan):
        raise RuntimeError(
            "MapScene render phase requires a CompiledScenePlan; "
            "call MapScene.compile_plan() before rendering"
        )
    frame = getattr(compiled, "frame", None)
    plans = _chronos_label_plans(frame) if frame is not None else compiled.label_plans
    chronos_frame_json = frame.to_json() if frame is not None else None
    from ._map_scene_rasters import raster_content_hashes
    from ._map_scene_projection import frame_visibility, needs_frame_visibility, project_vector_recipe

    heightmap = _load_native_heightmap(recipe.terrain)
    if heightmap is None or recipe.output is None:
        return None
    if resident_grid_shape is not None and heightmap.shape != resident_grid_shape:
        raise ValueError("Raster recipe grid shape mismatch with terrain samples")
    # Terrain is the prerequisite for every draped layer. Preserve the native
    # terrain diagnostic when the DEM is unavailable before inspecting overlays.
    raster_content_hashes(recipe)
    vector_recipe = project_vector_recipe(recipe)
    requested_effects = _mapscene_native_effects(recipe)
    landmark_metadata = {}
    if requested_effects:
        from ._map_scene_native_inputs import is_cartographic_landmark
        incompatible = []
        volumetrics = _mapscene_lighting_extras(_metadata_dict(recipe.lighting.settings)).get("volumetrics")
        if volumetrics is not None and volumetrics.enabled and volumetrics.density_volumes:
            incompatible.append(diagnostic_block(layer="lighting.volumetrics.density_volumes",
                reason="localized media has no bound density-volume atlas in the shared froxel layout",
                required_native="CONCORDIA localized media bindings"))
        for layer in recipe.layers:
            reason = None
            if isinstance(layer, Tiles3DLayer):
                reason = "tile geometry has no shared material/velocity stream or representative depth in the terrain camera convention"
            elif isinstance(layer, BuildingLayer) and _building_gltf_path(layer) and not is_cartographic_landmark(layer):
                reason = "world-space textured geometry has no shared UV/material/velocity outputs"
            elif isinstance(layer, BuildingLayer) and _building_textured_material_intents(layer) and not is_cartographic_landmark(layer):
                # A requested texture is a material intent, not a file
                # extension. The native scatter pass has no UV stream for it,
                # so say so instead of drawing a pixel-identical scalar mesh.
                reason = "textured building material has no shared UV/material/velocity outputs"
            if reason:
                incompatible.append(diagnostic_block(layer=_layer_id(layer, "layer"),
                    reason=reason, required_native="CONCORDIA layer participation"))
        if incompatible:
            raise MapSceneNativeUnavailable(incompatible)
    heightmap, nodata_height_below = _mapscene_nodata_heightmap(heightmap)

    import numpy as np

    try:
        # Keywords passed only when enabled so existing call-compatible test
        # doubles for `_render_terrain_renderer_result` stay valid.
        render_kwargs: dict[str, Any] = {}
        if resident_raster is not None:
            render_kwargs["resident_raster"] = resident_raster
        if categorical_history is not None:
            render_kwargs["categorical_history"] = categorical_history
        if emit_provenance:
            render_kwargs["emit_provenance"] = True
        if nodata_height_below is not None:
            render_kwargs["nodata_height_below"] = nodata_height_below
        if chronos_frame_json is not None:
            render_kwargs["chronos_frame_json"] = chronos_frame_json
        if requested_effects:
            render_kwargs["native_label_batches"] = _mapscene_native_label_batches(
                recipe, plans, int(recipe.output.width), int(recipe.output.height))
            from ._map_scene_native_inputs import vector_batches, furniture_batches, point_batches, landmark_batches
            landmarks, landmark_metadata = landmark_batches(recipe)
            render_kwargs["native_vector_batches"] = landmarks + vector_batches(recipe, vector_recipe)
            render_kwargs["native_furniture_batches"] = furniture_batches(recipe)
            render_kwargs["native_point_batches"] = point_batches(recipe)
            if _uses_linear_compositing(recipe):
                for key in ("native_label_batches", "native_vector_batches", "native_furniture_batches",
                            "native_point_batches"):
                    for batch in render_kwargs[key]:
                        batch["linear_light"] = True
        result = _render_terrain_renderer_result(recipe, heightmap, **render_kwargs)
    except BaseException as exc:
        if _is_native_adapter_unavailable(exc):
            return None
        raise
    if result is None:
        return None
    raster_layers = [layer for layer in recipe.layers if isinstance(layer, RasterOverlay)]
    unsupported = []
    if result.metadata.get("terrain_camera_projection") != "native_terrain_camera":
        unsupported.extend(_screen_space_layer_blocks_for_3d(recipe))
    styled_rasters = any(layer.style is not None for layer in raster_layers)
    expected_raster_backend = "native_terrain_rgba_cells" if styled_rasters else "native_terrain_uv"
    if raster_layers and result.metadata.get("raster_overlay_backend") != expected_raster_backend:
        unsupported.extend(diagnostic_block(
            layer=_layer_id(layer, "layer"), reason="native terrain renderer did not consume the raster source",
            required_native=(expected_raster_backend if styled_rasters
                             else "terrain-UV raster drape (SUTURA stage 2)"),
        ) for layer in raster_layers)
    if unsupported:
        raise MapSceneNativeUnavailable(unsupported)
    if requested_effects:
        if result.metadata.get("native_pipeline", {}).get("backend") != "native_concordia":
            _mapscene_pipeline_block(requested_effects, "the renderer did not return a native CONCORDIA frame")
        if any(isinstance(layer, BuildingLayer) and not is_cartographic_landmark(layer) for layer in recipe.layers) and result.metadata.get("building_backend") != "terrain_scatter_instanced_mesh":
            _mapscene_pipeline_block(requested_effects, "building geometry did not join the shared native GBuffer")
        result.metadata.update(landmark_metadata)
        if result.aov_frame is not None:
            protected = np.zeros(result.rgba.shape[:2], dtype=bool)
            visibility = frame_visibility(recipe, result.aov_frame)
            base = _mapscene_paint_protected_surface(result.rgba.copy(), recipe, visibility, result.metadata, protected)
            result.metadata["surface_visibility"] = "native_same_frame_depth32_and_gbuffer_ownership"
            result.metadata["class_boundary_rule"] = "pixel-centre cell; no blending; shared G-buffer surface ownership"
            paint = base.copy()
            _compose_furniture(base, recipe)
            result.hdr_overlay_mask = _mapscene_exact_hdr_mask(base, paint, protected, result.metadata, result.hdr_frame)
            result.rgba = base
        elif result.hdr_frame is not None:
            result.hdr_overlay_mask = np.zeros(result.rgba.shape[:2], dtype=bool)
        return result
    rgba = result.rgba
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise RuntimeError("MapScene terrain renderer returned an invalid RGBA image")
    if rgba.dtype != np.uint8:
        rgba = rgba.astype(np.uint8)
    base = np.ascontiguousarray(rgba.copy())
    visibility = frame_visibility(recipe, result.aov_frame) if needs_frame_visibility(recipe) else None
    protected_mask = np.zeros(base.shape[:2], dtype=bool)
    if visibility is not None:
        base = _mapscene_paint_protected_surface(base, recipe, visibility, result.metadata, protected_mask)
    # Remember declared paint before any later display compositing can cover it.
    paint_rgba = base.copy()
    display_allocation = None
    if _uses_linear_compositing(recipe):
        from ._native import get_native_module

        display_allocation = get_native_module()._reserve_label_depth_host_allocation(
            base.size * np.dtype(np.float64).itemsize, "mapscene.display_composite",
        )
    try:
        if display_allocation is not None:
            base = display_working_layer(base)
        native_buildings = result.metadata.get("building_backend") == "terrain_scatter_instanced_mesh"
        building_metadata: dict[str, Any] = {}
        if not native_buildings:
            base, native_buildings, building_metadata = _composite_native_building_layers(base, recipe)
        base, textured_landmarks, textured_metadata = _composite_textured_landmark_layers(base, recipe)
        from ._map_scene_projection import composite_protected_buildings
        building_paint_mask = np.zeros_like(protected_mask)
        composite_protected_buildings(paint_rgba, result.aov_frame, result.metadata,
                                     paint_mask=building_paint_mask)
        if building_paint_mask.any():
            swatches = paint_rgba[building_paint_mask]
            if isinstance(base, RgbaLayer):
                base.data[building_paint_mask] = display_working_layer(swatches).data
            else:
                base[building_paint_mask] = swatches
        protected_mask |= building_paint_mask
        base, native_labels = _composite_native_label_layers(base, recipe, plans)
        precise_vector_blend_mode = "linear_light" if _uses_linear_compositing(recipe) else "legacy"
        if vector_recipe is recipe:
            if recipe.output.precise_vector_blend_mode == "linear_light":
                precise_vector_blend_mode = "linear_light"
                base, native_vectors = _composite_native_vector_layers(base, vector_recipe, linear_light=True)
            else:
                base, native_vectors = _composite_native_vector_layers(base, vector_recipe)
        else:
            from ._map_scene_projection import composite_projected_vectors
            vector_paint_mask = np.zeros_like(protected_mask)
            base, native_vectors = composite_projected_vectors(base, vector_recipe, recipe, visibility=visibility,
                                                              paint_mask=vector_paint_mask)
            if vector_paint_mask.any():
                if isinstance(base, RgbaLayer):
                    swatches = RgbaLayer(base.data[vector_paint_mask], "linear", "premultiplied")
                    paint_rgba[vector_paint_mask] = to_srgb8(swatches).data
                else:
                    paint_rgba[vector_paint_mask] = base[vector_paint_mask]
            protected_mask |= vector_paint_mask
        base, native_point_clouds, point_tile_metadata = _composite_native_point_cloud_layers(base, recipe)
        blocks = _native_composite_blocks(
            recipe,
            native_labels=native_labels,
            native_vectors=native_vectors,
            native_buildings=native_buildings,
            native_point_clouds=native_point_clouds,
            plans=plans,
        )
        if blocks:
            raise MapSceneNativeUnavailable(blocks)

        # Map furniture (graticule, scale bar, north arrow, title) draws over
        # everything, matching the old compositor's final step.
        _compose_furniture(base, recipe)
        composited = to_srgb8(base).data if isinstance(base, RgbaLayer) else base
        metadata = dict(result.metadata)
        if native_buildings:
            metadata.update(building_metadata)
        if textured_landmarks:
            metadata.update(textured_metadata)
        if native_point_clouds:
            metadata.update(point_tile_metadata)
        # Only declared exact paint has a display-swatch encoding. All other
        # pixels retain the native HDR radiance, including screen effects.
        # Labels, ordinary vectors, point clouds and furniture can cover paint.
        # Encode a swatch only when the final RGBA still equals that saved paint.
        hdr_overlay_mask = _mapscene_exact_hdr_mask(composited, paint_rgba, protected_mask, metadata, result.hdr_frame)
        vector_layers = [layer for layer in vector_recipe.layers if isinstance(layer, VectorOverlay)]
        if vector_layers and any(
            _vector_layer_requires_precise_raster(layer) for layer in vector_layers
        ):
            metadata["vector_backend"] = "python_precise_raster"
            if native_vectors:
                metadata["precise_vector_blend_mode"] = precise_vector_blend_mode
        elif native_vectors:
            metadata["vector_backend"] = "native_oit"
        return _MapSceneNativeRenderResult(
            rgba=composited,
            aov_frame=result.aov_frame,
            hdr_frame=result.hdr_frame,
            hdr_overlay_mask=hdr_overlay_mask,
            metadata=metadata,
            source_map=result.source_map,
            contributing_tiles=result.contributing_tiles,
            terrain_params=result.terrain_params,
            projection_shared_frame=result.projection_shared_frame,
        )
    finally:
        if display_allocation is not None:
            display_allocation.close()


@dataclass
class TerrainSource:
    path: str | Path | None = None
    data: Any | None = None
    crs: str | None = None
    metadata: Mapping[str, Any] | None = None
    elevation_sampling_available: bool = False
    dtype: str = "float32"
    nodata_policy: str = "fill"
    style: Any | None = None
    _serialized_data_summary: Mapping[str, Any] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        import numpy as np

        np.dtype(self.dtype)
        if str(self.nodata_policy).lower() not in {"fill", "preserve"}:
            raise ValueError("TerrainSource nodata_policy must be 'fill' or 'preserve'")
        if self.style is not None:
            from .raster_style import RasterHeightSurfaceStyle, _single
            from .terrain_materials import TerrainMaterialStyle
            if not isinstance(self.style, (RasterHeightSurfaceStyle, TerrainMaterialStyle)):
                raise TypeError("TerrainSource.style must be RasterHeightSurfaceStyle or TerrainMaterialStyle")
            if self.data is not None:
                self.data = _single(self.data)

    def to_dict(self) -> dict[str, Any]:
        # Unstyled bundles record a descriptor, not the array's pixels. Keep
        # that identity on decode without claiming the samples are available.
        data_summary = copy.deepcopy(self._serialized_data_summary)
        if self.data is not None:
            import numpy as np

            arr = np.asarray(self.data)
            if arr.dtype.kind not in "biuf":
                raise ValueError("Terrain samples must be real numeric values")
            canonical = np.array(arr, dtype=arr.dtype.newbyteorder("<"), order="C", copy=True)
            canonical[canonical == 0] = 0  # Canonical positive zero.
            if canonical.dtype.kind == "f":
                canonical[np.isnan(canonical)] = np.nan  # One quiet-NaN representation per dtype.
            data_summary = {"shape": list(arr.shape), "dtype": str(canonical.dtype),
                            "sha256": hashlib.sha256(canonical.tobytes()).hexdigest()}
        result = {
            "kind": "terrain_source",
            "path": _path_to_str(self.path),
            "data": data_summary,
            "crs": self.crs,
            "metadata": _metadata(self.metadata),
            "elevation_sampling_available": bool(self.elevation_sampling_available),
            "dtype": str(self.dtype),
            "nodata_policy": str(self.nodata_policy),
        }
        if self.style is not None:
            from .raster_style import raster_values_to_dict
            result["style"] = self.style.to_dict()
            result["values"] = raster_values_to_dict(self.data)
        return result


@dataclass
class RasterOverlay:
    layer_id: str
    path: str | Path | None = None
    crs: str | None = None
    opacity: float = 1.0
    metadata: Mapping[str, Any] | None = None
    style: Any | None = None
    data: Any | None = None
    secondary_path: str | Path | None = None
    secondary_data: Any | None = None

    def __post_init__(self) -> None:
        from .raster_style import CategoricalRasterStyle, BivariateRasterStyle
        from .terrain_materials import TerrainMaterialStyle
        from .geospatial_materials import MaterialRasterStyle
        if self.style is not None and not isinstance(self.style, (CategoricalRasterStyle, BivariateRasterStyle, TerrainMaterialStyle, MaterialRasterStyle)):
            raise TypeError("RasterOverlay.style must be categorical, bivariate or terrain material")
        if self.style is not None and (not math.isfinite(self.opacity) or not 0 <= self.opacity <= 1):
            raise ValueError("invalid_argument: thematic opacity must be finite and in [0, 1]")
        if self.style is None and any(v is not None for v in (self.data, self.secondary_path, self.secondary_data)):
            raise ValueError("invalid_argument: inline/secondary raster sources require a thematic style")
        if isinstance(self.style, CategoricalRasterStyle) and any(v is not None for v in (self.secondary_path, self.secondary_data)):
            raise ValueError("invalid_argument: a categorical style has no secondary raster axis")

    def to_dict(self) -> dict[str, Any]:
        result = {
            "kind": "raster_overlay",
            "layer_id": str(self.layer_id),
            "path": _path_to_str(self.path),
            "crs": self.crs,
            "opacity": float(self.opacity),
            "metadata": _metadata(self.metadata),
        }
        if self.style is not None:
            from .raster_style import CategoricalRasterStyle, raster_values_to_dict
            result.update(style=self.style.to_dict(), values=raster_values_to_dict(
                              self.data, exact_integers=isinstance(self.style, CategoricalRasterStyle)),
                          secondary_path=_path_to_str(self.secondary_path), secondary_values=raster_values_to_dict(self.secondary_data))
        return result


@dataclass
class VectorOverlay:
    layer_id: str
    path: str | Path | None = None
    features: Sequence[Mapping[str, Any]] | None = None
    crs: str | None = None
    style: Mapping[str, Any] | None = None
    width_px: float | None = None
    width_world: float | None = None
    line_join: str = "miter"
    line_cap: str = "butt"
    dash_array: Sequence[float] | None = None
    style_support: Mapping[str, Any] | None = None
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.width_px is not None and float(self.width_px) <= 0.0:
            raise ValueError("VectorOverlay.width_px must be positive")
        if self.width_world is not None and float(self.width_world) <= 0.0:
            raise ValueError("VectorOverlay.width_world must be positive")
        join = str(self.line_join or "miter").lower()
        cap = str(self.line_cap or "butt").lower()
        if join not in {"miter", "bevel", "round"}:
            raise ValueError("VectorOverlay.line_join must be 'miter', 'bevel', or 'round'")
        if cap not in {"butt", "round", "square"}:
            raise ValueError("VectorOverlay.line_cap must be 'butt', 'round', or 'square'")
        self.line_join = join
        self.line_cap = cap
        if self.dash_array is not None:
            values = tuple(float(value) for value in self.dash_array)
            if not values:
                self.dash_array = None
                return
            if any(value <= 0.0 for value in values):
                raise ValueError("VectorOverlay.dash_array must contain positive lengths")
            self.dash_array = values

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "vector_overlay",
            "layer_id": str(self.layer_id),
            "path": _path_to_str(self.path),
            "features": _sequence(self.features),
            "crs": self.crs,
            "style": _metadata(self.style),
            "width_px": self.width_px,
            "width_world": self.width_world,
            "line_join": str(self.line_join),
            "line_cap": str(self.line_cap),
            "dash_array": _sequence(self.dash_array),
            "style_support": _metadata(self.style_support),
            "metadata": _metadata(self.metadata),
        }


@dataclass(frozen=True)
class FontFallbackRange:
    name: str
    start: int
    end: int
    font_family: str

    def __post_init__(self) -> None:
        if int(self.end) < int(self.start):
            raise ValueError("FontFallbackRange end must be greater than or equal to start")

    def covers(self, char: str) -> bool:
        if not char:
            return False
        codepoint = ord(str(char)[0])
        return int(self.start) <= codepoint <= int(self.end)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": str(self.name),
            "start": int(self.start),
            "end": int(self.end),
            "font_family": str(self.font_family),
        }


@dataclass
class FontAtlas:
    glyphs: set[str] = field(default_factory=set)
    font_size: int = 24
    line_height: int = 32
    baseline: int = 24
    coverage: Mapping[str, Any] | None = None
    source_path: str | None = None
    fallbacks: Sequence[FontFallbackRange | Mapping[str, Any]] = field(default_factory=tuple)
    diagnostics: Sequence[Diagnostic | Mapping[str, Any]] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.glyphs = {str(glyph) for glyph in self.glyphs}
        self.coverage = _metadata(self.coverage)
        self.fallbacks = tuple(
            fallback
            if isinstance(fallback, FontFallbackRange)
            else FontFallbackRange(
                str(fallback["name"]),
                int(fallback["start"]),
                int(fallback["end"]),
                str(fallback["font_family"]),
            )
            for fallback in self.fallbacks
        )
        self.fallbacks = tuple(sorted(self.fallbacks, key=lambda item: (item.start, item.end, item.name)))
        self.diagnostics = [
            diagnostic if isinstance(diagnostic, Diagnostic) else Diagnostic.from_dict(diagnostic)
            for diagnostic in self.diagnostics
        ]

    @classmethod
    def default_latin(
        cls,
        *,
        fallbacks: Sequence[FontFallbackRange | Mapping[str, Any]] | None = None,
    ) -> "FontAtlas":
        from .text_atlas import default_latin_atlas_paths, load_atlas_metrics

        image_path, atlas_path = default_latin_atlas_paths()
        if not image_path.is_file() or not atlas_path.is_file():
            raise FileNotFoundError(
                "packaged default MSDF atlas is incomplete; expected both "
                f"{image_path.name} and {atlas_path.name}"
            )
        payload = load_atlas_metrics(atlas_path)
        glyphs = {chr(int(key)) for key in payload.get("glyphs", {})}
        return cls(
            glyphs=glyphs,
            font_size=int(payload.get("font_size", 24)),
            line_height=int(payload.get("line_height", 32)),
            baseline=int(payload.get("baseline", 24)),
            coverage={
                "start": 32,
                "end": 127,
                "name": "Basic Latin",
                "atlas_kind": payload["kind"],
                "image_path": str(image_path),
                "px_range": payload.get("px_range"),
            },
            source_path=str(atlas_path),
            fallbacks=fallbacks or (),
        )

    @classmethod
    def from_font(
        cls,
        path: str | Path,
        *,
        ranges: Sequence[FontFallbackRange | Mapping[str, Any]] | None = None,
        font_size: int = 24,
        line_height: int | None = None,
    ) -> "FontAtlas":
        font_path = Path(path)
        if not font_path.exists():
            return cls(
                font_size=font_size,
                line_height=line_height or int(round(font_size * 4 / 3)),
                baseline=font_size,
                source_path=str(font_path),
                fallbacks=ranges or (),
                diagnostics=[
                    missing_external_asset_diagnostic(
                        "font_atlas",
                        object_id=str(path),
                        path=str(font_path),
                    )
                ],
            )
        glyphs: set[str] = set()
        for fallback in ranges or ():
            item = fallback if isinstance(fallback, FontFallbackRange) else FontFallbackRange(
                str(fallback["name"]),
                int(fallback["start"]),
                int(fallback["end"]),
                str(fallback["font_family"]),
            )
            glyphs.update(chr(codepoint) for codepoint in range(item.start, item.end + 1))
        if not glyphs:
            glyphs = set("".join(chr(codepoint) for codepoint in range(32, 128)))
        return cls(
            glyphs=glyphs,
            font_size=font_size,
            line_height=line_height or int(round(font_size * 4 / 3)),
            baseline=font_size,
            coverage={"source": "font_file", "path": str(font_path)},
            source_path=str(font_path),
            fallbacks=ranges or (),
        )

    def covers(self, char: str) -> bool:
        return str(char) in self.glyphs or self.fallback_for(str(char)) is not None

    def fallback_for(self, char: str) -> FontFallbackRange | None:
        for fallback in self.fallbacks:
            if fallback.covers(char):
                return fallback
        return None

    def validate_text(self, text: str, *, layer_id: str | None = None, object_id: str | None = None) -> list[Diagnostic]:
        missing = sorted({char for char in str(text) if not self.covers(char)})
        if not missing:
            return []
        return [unicode_coverage_gap_diagnostic(missing, layer_id=layer_id, object_id=object_id)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "glyphs": sorted(self.glyphs),
            "font_size": int(self.font_size),
            "line_height": int(self.line_height),
            "baseline": int(self.baseline),
            "coverage": _metadata(self.coverage),
            "source_path": self.source_path,
            "fallbacks": [fallback.to_dict() for fallback in self.fallbacks],
            "diagnostics": [diagnostic.to_dict() for diagnostic in self.diagnostics],
        }


def _font_atlas_payload(value: Any | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, FontAtlas):
        return value.to_dict()
    return _metadata(value)


@dataclass(frozen=True)
class TypographySettings:
    font_size: int = 24
    kerning: bool = True
    tracking: float = 0.0
    line_height: float | None = None
    multiline: bool = False
    callout: bool = False
    callout_offset: Sequence[float] = (0.0, 0.0)
    halo_width_px: float = 1.0
    halo_color: Sequence[float] | str | None = (1.0, 1.0, 1.0, 0.8)

    def measure_text(self, text: str) -> dict[str, Any]:
        from ._map_scene_render import _text_font_chain
        from .text import shape

        lines = str(text).splitlines() or [""]
        font_chain = _text_font_chain()
        line_widths = []
        kerning_applied = False
        for line in lines:
            width = 0.0
            if line:
                features = {} if self.kerning else {"kern": False}
                shaped = shape(line, font_chain, float(self.font_size), features=features)
                bounds = shaped.outline_bounds()
                if bounds is not None:
                    x0, _y0, x1, _y1 = (float(value) for value in bounds)
                    width = max(0.0, x1 - x0)
                kerning_applied = kerning_applied or (bool(self.kerning) and len(line) > 1)
                width += len(line) * float(self.tracking)
            line_widths.append(max(0.0, width))
        line_height = float(self.line_height if self.line_height is not None else self.font_size * 4 / 3)
        return {
            "width": max(line_widths) if line_widths else 0.0,
            "height": line_height * len(lines),
            "line_count": len(lines),
            "line_height": line_height,
            "kerning_applied": kerning_applied,
            "tracking": float(self.tracking),
        }

    def layout_label(self, text: str, *, anchor: Sequence[float]) -> dict[str, Any]:
        lines = str(text).splitlines() or [""]
        if not self.multiline:
            lines = [" ".join(lines)]
        anchor_values = [float(value) for value in anchor]
        while len(anchor_values) < 3:
            anchor_values.append(0.0)
        offset = [float(value) for value in self.callout_offset[:2]]
        while len(offset) < 2:
            offset.append(0.0)
        label_anchor = [anchor_values[0] + offset[0], anchor_values[1] + offset[1], anchor_values[2]]
        return {
            "lines": lines,
            "metrics": self.measure_text("\n".join(lines)),
            "callout": {
                "enabled": bool(self.callout),
                "anchor": anchor_values[:3],
                "label_anchor": label_anchor,
                "offset": offset[:2],
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "font_size": int(self.font_size),
            "kerning": bool(self.kerning),
            "tracking": float(self.tracking),
            "line_height": self.line_height,
            "multiline": bool(self.multiline),
            "callout": bool(self.callout),
            "callout_offset": _sequence(self.callout_offset),
            "halo_width_px": float(self.halo_width_px),
            "halo_color": self.halo_color
            if self.halo_color is None or isinstance(self.halo_color, str)
            else _sequence(self.halo_color),
        }


@dataclass
class LabelLayer:
    layer_id: str
    labels: Sequence[Mapping[str, Any]] | None = None
    glyph_atlas: Mapping[str, Any] | None = None
    atlas: FontAtlas | Mapping[str, Any] | None = None
    typography: Mapping[str, Any] | None = None
    occlusion: str = "terrain"
    priority_rules: Sequence[Any] | None = None
    plan: Any | None = None
    metadata: Mapping[str, Any] | None = None
    diagnostics: Sequence[Diagnostic | Mapping[str, Any]] | None = None

    def __post_init__(self) -> None:
        value = str(self.occlusion or "terrain").lower()
        if value not in {"none", "terrain"}:
            raise ValueError("LabelLayer.occlusion must be 'none' or 'terrain'")
        self.occlusion = value
        if self.glyph_atlas is None and self.atlas is not None:
            self.glyph_atlas = _font_atlas_payload(self.atlas)

    @classmethod
    def from_features(
        cls,
        features: Sequence[Mapping[str, Any]],
        *,
        text: Any = "name",
        crs: str | None = None,
        target_crs: str | None = None,
        terrain_sampling: str = "auto",
        terrain_sampler: Any | None = None,
        typography: Mapping[str, Any] | None = None,
        occlusion: str = "terrain",
        layer_id: str = "labels",
        glyph_atlas: Mapping[str, Any] | None = None,
        atlas: FontAtlas | Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "LabelLayer":
        labels: list[dict[str, Any]] = []
        diagnostics: list[Diagnostic] = []
        for index, feature in enumerate(features or ()):
            feature_id = _feature_id(feature, index)
            geometry = _feature_geometry(feature)
            geometry_type, placement_kind = _valid_geometry(geometry)
            if geometry_type is None:
                diagnostics.append(
                    placeholder_fallback_diagnostic(
                        "label invalid geometry",
                        layer_id=layer_id,
                        object_id=feature_id,
                    )
                )
                continue
            if placement_kind is None:
                diagnostics.append(
                    _unsupported_feature_diagnostic(
                        f"label geometry type {geometry_type}",
                        layer_id=layer_id,
                        object_id=feature_id,
                    )
                )
                continue

            transformed_geometry = _transform_label_geometry(geometry, from_crs=crs, to_crs=target_crs)
            sampled_geometry = transformed_geometry
            terrain_sample: Mapping[str, Any] = {}
            if terrain_sampling == "required" and terrain_sampler is not None:
                sampled_geometry, terrain_sample = _sample_label_geometry(
                    transformed_geometry,
                    terrain_sampler=terrain_sampler,
                )

            properties = _feature_properties(feature)
            label_text, missing_field = _label_text_from_expression(text, properties)
            if missing_field is not None:
                diagnostics.append(
                    missing_label_field_diagnostic(
                        missing_field,
                        layer_id=layer_id,
                        object_id=feature_id,
                    )
                )
                continue

            if terrain_sampling == "required" and terrain_sampler is None:
                diagnostics.append(unavailable_terrain_sampler_diagnostic(layer_id=layer_id, object_id=feature_id))

            label_record = {
                "id": feature_id,
                "source_id": feature_id,
                "text": label_text,
                "geometry": _json_safe(sampled_geometry),
                "geometry_type": geometry_type,
                "placement_kind": placement_kind,
                "properties": _metadata(properties),
                "terrain_mode": "required" if terrain_sampling == "required" else terrain_sampling,
            }
            if terrain_sample:
                label_record["terrain_sample"] = _metadata(terrain_sample)
            labels.append(label_record)

        labels.sort(
            key=lambda label: (
                str(label.get("id", "")),
                str(label.get("geometry_type", "")),
                str(label.get("text", "")),
            )
        )
        layer_metadata = _metadata(metadata)
        if crs is not None:
            layer_metadata["crs"] = target_crs or crs
            if target_crs is not None and not _same_crs(crs, target_crs):
                layer_metadata["source_crs"] = crs
        layer_metadata["terrain_sampling"] = terrain_sampling
        return cls(
            layer_id=layer_id,
            labels=labels,
            glyph_atlas=glyph_atlas,
            atlas=atlas,
            typography=typography,
            occlusion=occlusion,
            metadata=layer_metadata,
            diagnostics=diagnostics,
        )

    @classmethod
    def from_geodataframe(
        cls,
        gdf: Any,
        *,
        text: Any = "name",
        crs: str | None = None,
        target_crs: str | None = None,
        terrain_sampling: str = "auto",
        terrain_sampler: Any | None = None,
        typography: Mapping[str, Any] | None = None,
        occlusion: str = "terrain",
        layer_id: str = "labels",
        glyph_atlas: Mapping[str, Any] | None = None,
        atlas: FontAtlas | Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "LabelLayer":
        if not hasattr(gdf, "iterrows"):
            raise TypeError("LabelLayer.from_geodataframe requires a GeoDataFrame-like object")
        features: list[dict[str, Any]] = []
        for index, row in gdf.iterrows():
            properties = {
                str(key): row[key]
                for key in getattr(gdf, "columns", ())
                if str(key) != "geometry"
            }
            geometry = row.get("geometry") if hasattr(row, "get") else getattr(row, "geometry", None)
            if hasattr(geometry, "__geo_interface__"):
                geometry_payload = geometry.__geo_interface__
            else:
                geometry_payload = geometry
            features.append(
                {
                    "type": "Feature",
                    "id": str(index),
                    "properties": properties,
                    "geometry": geometry_payload,
                }
            )
        effective_crs = crs or str(getattr(gdf, "crs", "") or "") or None
        return cls.from_features(
            features,
            text=text,
            crs=effective_crs,
            target_crs=target_crs,
            terrain_sampling=terrain_sampling,
            terrain_sampler=terrain_sampler,
            typography=typography,
            occlusion=occlusion,
            layer_id=layer_id,
            glyph_atlas=glyph_atlas,
            atlas=atlas,
            metadata=metadata,
        )

    @classmethod
    def from_style_layer(
        cls,
        features: Sequence[Mapping[str, Any]],
        style_layer: Any,
        *,
        crs: str | None = None,
        target_crs: str | None = None,
        terrain_sampling: str = "auto",
        terrain_sampler: Any | None = None,
        occlusion: str = "terrain",
        layer_id: str = "labels",
        glyph_atlas: Mapping[str, Any] | None = None,
        atlas: FontAtlas | Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "LabelLayer":
        return cls.from_features(
            features,
            text=_style_text_expression(style_layer) or "name",
            crs=crs,
            target_crs=target_crs,
            terrain_sampling=terrain_sampling,
            terrain_sampler=terrain_sampler,
            occlusion=occlusion,
            layer_id=layer_id,
            glyph_atlas=glyph_atlas,
            atlas=atlas,
            metadata=metadata,
        )

    def compile_labels(self, camera: Any, viewport: Any, terrain: Any | None = None) -> Any:
        from .label_plan import LabelPlan

        return LabelPlan.compile(
            labels=self.labels or (),
            camera=camera,
            viewport=viewport,
            terrain=terrain,
            priority_rules=self.priority_rules or (),
            typography=self.typography or {},
            glyph_atlas=self.glyph_atlas,
            seed=int(_metadata_dict(self.metadata).get("seed", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "label_layer",
            "layer_id": str(self.layer_id),
            "labels": _sequence(self.labels),
            "glyph_atlas": _metadata(self.glyph_atlas),
            "atlas": _font_atlas_payload(self.atlas),
            "typography": _metadata(self.typography),
            "occlusion": str(self.occlusion),
            "priority_rules": _sequence(self.priority_rules),
            "plan": _json_safe(self.plan) if self.plan is not None else None,
            "metadata": _metadata(self.metadata),
            "diagnostics": [
                diagnostic.to_dict() if isinstance(diagnostic, Diagnostic) else _json_safe(diagnostic)
                for diagnostic in (self.diagnostics or ())
            ],
        }


@dataclass
class PointCloudLayer:
    layer_id: str
    path: str | Path | None = None
    crs: str | None = None
    point_count: int | None = None
    support_level: str = "native-required"
    metadata: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "point_cloud_layer",
            "layer_id": str(self.layer_id),
            "path": _path_to_str(self.path),
            "crs": self.crs,
            "point_count": self.point_count,
            "support_level": str(self.support_level),
            "metadata": _metadata(self.metadata),
        }


@dataclass
class BuildingLayer:
    layer_id: str
    source: str | Mapping[str, Any] | None = None
    support_level: str = "underdeveloped"
    geometry_count: int | None = None
    bounds: Sequence[float] | None = None
    material_status: str | None = None
    features: Sequence[Mapping[str, Any]] | None = None
    metadata: Mapping[str, Any] | None = None

    @classmethod
    def from_geojson(
        cls,
        path: str | Path,
        **options: Any,
    ) -> "BuildingLayer":
        features = options.pop("features", None)
        metadata = _metadata(options.pop("metadata", None))
        metadata.update(_metadata(options))
        metadata.setdefault("source_format", "geojson")
        path_obj = Path(path)
        if features is None and path_obj.exists():
            try:
                payload = json.loads(path_obj.read_text(encoding="utf-8"))
                if isinstance(payload, Mapping) and isinstance(payload.get("features"), Sequence):
                    features = [item for item in payload.get("features", ()) if isinstance(item, Mapping)]
            except Exception:
                features = None
        return cls(
            layer_id=str(metadata.pop("layer_id", None) or path_obj.stem or "buildings"),
            source={"path": str(path), "source_format": "geojson"},
            support_level=str(metadata.pop("support_level", "supported")),
            geometry_count=(
                metadata.pop("geometry_count")
                if "geometry_count" in metadata
                else (len(features) if features is not None else None)
            ),
            bounds=metadata.pop("bounds", None),
            material_status=str(metadata.pop("material_status", "scalar_pbr_underdeveloped")),
            features=features,
            metadata=metadata,
        )

    @classmethod
    def from_cityjson(
        cls,
        path: str | Path,
        **options: Any,
    ) -> "BuildingLayer":
        metadata = _metadata(options.pop("metadata", None))
        metadata.update(_metadata(options))
        metadata.setdefault("source_format", "cityjson")
        geometry_count = metadata.pop("geometry_count", None)
        path_obj = Path(path)
        if geometry_count is None and path_obj.exists():
            try:
                payload = json.loads(path_obj.read_text(encoding="utf-8"))
                city_objects = payload.get("CityObjects") if isinstance(payload, Mapping) else None
                if isinstance(city_objects, Mapping):
                    geometry_count = len(city_objects)
            except Exception:
                geometry_count = None
        return cls(
            layer_id=str(metadata.pop("layer_id", None) or path_obj.stem or "buildings"),
            source={"path": str(path), "source_format": "cityjson"},
            support_level=str(metadata.pop("support_level", "underdeveloped")),
            geometry_count=geometry_count,
            bounds=metadata.pop("bounds", None),
            material_status=str(metadata.pop("material_status", "scalar_pbr_underdeveloped")),
            features=metadata.pop("features", None),
            metadata=metadata,
        )

    @classmethod
    def from_mesh(
        cls,
        path: str | Path | None = None,
        **options: Any,
    ) -> "BuildingLayer":
        metadata = _metadata(options.pop("metadata", None))
        metadata.update(_metadata(options))
        metadata.setdefault("source_format", "mesh")
        return cls(
            layer_id=str(metadata.pop("layer_id", None) or (Path(path).stem if path else "buildings.mesh")),
            source={"path": str(path), "source_format": "mesh"} if path else {"source_format": "mesh"},
            support_level=str(metadata.pop("support_level", "unsupported")),
            geometry_count=metadata.pop("geometry_count", None),
            bounds=metadata.pop("bounds", None),
            material_status=str(metadata.pop("material_status", "unsupported")),
            features=metadata.pop("features", None),
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "building_layer",
            "layer_id": str(self.layer_id),
            "source": _json_safe(self.source),
            "support_level": self.support_level,
            "geometry_count": self.geometry_count,
            "bounds": _sequence(self.bounds),
            "material_status": self.material_status,
            "features": _sequence(self.features),
            "metadata": _metadata(self.metadata),
        }


MapSceneBuildingLayer = BuildingLayer


@dataclass
class Tiles3DLayer:
    layer_id: str
    source: str | Mapping[str, Any] | None = None
    support_level: str = "underdeveloped"
    lod: Mapping[str, Any] | None = None
    cache_budget: int | None = None
    cache_stats: Mapping[str, Any] | None = None
    metadata: Mapping[str, Any] | None = None
    diagnostics: Sequence[Diagnostic | Mapping[str, Any]] | None = None

    @classmethod
    def from_tileset_json(
        cls,
        path: str | Path,
        *,
        lod: Mapping[str, Any] | None = None,
        cache_budget: int | None = None,
        cache_stats: Mapping[str, Any] | None = None,
        layer_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "Tiles3DLayer":
        data = _metadata(metadata)
        data.setdefault("source_format", "tileset.json")
        return cls(
            layer_id=layer_id or Path(path).stem or "tiles3d",
            source={"path": str(path), "source_format": "tileset.json"},
            lod=lod,
            cache_budget=cache_budget,
            cache_stats=cache_stats,
            metadata=data,
        )

    @classmethod
    def from_b3dm(
        cls,
        path: str | Path,
        *,
        lod: Mapping[str, Any] | None = None,
        cache_budget: int | None = None,
        cache_stats: Mapping[str, Any] | None = None,
        layer_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "Tiles3DLayer":
        data = _metadata(metadata)
        data.setdefault("source_format", "b3dm")
        return cls(
            layer_id=layer_id or Path(path).stem or "tiles3d",
            source={"path": str(path), "source_format": "b3dm"},
            lod=lod,
            cache_budget=cache_budget,
            cache_stats=cache_stats,
            metadata=data,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "tiles3d_layer",
            "layer_id": str(self.layer_id),
            "source": _json_safe(self.source),
            "support_level": self.support_level,
            "lod": _metadata(self.lod),
            "cache_budget": self.cache_budget,
            "cache_stats": _metadata(self.cache_stats),
            "metadata": _metadata(self.metadata),
            "diagnostics": [
                diagnostic.to_dict() if isinstance(diagnostic, Diagnostic) else _json_safe(diagnostic)
                for diagnostic in (self.diagnostics or ())
            ],
        }


@dataclass
class MapFurnitureLayer:
    title: str | None = None
    legend: Mapping[str, Any] | None = None
    scale_bar: Mapping[str, Any] | None = None
    north_arrow: Mapping[str, Any] | None = None
    graticule: "GraticuleSpec | Mapping[str, Any] | None" = None
    keepouts: Sequence[Any] | None = None
    metadata: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "map_furniture_layer",
            "title": self.title,
            "legend": _metadata(self.legend) if self.legend is not None else None,
            "scale_bar": _metadata(self.scale_bar) if self.scale_bar is not None else None,
            "north_arrow": _metadata(self.north_arrow) if self.north_arrow is not None else None,
            "graticule": _json_safe(self.graticule) if self.graticule is not None else None,
            "keepouts": _sequence(self.keepouts),
            "metadata": _metadata(self.metadata),
        }


@dataclass
class OrbitCamera:
    target: Sequence[float] = (0.0, 0.0, 0.0)
    distance: float = 1.0
    azimuth_deg: float = 0.0
    elevation_deg: float = 45.0
    fov_deg: float = 45.0
    near: float | None = None
    far: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "orbit_camera",
            "target": _sequence(self.target),
            "distance": float(self.distance),
            "azimuth_deg": float(self.azimuth_deg),
            "elevation_deg": float(self.elevation_deg),
            "fov_deg": float(self.fov_deg),
            "near": self.near,
            "far": self.far,
        }


@dataclass
class LightingPreset:
    name: str = "default"
    sun_direction: Sequence[float] | None = None
    intensity: float = 1.0
    settings: Mapping[str, Any] | None = None
    overrides: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "lighting_preset",
            "name": str(self.name),
            "sun_direction": _sequence(self.sun_direction),
            "intensity": float(self.intensity),
            "settings": _metadata(self.settings),
            "overrides": _metadata(self.overrides),
        }


@dataclass
class OutputSpec:
    width: int
    height: int
    format: str = "png"
    path: str | Path | None = None
    samples: int = 1
    denoiser: str = "none"
    aovs: Sequence[str] = field(default_factory=tuple)
    hdr: bool = False
    bit_depth: int = 8
    metadata: Mapping[str, Any] | None = None
    precise_vector_blend_mode: Literal["legacy", "linear_light"] = field(default="legacy", kw_only=True)
    compositing_mode: CompositingMode = field(default="legacy", kw_only=True)

    def __post_init__(self) -> None:
        if int(self.width) <= 0 or int(self.height) <= 0:
            raise ValueError("OutputSpec width and height must be positive")
        if int(self.samples) <= 0:
            raise ValueError("OutputSpec samples must be positive")
        if int(self.bit_depth) not in {8, 16}:
            raise ValueError("OutputSpec bit_depth must be 8 or 16")
        self.bit_depth = int(self.bit_depth)
        denoiser = str(self.denoiser).lower()
        if denoiser not in {"none", "off", "atrous", "oidn"}:
            raise ValueError("OutputSpec denoiser must be one of: none, off, atrous, oidn")
        self.denoiser = "none" if denoiser == "off" else denoiser
        allowed_aovs = {"albedo", "normal", "depth", "class_id"}
        normalized_aovs = tuple(str(item).lower() for item in self.aovs or ())
        unknown = sorted(set(normalized_aovs) - allowed_aovs)
        if unknown:
            raise ValueError(f"Unsupported OutputSpec AOV(s): {', '.join(unknown)}")
        self.aovs = normalized_aovs
        if self.precise_vector_blend_mode not in ("legacy", "linear_light"):
            raise ValueError("OutputSpec precise_vector_blend_mode must be 'legacy' or 'linear_light'")
        validate_compositing_mode(self.compositing_mode)

    def to_dict(self) -> dict[str, Any]:
        result = {
            "kind": "output_spec",
            "width": int(self.width),
            "height": int(self.height),
            "format": str(self.format),
            "path": _path_to_str(self.path),
            "samples": int(self.samples),
            "denoiser": str(self.denoiser),
            "aovs": list(self.aovs),
            "hdr": bool(self.hdr),
            "bit_depth": int(self.bit_depth),
            "metadata": _metadata(self.metadata),
        }
        if self.precise_vector_blend_mode != "legacy":
            result["precise_vector_blend_mode"] = self.precise_vector_blend_mode
        if self.compositing_mode != "legacy":
            result["compositing_mode"] = self.compositing_mode
        return result


def _uses_linear_compositing(recipe: "SceneRecipe") -> bool:
    output = recipe.output
    if output is None:
        return False
    validate_compositing_mode(output.compositing_mode)
    return output.compositing_mode == "linear_light"


@dataclass
class ReproducibilityProfile:
    seed: int = 0
    camera: Mapping[str, Any] | None = None
    output_size: Sequence[int] | None = None
    terrain_transform: Mapping[str, Any] | None = None
    style_hashes: Mapping[str, str] | None = None
    asset_hashes_or_ids: Mapping[str, str] | None = None
    renderer_backend: str | None = None
    pixel_tolerance: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "reproducibility_profile",
            "seed": int(self.seed),
            "camera": _metadata(self.camera),
            "output_size": _sequence(self.output_size),
            "terrain_transform": _metadata(self.terrain_transform),
            "style_hashes": _metadata(self.style_hashes),
            "asset_hashes_or_ids": _metadata(self.asset_hashes_or_ids),
            "renderer_backend": self.renderer_backend,
            "pixel_tolerance": self.pixel_tolerance,
        }


@dataclass
class SceneRecipe:
    terrain: TerrainSource
    camera: OrbitCamera
    lighting: LightingPreset
    layers: Sequence[Any] = field(default_factory=tuple)
    output: OutputSpec | None = None
    target_crs: str | None = None
    map_furniture: MapFurnitureLayer | None = None
    render_policy: str = RenderFailurePolicy.CONTINUE_ON_WARNING
    diagnostics_policy: Mapping[str, Any] | None = None
    reproducibility_profile: ReproducibilityProfile | None = None
    pass_specs: Sequence[RenderPassSpec] = field(default_factory=tuple)
    pass_inputs: Mapping[str, RenderPassInput] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.render_policy = RenderFailurePolicy.validate(self.render_policy)
        self.layers = tuple(self.layers or ())
        self.pass_specs = tuple(self.pass_specs)
        self.pass_inputs = dict(self.pass_inputs)
        if self.pass_specs or self.pass_inputs:
            self._pass_payload()

    def _pass_payload(self, *, include_data: bool = False) -> dict[str, Any]:
        if self.output is None:
            raise ValueError("render passes require OutputSpec dimensions")
        return compile_passes(self.pass_specs, self.pass_inputs, (self.output.height, self.output.width),
                              include_data=include_data)

    def to_dict(self, *, include_pass_data: bool = True) -> dict[str, Any]:
        payload = {
            "kind": "scene_recipe",
            "terrain": _json_safe(self.terrain),
            "camera": _json_safe(self.camera),
            "lighting": _json_safe(self.lighting),
            "layers": _sequence(self.layers),
            "output": _json_safe(self.output) if self.output is not None else None,
            "target_crs": self.target_crs,
            "map_furniture": _json_safe(self.map_furniture) if self.map_furniture is not None else None,
            "render_policy": self.render_policy,
            "diagnostics_policy": _metadata(self.diagnostics_policy),
            "reproducibility_profile": (
                _json_safe(self.reproducibility_profile)
                if self.reproducibility_profile is not None
                else None
            ),
        }
        if self.pass_specs or self.pass_inputs:
            payload["render_passes"] = self._pass_payload(include_data=include_pass_data)
        return payload


def _camera_from_preset(
    current: OrbitCamera, terrain: TerrainSource, camera_data: Mapping[str, Any], *, layout_bounds: bool = False,
) -> OrbitCamera:
    radius_scale = camera_data.get("radius_scale")
    distance = camera_data.get("distance")
    if distance is None and radius_scale is not None:
        span = _terrain_frame(terrain)[2]
        if layout_bounds or span is None:
            span = _terrain_scene_diagonal(terrain)
        distance = span * float(radius_scale)
    if distance is None:
        distance = current.distance
    return OrbitCamera(
        target=camera_data.get("target", current.target),
        distance=float(distance),
        azimuth_deg=float(camera_data.get("azimuth_deg", current.azimuth_deg)),
        elevation_deg=float(camera_data.get("elevation_deg", current.elevation_deg)),
        fov_deg=float(camera_data.get("fov_deg", current.fov_deg)),
        near=camera_data.get("near", current.near),
        far=camera_data.get("far", current.far),
    )


def _lighting_from_preset(current: LightingPreset, preset_data: Mapping[str, Any]) -> LightingPreset:
    sun_data = dict(preset_data.get("sun") or {})
    renderer_lighting = dict(preset_data.get("lighting") or {})
    lights = renderer_lighting.get("lights") or ()
    first_light = next((light for light in lights if isinstance(light, Mapping)), {})
    direction = (
        tuple(float(value) for value in current.sun_direction)
        if current.sun_direction is not None
        else _sun_direction_from_preset(sun_data)
        or tuple(float(value) for value in first_light.get("direction", (0.0, 1.0, 0.0)))
    )
    if current.intensity != 1.0:
        intensity = float(current.intensity)
    elif "intensity" in sun_data:
        intensity = float(sun_data["intensity"])
    else:
        intensity = float(first_light.get("intensity", current.intensity))

    renderer_config = {
        key: copy.deepcopy(value)
        for key, value in preset_data.items()
        if key in {"lighting", "shading", "shadows", "gi", "atmosphere", "ibl", "brdf_override"}
    }
    settings = _deep_merge_mapping(
        {
            "resolved_preset": str(current.name),
            "renderer_config": renderer_config,
            "sun": sun_data,
            "ibl": preset_data.get("ibl") or {},
            "camera": preset_data.get("camera") or {},
            "cli_params": preset_data.get("cli_params") or {},
            "exaggeration": preset_data.get("exaggeration"),
        },
        current.settings,
    )
    if current.overrides:
        settings["preset_overrides"] = sorted(str(key) for key in current.overrides.keys())

    return LightingPreset(
        name=str(current.name),
        sun_direction=direction,
        intensity=intensity,
        settings=settings,
        overrides=current.overrides,
    )


def _reproducibility_from_preset(
    current: ReproducibilityProfile | None,
    preset_data: Mapping[str, Any],
) -> ReproducibilityProfile | None:
    repro_data = preset_data.get("reproducibility")
    if not isinstance(repro_data, Mapping):
        return current
    if current is not None:
        return current
    return ReproducibilityProfile(
        seed=int(repro_data.get("seed", 0)),
        renderer_backend=repro_data.get("renderer_backend"),
        pixel_tolerance=repro_data.get("pixel_tolerance"),
    )


def _apply_mapscene_lighting_preset(recipe: SceneRecipe) -> SceneRecipe:
    preset = _mapscene_preset_for_name(recipe.lighting.name)
    if preset is None:
        return recipe
    override_data = dict(recipe.lighting.overrides or {})
    resolved = _deep_merge_mapping(preset, override_data)
    camera = recipe.camera
    if isinstance(resolved.get("camera"), Mapping):
        camera = _camera_from_preset(
            recipe.camera, recipe.terrain, resolved["camera"], layout_bounds=_uses_layout_bounds(recipe),
        )
    lighting = _lighting_from_preset(recipe.lighting, resolved)
    reproducibility_profile = _reproducibility_from_preset(recipe.reproducibility_profile, resolved)
    return SceneRecipe(
        terrain=recipe.terrain,
        camera=camera,
        lighting=lighting,
        layers=recipe.layers,
        output=recipe.output,
        target_crs=recipe.target_crs,
        map_furniture=recipe.map_furniture,
        render_policy=recipe.render_policy,
        diagnostics_policy=recipe.diagnostics_policy,
        reproducibility_profile=reproducibility_profile,
        pass_specs=recipe.pass_specs,
        pass_inputs=recipe.pass_inputs,
    )


def _alignment_transform_diagnostic(layer_id: str, from_crs: str, to_crs: str) -> Diagnostic:
    return Diagnostic(
        code="alignment_transform_applied",
        severity="info",
        message="Scene asset coordinates were transformed into the MapScene target CRS.",
        remediation="No action required; source_crs and target_crs are recorded in layer metadata.",
        support_level="supported",
        layer_id=layer_id,
        details={"source_crs": from_crs, "target_crs": to_crs},
    )


def _alignment_residual_diagnostic(layer_id: str, residual: Mapping[str, Any]) -> Diagnostic:
    max_residual = float(residual.get("max", residual.get("max_error", 0.0)) or 0.0)
    threshold = float(residual.get("threshold", residual.get("tolerance", 1.0)) or 1.0)
    return Diagnostic(
        code="alignment_residual",
        severity="warning",
        message="Layer alignment residual exceeds the configured tolerance.",
        remediation="Check source CRS, geotransform metadata, and control points before rendering.",
        support_level="underdeveloped",
        layer_id=layer_id,
        details={
            "max": max_residual,
            "threshold": threshold,
            "units": residual.get("units"),
            "source_crs": residual.get("source_crs"),
            "target_crs": residual.get("target_crs"),
        },
    )


def _metadata_resolution(
    metadata: Mapping[str, Any] | None,
    *,
    fallback_shape: Sequence[int] | None = None,
) -> tuple[float, float] | None:
    data = _metadata_dict(metadata)
    value = data.get("resolution", data.get("pixel_size", data.get("spacing")))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) >= 2:
        return abs(float(value[0])), abs(float(value[1]))
    if isinstance(value, (int, float)):
        scalar = abs(float(value))
        return scalar, scalar
    if "resolution_x" in data and "resolution_y" in data:
        return abs(float(data["resolution_x"])), abs(float(data["resolution_y"]))
    width = data.get("width") or data.get("cols")
    height = data.get("height") or data.get("rows")
    if fallback_shape is not None and len(fallback_shape) >= 2:
        if width is None:
            width = fallback_shape[1]
        if height is None:
            height = fallback_shape[0]
    if width is not None and height is not None and "bounds" in data:
        bounds = data.get("bounds")
        if isinstance(bounds, Sequence) and not isinstance(bounds, (str, bytes)) and len(bounds) == 4:
            width = max(1.0, float(width))
            height = max(1.0, float(height))
            return abs(float(bounds[2]) - float(bounds[0])) / width, abs(float(bounds[3]) - float(bounds[1])) / height
    return None


def _resolution_mismatch_diagnostic(
    layer_id: str,
    terrain_resolution: tuple[float, float],
    layer_resolution: tuple[float, float],
) -> Diagnostic:
    return Diagnostic(
        code="resolution_mismatch",
        severity="warning",
        message="Layer resolution differs from the terrain grid resolution.",
        remediation="Resample the layer onto the terrain grid before rendering if exact registration is required.",
        support_level="supported",
        layer_id=layer_id,
        details={
            "terrain_resolution": list(terrain_resolution),
            "layer_resolution": list(layer_resolution),
        },
    )


def _aligned_metadata(metadata: Mapping[str, Any] | None, from_crs: str, to_crs: str) -> dict[str, Any]:
    result = _metadata(metadata)
    result["source_crs"] = from_crs
    result["target_crs"] = to_crs
    result["alignment_transform_applied"] = True
    return result


def _align_label_records(labels: Sequence[Mapping[str, Any]] | None, from_crs: str, to_crs: str) -> list[dict[str, Any]]:
    from .alignment import transform_geometry

    aligned = []
    for label in labels or ():
        item = dict(label)
        geometry = item.get("geometry")
        if isinstance(geometry, Mapping):
            item["geometry"] = transform_geometry(geometry, from_crs, to_crs)
        aligned.append(item)
    return aligned


def _terrain_source_file_crs(path: Path) -> str | None:
    grid = _raster_grid_from_path(path)
    if grid is None:
        return None
    crs = grid.get("crs")
    return None if crs is None else str(crs)


def _align_terrain_to_target(terrain: TerrainSource, target_crs: str) -> tuple[TerrainSource, bool]:
    if terrain.data is not None or not terrain.path:
        return terrain, False
    path = Path(str(terrain.path))
    if not _is_geotiff_path(path) or not path.exists():
        return terrain, False
    source_crs = _terrain_source_file_crs(path) or terrain.crs
    if not source_crs or _same_crs(str(source_crs), str(target_crs)):
        return terrain, False

    from .alignment import reproject_dem_to_target

    result = reproject_dem_to_target(path, str(target_crs), resampling="bilinear")
    metadata = _metadata(terrain.metadata)
    result_metadata = dict(result["metadata"])
    result_metadata["alignment_transform_applied"] = True
    result_metadata["alignment_kind"] = "terrain_reproject"
    result_metadata["source_path"] = str(path)
    metadata.update(result_metadata)
    return (
        TerrainSource(
            path=terrain.path,
            data=result["array"],
            crs=str(target_crs),
            metadata=metadata,
            elevation_sampling_available=terrain.elevation_sampling_available,
            dtype=str(result["array"].dtype),
            nodata_policy=terrain.nodata_policy,
            style=terrain.style,
        ),
        True,
    )


def _apply_scene_alignment(recipe: SceneRecipe) -> SceneRecipe:
    target_crs = recipe.target_crs or recipe.terrain.crs
    if not target_crs:
        return recipe
    from .alignment import transform_features

    terrain, terrain_changed = _align_terrain_to_target(recipe.terrain, str(target_crs))
    aligned_layers: list[Any] = []
    changed = terrain_changed
    for layer in recipe.layers:
        layer_crs = getattr(layer, "crs", None)
        if isinstance(layer, VectorOverlay) and layer_crs and not _same_crs(str(layer_crs), str(target_crs)):
            aligned_layers.append(
                VectorOverlay(
                    layer_id=layer.layer_id,
                    path=layer.path,
                    features=transform_features(layer.features or (), str(layer_crs), str(target_crs)),
                    crs=str(target_crs),
                    style=layer.style,
                    width_px=layer.width_px,
                    width_world=layer.width_world,
                    line_join=layer.line_join,
                    line_cap=layer.line_cap,
                    dash_array=layer.dash_array,
                    style_support=layer.style_support,
                    metadata=_aligned_metadata(layer.metadata, str(layer_crs), str(target_crs)),
                )
            )
            changed = True
            continue
        if isinstance(layer, LabelLayer):
            metadata = _metadata_dict(layer.metadata)
            label_crs = metadata.get("crs")
            if label_crs and not _same_crs(str(label_crs), str(target_crs)):
                aligned_layers.append(
                    LabelLayer(
                        layer_id=layer.layer_id,
                        labels=_align_label_records(layer.labels, str(label_crs), str(target_crs)),
                        glyph_atlas=layer.glyph_atlas,
                        atlas=layer.atlas,
                        typography=layer.typography,
                        occlusion=layer.occlusion,
                        priority_rules=layer.priority_rules,
                        plan=layer.plan,
                        metadata=_aligned_metadata(layer.metadata, str(label_crs), str(target_crs)),
                        diagnostics=layer.diagnostics,
                    )
                )
                changed = True
                continue
        aligned_layers.append(layer)
    if not changed and recipe.target_crs is None:
        return recipe
    return SceneRecipe(
        terrain=terrain,
        camera=recipe.camera,
        lighting=recipe.lighting,
        layers=tuple(aligned_layers),
        output=recipe.output,
        target_crs=str(target_crs),
        map_furniture=recipe.map_furniture,
        render_policy=recipe.render_policy,
        diagnostics_policy=recipe.diagnostics_policy,
        reproducibility_profile=recipe.reproducibility_profile,
        pass_specs=recipe.pass_specs,
        pass_inputs=recipe.pass_inputs,
    )


def _preset_override_diagnostic(lighting: LightingPreset) -> Diagnostic | None:
    if not lighting.overrides:
        return None
    return Diagnostic(
        code="preset_override",
        severity="info",
        message="MapScene lighting preset fields were explicitly overridden.",
        remediation="Review LightingPreset.overrides if the resolved camera or lighting differs from the named preset.",
        support_level="supported",
        layer_id="scene",
        details={"preset": str(lighting.name), "fields": sorted(str(key) for key in lighting.overrides.keys())},
    )


def _bundle_layer_filename(layer_id: str) -> str:
    import unicodedata
    value = str(layer_id)
    reserved = {"terrain", "con", "prn", "aux", "nul", "conin$", "conout$", *(f"com{i}" for i in "¹²³"), *(f"lpt{i}" for i in "¹²³"), *(f"com{i}" for i in range(1,10)), *(f"lpt{i}" for i in range(1,10))}
    if (not value or value in {".", ".."} or any(c in value for c in "/\\:")
            or any(unicodedata.category(c) == "Cc" for c in value)
            or value.endswith((".", " ")) or value.casefold() == "terrain"
            or value.split(".", 1)[0].rstrip(" ").casefold() in reserved - {"terrain"}):
        raise ValueError(f"Unsafe or reserved bundle layer ID: {value!r}")
    return value


class MapScene:
    def __init__(
        self,
        recipe: SceneRecipe | None = None,
        *,
        terrain: TerrainSource | None = None,
        camera: OrbitCamera | None = None,
        lighting: LightingPreset | None = None,
        layers: Sequence[Any] | None = None,
        output: OutputSpec | None = None,
        target_crs: str | None = None,
        map_furniture: MapFurnitureLayer | None = None,
        render_policy: str = RenderFailurePolicy.CONTINUE_ON_WARNING,
        diagnostics_policy: Mapping[str, Any] | None = None,
        reproducibility_profile: ReproducibilityProfile | None = None,
        pass_specs: Sequence[RenderPassSpec] | None = None,
        pass_inputs: Mapping[str, RenderPassInput] | None = None,
    ) -> None:
        if recipe is not None and any(
            value is not None
            for value in (
                terrain,
                camera,
                lighting,
                layers,
                output,
                target_crs,
                map_furniture,
                diagnostics_policy,
                reproducibility_profile,
                pass_specs,
                pass_inputs,
            )
        ):
            raise TypeError("Pass either recipe or recipe keyword components, not both")
        if recipe is None:
            if terrain is None or lighting is None or output is None:
                raise TypeError("terrain, lighting, and output are required when recipe is not provided")
            recipe = SceneRecipe(
                terrain=terrain,
                camera=camera or OrbitCamera(),
                lighting=lighting,
                layers=layers or (),
                output=output,
                target_crs=target_crs,
                map_furniture=map_furniture,
                render_policy=render_policy,
                diagnostics_policy=diagnostics_policy,
                reproducibility_profile=reproducibility_profile,
                pass_specs=pass_specs or (),
                pass_inputs=pass_inputs or {},
            )
        recipe = _apply_mapscene_lighting_preset(recipe)
        recipe = _apply_scene_alignment(recipe)
        self.recipe = recipe
        self.render_policy = recipe.render_policy
        self.reproducibility_profile = recipe.reproducibility_profile
        self._compiler = _SceneCompiler()
        self.last_render_path: str | None = None
        self.last_render_backend: str | None = None
        self.last_render_metadata: dict[str, Any] | None = None
        self.last_bundle_path: str | None = None
        self._categorical_history_frame: Any | None = None
        self._categorical_history_identity: tuple[Any, ...] | None = None
        #: The `MapSceneFrame` of the most recent successful native render, or
        #: ``None``. Cleared when a render starts; see `forge3d.map_scene_frame`.
        self.last_frame: MapSceneFrame | None = None
        #: The native ``AovFrame`` that produced the last frame's planes, or
        #: ``None`` when that render requested no AOVs.
        self.last_aov_frame: Any | None = None
        #: The exact native ``TerrainRenderParams`` of the last frame.
        self.last_terrain_params: Any | None = None

    def release_frame(self) -> None:
        """Release the retained frame: drop `last_frame` and its native sources."""
        frame = self.last_frame
        self._clear_frame()
        if frame is not None:
            frame.release()

    def _clear_frame(self) -> None:
        # The scene's references only; a frame a caller holds stays valid.
        self.last_frame = None
        self.last_aov_frame = None
        self.last_terrain_params = None

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "map_scene", "recipe": self.recipe.to_dict()}

    def alignment_report(self) -> dict[str, Any]:
        from .alignment import alignment_report

        return alignment_report(self)

    def material_vt_stats(self) -> dict[str, float] | None:
        """Terrain virtual-texture residency stats from the most recent render.

        Returns the native ``get_material_vt_stats()`` dict captured in
        ``last_render_metadata``, including the per-family fields
        (``resident_tiles_albedo``, ``resident_bytes_normal``,
        ``budget_bytes_mask``, ...), or ``None`` when no render has run or the
        native renderer was not used.
        """
        metadata = self.last_render_metadata or {}
        stats = metadata.get("material_vt_stats")
        if not isinstance(stats, Mapping):
            return None
        return {str(key): float(value) for key, value in stats.items()}

    @staticmethod
    def _layer_from_dict(data: Mapping[str, Any]) -> Any:
        from .raster_style import raster_style_from_dict, raster_values_from_dict
        kind = str(data.get("kind", ""))
        if kind == "raster_overlay":
            return RasterOverlay(
                layer_id=str(data["layer_id"]),
                path=data.get("path"),
                crs=data.get("crs"),
                opacity=float(data.get("opacity", 1.0)),
                metadata=data.get("metadata") or {},
                style=raster_style_from_dict(data.get("style")),
                data=raster_values_from_dict(data.get("values")),
                secondary_path=data.get("secondary_path"),
                secondary_data=raster_values_from_dict(data.get("secondary_values")),
            )
        if kind == "vector_overlay":
            return VectorOverlay(
                layer_id=str(data["layer_id"]),
                path=data.get("path"),
                    features=data.get("features") or (),
                    crs=data.get("crs"),
                    style=data.get("style") or {},
                    width_px=data.get("width_px"),
                    width_world=data.get("width_world"),
                    line_join=str(data.get("line_join", "miter")),
                    line_cap=str(data.get("line_cap", "butt")),
                    dash_array=data.get("dash_array"),
                    style_support=data.get("style_support") or {},
                    metadata=data.get("metadata") or {},
                )
        if kind == "label_layer":
                return LabelLayer(
                    layer_id=str(data["layer_id"]),
                    labels=data.get("labels") or (),
                    glyph_atlas=data.get("glyph_atlas") or {},
                    atlas=data.get("atlas"),
                    typography=data.get("typography") or {},
                    occlusion=str(data.get("occlusion", "terrain")),
                    priority_rules=data.get("priority_rules") or (),
                    plan=data.get("plan"),
                    metadata=data.get("metadata") or {},
                diagnostics=data.get("diagnostics") or (),
            )
        if kind == "point_cloud_layer":
            return PointCloudLayer(
                layer_id=str(data["layer_id"]),
                path=data.get("path"),
                crs=data.get("crs"),
                point_count=data.get("point_count"),
                support_level=str(data.get("support_level", "native-required")),
                metadata=data.get("metadata") or {},
            )
        if kind == "building_layer":
            return BuildingLayer(
                layer_id=str(data["layer_id"]),
                source=data.get("source"),
                support_level=str(data.get("support_level", "underdeveloped")),
                geometry_count=data.get("geometry_count"),
                bounds=data.get("bounds") or None,
                material_status=data.get("material_status"),
                features=data.get("features") or (),
                metadata=data.get("metadata") or {},
            )
        if kind == "tiles3d_layer":
            return Tiles3DLayer(
                layer_id=str(data["layer_id"]),
                source=data.get("source"),
                support_level=str(data.get("support_level", "underdeveloped")),
                lod=data.get("lod") or {},
                cache_budget=data.get("cache_budget"),
                cache_stats=data.get("cache_stats") or {},
                metadata=data.get("metadata") or {},
                diagnostics=data.get("diagnostics") or (),
            )
        return dict(data)

    @classmethod
    def _recipe_from_dict(cls, data: Mapping[str, Any],
                          pass_inputs: Mapping[str, RenderPassInput] | None = None) -> SceneRecipe:
        from .raster_style import raster_style_from_dict, raster_values_from_dict
        terrain_data = data.get("terrain") or {}
        camera_data = data.get("camera") or {}
        lighting_data = data.get("lighting") or {}
        output_data = data.get("output") or {}
        furniture_data = data.get("map_furniture")
        reproducibility_data = data.get("reproducibility_profile")
        passes, inputs = decode_passes(data.get("render_passes") or {}, pass_inputs)
        terrain_values = terrain_data.get("values")
        material_geometry = (terrain_data.get("metadata") or {}).get("forge3d_material_geometry")
        if terrain_values is None and material_geometry is not None:
            if not isinstance(material_geometry, Mapping) or type(material_geometry.get("schema_version")) is not int or material_geometry["schema_version"] != 1:
                raise ValueError("unsupported material geometry snapshot schema")
            terrain_values = material_geometry["values"]
        terrain = TerrainSource(
            path=terrain_data.get("path"),
            crs=terrain_data.get("crs"),
            metadata=terrain_data.get("metadata") or {},
            elevation_sampling_available=bool(terrain_data.get("elevation_sampling_available", False)),
            dtype=str(terrain_data.get("dtype", "float32")),
            nodata_policy=str(terrain_data.get("nodata_policy", "fill")),
            style=raster_style_from_dict(terrain_data.get("style")),
            data=raster_values_from_dict(terrain_values),
        )
        if terrain.data is None and terrain_data.get("data") is not None:
            terrain._serialized_data_summary = _metadata(terrain_data["data"])
        return SceneRecipe(
            terrain=terrain,
            camera=OrbitCamera(
                target=camera_data.get("target") or (0.0, 0.0, 0.0),
                distance=float(camera_data.get("distance", 1.0)),
                azimuth_deg=float(camera_data.get("azimuth_deg", 0.0)),
                elevation_deg=float(camera_data.get("elevation_deg", 45.0)),
                fov_deg=float(camera_data.get("fov_deg", 45.0)),
                near=camera_data.get("near"),
                far=camera_data.get("far"),
            ),
            lighting=LightingPreset(
                name=str(lighting_data.get("name", "default")),
                sun_direction=lighting_data.get("sun_direction"),
                intensity=float(lighting_data.get("intensity", 1.0)),
                settings=lighting_data.get("settings") or {},
                overrides=lighting_data.get("overrides") or {},
            ),
            layers=tuple(cls._layer_from_dict(layer) for layer in data.get("layers") or ()),
            pass_specs=passes,
            pass_inputs=inputs,
            output=OutputSpec(
                width=int(output_data.get("width", 1)),
                height=int(output_data.get("height", 1)),
                format=str(output_data.get("format", "png")),
                path=output_data.get("path"),
                samples=int(output_data.get("samples", 1)),
                denoiser=str(output_data.get("denoiser", "none")),
                aovs=tuple(output_data.get("aovs") or ()),
                hdr=bool(output_data.get("hdr", False)),
                bit_depth=int(output_data.get("bit_depth", 8)),
                metadata=output_data.get("metadata") or {},
                precise_vector_blend_mode=output_data.get("precise_vector_blend_mode", "legacy"),
                compositing_mode=output_data.get("compositing_mode", "legacy"),
            ),
            target_crs=data.get("target_crs"),
            map_furniture=(
                MapFurnitureLayer(
                    title=furniture_data.get("title"),
                    legend=furniture_data.get("legend"),
                    scale_bar=furniture_data.get("scale_bar"),
                    north_arrow=furniture_data.get("north_arrow"),
                    graticule=furniture_data.get("graticule"),
                    keepouts=furniture_data.get("keepouts") or (),
                    metadata=furniture_data.get("metadata") or {},
                )
                if isinstance(furniture_data, Mapping)
                else None
            ),
            render_policy=str(data.get("render_policy", RenderFailurePolicy.CONTINUE_ON_WARNING)),
            diagnostics_policy=data.get("diagnostics_policy") or {},
            reproducibility_profile=(
                ReproducibilityProfile(
                    seed=int(reproducibility_data.get("seed", 0)),
                    camera=reproducibility_data.get("camera") or {},
                    output_size=reproducibility_data.get("output_size") or (),
                    terrain_transform=reproducibility_data.get("terrain_transform") or {},
                    style_hashes=reproducibility_data.get("style_hashes") or {},
                    asset_hashes_or_ids=reproducibility_data.get("asset_hashes_or_ids") or {},
                    renderer_backend=reproducibility_data.get("renderer_backend"),
                    pixel_tolerance=reproducibility_data.get("pixel_tolerance"),
                )
                if isinstance(reproducibility_data, Mapping)
                else None
            ),
        )

    @classmethod
    def load_bundle(cls, path: str | Path) -> "MapScene":
        bundle_path = Path(path)
        manifest_path = bundle_path / "manifest.json"
        bundle_manifest = None
        if manifest_path.exists():
            from .bundle import BundleManifest

            # Reject unsupported future versions before reading scene payloads.
            bundle_manifest = BundleManifest.load(manifest_path, allow_composition=True)
        recipe_path = bundle_path / "scene" / "mapscene_recipe.json"
        if not recipe_path.exists():
            raise FileNotFoundError(f"MapScene bundle recipe not found: {recipe_path}")
        with recipe_path.open("r", encoding="utf-8") as handle:
            recipe_payload = json.load(handle)
        pass_inputs = None
        pass_payload = recipe_payload.get("render_passes") or {}
        from .bundle import COMPOSITION_BUNDLE_VERSION

        if (bundle_manifest is not None and bundle_manifest.version == COMPOSITION_BUNDLE_VERSION
                and not pass_payload.get("passes")):
            raise ValueError("version 4 MapScene bundles require nonempty render passes")
        if pass_payload:
            from ._render_pass_bundle import load_snapshots

            if bundle_manifest is None or bundle_manifest.version != COMPOSITION_BUNDLE_VERSION:
                raise ValueError("render pass bundles require version 4")
            pass_inputs = load_snapshots(bundle_path, pass_payload, bundle_manifest.checksums)
        scene = cls(recipe=cls._recipe_from_dict(recipe_payload, pass_inputs))
        scene.last_bundle_path = str(bundle_path)
        compiled_path = bundle_path / "scene" / "compiled_plan.json"
        if compiled_path.exists():
            from .recipe_manifest import load_manifest

            scene._rehydrate_compiled_plan(load_manifest(compiled_path))
        else:
            # v2 read path: no frozen compiled plan on
            # disk — recompile once from the serialized recipe.
            scene.compile_plan()
        state_path = bundle_path / "scene" / "state.json"
        if state_path.exists():
            with state_path.open("r", encoding="utf-8") as handle:
                state_payload = json.load(handle)
            report_payload = state_payload.get("validation_report")
            if isinstance(report_payload, Mapping):
                scene.last_validation_report = ValidationReport.from_dict(report_payload)
        return scene

    @property
    def last_validation_report(self) -> ValidationReport | None:
        return self._compiler.report

    @last_validation_report.setter
    def last_validation_report(self, report: ValidationReport | None) -> None:
        self._compiler.report = report

    @property
    def compiled_label_plans(self) -> dict[str, Any]:
        """Mutable inspection view; render and bundle use the frozen plan."""
        return self._compiler.label_plans

    @compiled_label_plans.setter
    def compiled_label_plans(self, plans: dict[str, Any]) -> None:
        self._compiler.label_plans = plans

    @property
    def compiled_plan(self) -> CompiledScenePlan | None:
        return self._compiler.plan

    @compiled_plan.setter
    def compiled_plan(self, plan: CompiledScenePlan | None) -> None:
        self._compiler.plan = plan

    def validate(self) -> ValidationReport:
        """Refresh diagnostics without replacing unchanged frozen decisions."""
        return self._compiler.validate(self.recipe)

    def compile_plan(self) -> CompiledScenePlan:
        """Resolve and freeze labels, depth culling and recipe identity.

        Explicit compilation rebuilds decisions from serialized recipe inputs.
        Rendering and bundle saving reuse them until the recipe changes.
        """
        return self._compiler.compile(self.recipe)

    def label_svg(self, *, precision: int = 6) -> str:
        """Export the current compiled labels as positioned SVG outlines.

        The viewBox matches the render viewport. Reuses accepted labels and
        visibility decisions from the current plan and verifies font content
        before extracting outlines. No fonts are required to display the SVG.
        """
        from .export import _mapscene_label_svg

        return _mapscene_label_svg(self.recipe, self._compiled_plan_for_current_recipe(), precision)

    def _rehydrate_compiled_plan(self, manifest: Any) -> CompiledScenePlan:
        """Restore persisted decisions without running fresh label planning."""
        return self._compiler.restore(self.recipe, manifest)

    def _compiled_plan_for_current_recipe(self) -> CompiledScenePlan:
        return self._compiler.current(self.recipe)

    def _report_with_feature(self, report: ValidationReport, feature: str, support_level: str) -> ValidationReport:
        from dataclasses import replace
        # Keep the previous independent snapshot, without repeatedly encoding
        # and decoding every material/class array in already validated details.
        snapshot = copy.deepcopy(report)
        supported = dict(snapshot.supported_features or {})
        supported[feature] = support_level
        updated = replace(snapshot, supported_features=supported)
        self.last_validation_report = updated
        return updated

    @scoped_material_preparation
    def render(
        self,
        path: str | None = None,
        *,
        emit_provenance: bool = False,
        provenance_signing_key: bytes | None = None,
        certificate: "bool | str | os.PathLike[str]" = False,
        cache: "str | os.PathLike[str] | None" = None,
        raster_recipe: "RasterRecipe | None" = None,
        categorical_history: bool = False,
    ) -> ValidationReport:
        """Render the scene; ``cache`` holds path-free per-scene subfolders.

        For an ordered camera sequence, set ``categorical_history=True`` on
        consecutive renders of the same resident area-majority scene. A
        standalone render clears the sequence's history.

        A successful native render publishes `last_frame` (a `MapSceneFrame`
        with the beauty, every requested AOV plane and the terrain projection
        it drew with). The previous frame is dropped before rendering starts,
        so a failed render leaves ``last_frame`` as ``None``. A cache replay
        publishes a frame too (``replayed=True``): the replayed image and the
        projection a native render of this recipe draws with, and no planes.
        """
        self._clear_frame()
        history = None
        history_identity = None
        if categorical_history:
            from ._map_scene_rasters import area_majority_layer, categorical_storage

            if cache is not None or raster_recipe is not None:
                raise ValueError("categorical_history requires live renders without cache or a resident raster recipe")
            layer = area_majority_layer(self.recipe)
            if layer is None or categorical_storage(layer) != "resident":
                raise ValueError("categorical_history requires a resident area-majority raster")
            output = self.recipe.output
            if output is None:
                raise ValueError("categorical_history requires an output viewport")
            history_identity = (layer.layer_id, tuple(layer.style.palette.items()), output.width, output.height)
            previous = (self._categorical_history_frame
                        if self._categorical_history_identity == history_identity else None)
            previous_sha256 = previous._class_history_sha256() if certificate and previous is not None else None
            history = _CategoricalRenderHistory(previous, previous_sha256)
        else:
            self._categorical_history_frame = None
            self._categorical_history_identity = None
        if raster_recipe is not None and (cache is not None or emit_provenance or certificate
                                          or _mapscene_native_effects(self.recipe)
                                          or (self.recipe.output is not None and
                                              (self.recipe.output.samples != 1 or self.recipe.output.hdr
                                               or self.recipe.output.format.lower() != "png"
                                               or _mapscene_denoise_enabled(self.recipe.output)))):
            raise ValueError("Resident raster recipes require one-shot PNG terrain rendering without cache, provenance, certificates, denoising, or screen effects")
        if self.recipe.pass_specs:
            raise MapSceneNativeUnavailable(diagnostic_block(
                layer="render_passes",
                reason="Configured image passes require MapScene.render_passes, the explicit Python compositor",
                required_native="native render-pass composition is unavailable",
            ))
        output = self.recipe.output
        target = path or (output.path if output is not None else None)
        bypass_reason = None
        if cache is not None:
            bypass_reason = next((reason for disabled, reason in (
                (not target, "scene_output_missing"),
                (emit_provenance, "scene_provenance"),
                (provenance_signing_key is not None, "scene_provenance_signing"),
                (bool(certificate), "certificate"),
                (output is None, "scene_output_missing"),
                (output is not None and str(output.format).lower() != "png", "scene_output_format"),
                (output is not None and int(output.bit_depth) != 8, "scene_output_bit_depth"),
                (output is not None and bool(output.aovs), "scene_aov"),
                (output is not None and bool(output.hdr), "scene_hdr"),
            ) if disabled), None)
        cache_eligible = bool(
            cache is not None
            and target
            and not emit_provenance
            and provenance_signing_key is None
            and not certificate
            and output is not None
            and str(output.format).lower() == "png"
            and int(output.bit_depth) == 8
            and not output.aovs
            and not output.hdr
            # A temporal frame depends on live renderer history, which is not
            # part of the path-free scene cache key. Always execute it.
            and not bool(getattr(_mapscene_screen_space_settings(self.recipe), "taa_enabled", False))
        )
        if cache_eligible:
            from .anamnesis import render_sequence
            from ._canonical_json import canonical_json_bytes

            from ._map_scene_rasters import raster_content_hashes

            # This path-free discriminator isolates previous manifests for
            # different scenes. It is not the pixel identity: the shared scene
            # adapter keys owned height samples, IBL/resources and raster bytes.
            key_scene = copy.deepcopy(self.to_dict())
            raster_content = raster_content_hashes(self.recipe)
            if raster_content:
                key_scene["raster_content"] = raster_content
            for name in ("path", "directory", "filename"):
                key_scene["recipe"]["output"].pop(name, None)
            compiled = self._compiled_plan_for_current_recipe()
            frame = compiled.frame
            discriminator = canonical_json_bytes(
                {"scene": key_scene, "chronos_frame": frame.to_json()} if frame is not None else key_scene,
                error_context="MapScene cache directory discriminator",
            )
            scene_root = Path(cache) / hashlib.sha256(discriminator).hexdigest()[:16]
            sequence = render_sequence(self, frames=[0], cache=scene_root)
            native_result = getattr(sequence, "_scene_native_results", {}).get(0)
            if native_result is not None:
                report = self._finalize_native_result(str(target), compiled, native_result)
            else:
                # A validated cached terminal frame, a label-only update, or a
                # conservative fresh path has already produced these PNG bytes.
                # No native render ran here, but overlays still need this
                # image's projection: build the replayed frame before writing,
                # so a failure leaves neither a file nor a frame.
                backend, metadata, observed_report = getattr(sequence, "_scene_render_records", {}).get(0, (None, {}, None))
                replayed_backend = backend or "anamnesis-cache"
                replayed = self._replayed_frame(sequence.frame_blobs[0], compiled, replayed_backend)
                target_path = Path(str(target))
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_bytes(sequence.frame_blobs[0])
                report = observed_report or compiled.validation_report
                self.last_validation_report = report
                self.last_render_backend = replayed_backend
                self.last_render_metadata = metadata
                self.last_render_path = str(target)
                self.last_frame, self.last_terrain_params = replayed
                self.last_aov_frame = None
            self.last_render_metadata = dict(self.last_render_metadata or {})
            self.last_render_metadata.update({
                "compositing_mode": output.compositing_mode,
                "cache_hit": "frame.output" in sequence.cache_report.hits,
                "cache_report": sequence.cache_report.to_dict(),
                "frame_sha256": sequence.frame_hashes[0],
                "bypass_reason": sequence.bypass_reason,
            })
            return report

        from . import certificate as _certificate

        # Interactive frames own their complete native capture. Nesting it
        # under a Python capture would leave render_execution_report pointing
        # at a previous frame while the seam checks executed pass support.
        capture = (contextlib.nullcontext() if _mapscene_native_effects(self.recipe)
                   else _certificate._render_capture(
                       "python.map_scene.render", "mapscene.finalize", draw_calls=1))
        with capture:
            report = self._render_impl(
                path,
                emit_provenance=emit_provenance,
                provenance_signing_key=provenance_signing_key,
                **({"raster_recipe": raster_recipe} if raster_recipe is not None else {}),
                **({"categorical_history": history} if history is not None else {}),
            )
        if certificate:
            evidence = (self.last_render_metadata or {}).get("categorical_sampling")
            sha = _certificate._emit_current_render_certificate(
                certificate, **({"categorical_sampling": evidence} if evidence is not None else {}),
            )
            if sha is not None:
                self.last_render_metadata["certificate_payload_sha256"] = sha
        if cache is not None:
            self.last_render_metadata = dict(self.last_render_metadata or {})
            self.last_render_metadata.update(cache_hit=False, bypass_reason=bypass_reason)
        if history is not None:
            self._categorical_history_frame = history.current
            self._categorical_history_identity = history_identity
        return report

    def render_passes(
        self,
        passes: Sequence[RenderPassSpec] | None = None,
        inputs: Mapping[str, RenderPassInput] | None = None,
        path: str | None = None,
        *,
        certificate: "bool | str | os.PathLike[str]" = False,
        cache: "str | os.PathLike[str] | None" = None,
    ) -> ValidationReport:
        """Compose named RGBA snapshots, or replay the compiled bundle passes.

        Supply both ``passes`` and ``inputs`` to replace the recipe's pass
        specification. With neither, replay the frozen plan directly. With
        no configured passes, retain ordinary native ``render`` behavior,
        including ``certificate`` and ``cache`` controls. Composition rejects
        those native controls before changing the saved specification.
        """
        if (passes is None) != (inputs is None):
            raise ValueError("supply both passes and inputs, or neither for replay")
        self._clear_frame()
        output = self.recipe.output
        if passes is not None and inputs is not None:
            if not passes:
                raise ValueError("explicit passes must be nonempty; omit passes and inputs for replay")
            if output is None:
                raise ValueError("render passes require OutputSpec dimensions")
        if passes is None and not self.recipe.pass_specs:
            if certificate or cache is not None:
                return self.render(path, certificate=certificate, cache=cache)
            return self.render(path)
        if certificate or cache is not None:
            raise ValueError("render pass composition does not support native certificates or render cache")
        target = path or (output.path if output is not None else None)
        if not target:
            raise ValueError("MapScene.render_passes requires a render path or OutputSpec.path")
        if (output is None or output.format.lower() != "png" or output.hdr or output.aovs
                or output.bit_depth not in (8, 16)):
            raise ValueError("render pass composition supports 8/16-bit PNG without HDR or AOV exports")
        if passes is not None and inputs is not None:
            compile_passes(passes, inputs, (output.height, output.width), include_data=False)
            self.recipe.pass_specs = tuple(passes)
            self.recipe.pass_inputs = dict(inputs)
        compiled = self._compiled_plan_for_current_recipe()
        report = compiled.validation_report
        if report.render_blocked(self.render_policy):
            raise RuntimeError("MapScene.render_passes blocked by diagnostics")
        if compiled.render_passes_json is None:
            raise RuntimeError("compiled scene has no render pass specification")
        rgba = execute_passes(
            compiled.render_passes_json, (output.height, output.width), compiled.render_pass_inputs,
            compositing_mode=output.compositing_mode,
        )
        from .helpers.offscreen import save_png_deterministic

        target_path = Path(target)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        save_png_deterministic(target_path, rgba, bit_depth=output.bit_depth)
        self.last_render_path = str(target_path)
        self.last_render_backend = "python_ordered_rgba_composition"
        self.last_render_metadata = {
            "composition_backend": self.last_render_backend,
            "compositing_mode": output.compositing_mode,
            "pass_order": [item["name"] for item in json.loads(compiled.render_passes_json)["passes"]],
            "color_space": "srgb", "alpha_mode": "straight",
            "format": "png", "bit_depth": output.bit_depth,
        }
        return self._report_with_feature(report, "mapscene.render_passes", "supported")

    def _render_impl(
        self,
        path: str | None = None,
        *,
        emit_provenance: bool = False,
        provenance_signing_key: bytes | None = None,
        raster_recipe: "RasterRecipe | None" = None,
        categorical_history: _CategoricalRenderHistory | None = None,
    ) -> ValidationReport:
        output = self.recipe.output
        target = path or (output.path if output is not None else None)
        if not target:
            raise ValueError("MapScene.render requires a render path or OutputSpec.path")
        if output is not None and output.format.lower() == "geotiff":
            _require_mapscene_geotiff_grid(self.recipe)
        if emit_provenance:
            # VERITAS: opt-in emission of the (source_map.npy, provenance.json)
            # sibling artifacts next to the rendered PNG.
            if provenance_signing_key is None or len(provenance_signing_key) != 32:
                raise ValueError(
                    "emit_provenance=True requires provenance_signing_key: a "
                    "32-byte Ed25519 seed"
                )
        elif provenance_signing_key is not None:
            raise ValueError("provenance_signing_key requires emit_provenance=True")

        compiled = self._compiled_plan_for_current_recipe()
        report = compiled.validation_report
        self.last_validation_report = report
        if report.render_blocked(self.render_policy):
            if report.status == "warning" and self.render_policy == RenderFailurePolicy.FAIL_ON_WARNING:
                raise RuntimeError("MapScene.render blocked by warning diagnostics")
            raise RuntimeError("MapScene.render blocked by blocking diagnostics")

        if raster_recipe is None:
            native_result = _render_native_offscreen_result(
                self.recipe, compiled, emit_provenance=emit_provenance,
                **({"categorical_history": categorical_history} if categorical_history is not None else {}),
            )
        else:
            with raster_recipe._for_render(self.recipe) as resident:
                native_result = _render_native_offscreen_result(
                    self.recipe, compiled, resident_raster=resident,
                    resident_grid_shape=(raster_recipe.grid.height, raster_recipe.grid.width),
                )
                del resident
        if native_result is None:
            raise MapSceneNativeUnavailable(
                diagnostic_block(
                    layer="terrain",
                    reason="MapScene rendering requires the native offscreen terrain backend "
                    "(no renderable heightmap or no compatible GPU adapter); the deterministic "
                    "CPU placeholder output has been removed",
                    required_native=", ".join(required_native_symbols("terrain")),
                )
            )
        if categorical_history is not None:
            if native_result.aov_frame is None:
                raise RuntimeError("Native categorical rendering produced no history attachment")
            categorical_history.current = native_result.aov_frame
        return self._finalize_native_result(
            str(target), compiled, native_result,
            emit_provenance=emit_provenance, provenance_signing_key=provenance_signing_key,
        )

    def _publish_frame(
        self, rgba: Any, planes: Mapping[str, Any], native_result: _MapSceneNativeRenderResult, backend: str,
    ) -> None:
        """Retain this render's `MapSceneFrame` (called only after a successful publish)."""
        output = self.recipe.output
        requested = tuple(name for name in (output.aovs if output is not None else ()) if name in FRAME_PLANES)
        height, width = int(rgba.shape[0]), int(rgba.shape[1])
        projection = None
        # Only native TerrainRenderParams can project; a frame drawn from any
        # other params carries no projection (reading it raises explicitly).
        if callable(getattr(native_result.terrain_params, "project_terrain_points", None)):
            projection = TerrainFrameProjection(
                native_result.terrain_params, width=width, height=height,
                shared_frame=native_result.projection_shared_frame,
            )
        self.last_frame = MapSceneFrame(
            beauty=rgba,
            planes={name: planes[name] for name in requested},
            requested=requested,
            projection=projection,
            backend=backend,
        )
        self.last_aov_frame = native_result.aov_frame
        self.last_terrain_params = native_result.terrain_params

    def _replayed_frame(
        self, png_bytes: bytes, compiled: CompiledScenePlan, backend: str,
    ) -> tuple[MapSceneFrame, Any | None]:
        """The frame of a cache replay and its params: the published bytes and their projection.

        The projection is rebuilt exactly as a native render of this recipe
        builds it (same terrain samples, no-data floor, CHRONOS frame and
        internal render size), so it maps points onto the replayed pixels. A
        cacheable render requests no AOVs, so the frame has no planes.
        """
        from ._png import decode_png

        rgba = decode_png(bytes(png_bytes))  # always (H, W, 4) uint8
        params = _replayed_terrain_params(self.recipe, compiled)
        projection = None
        if callable(getattr(params, "project_terrain_points", None)):
            projection = TerrainFrameProjection(
                params, width=int(rgba.shape[1]), height=int(rgba.shape[0]),
                shared_frame=bool(_mapscene_native_effects(self.recipe))
                or _registered_screen_grid(self.recipe) is not None,
            )
        frame = MapSceneFrame(
            beauty=rgba, planes={}, requested=(), projection=projection, backend=str(backend), replayed=True,
        )
        return frame, (params if projection is not None else None)

    def _finalize_native_result(
        self, target: str, compiled: CompiledScenePlan, native_result: _MapSceneNativeRenderResult,
        *, emit_provenance: bool = False, provenance_signing_key: bytes | None = None,
    ) -> ValidationReport:
        """Publish observed native pixels using the ordinary metadata contract."""
        from .helpers.offscreen import save_png_deterministic
        report = compiled.validation_report
        self.last_validation_report = report
        target_path = Path(target)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        output = self.recipe.output
        sample_count = int(output.samples if output is not None else 1)
        rgba = native_result.rgba
        backend = "gpu_terrain"
        native_metadata = dict(native_result.metadata)
        aov_frame = native_result.aov_frame
        hdr_frame = native_result.hdr_frame
        # Read and check every requested plane before any file is written: a
        # requested plane the native frame lacks fails here, publishing nothing.
        aov_exports, frame_planes = _mapscene_frame_planes(self.recipe, rgba, aov_frame)
        aov_paths = _write_mapscene_aovs(
            target_path,
            self.recipe,
            rgba,
            aov_frame=aov_frame,
            require_native=backend == "gpu_terrain",
            arrays=aov_exports,
        )
        output_format = str(output.format if output is not None else "png").lower()
        bit_depth = int(output.bit_depth if output is not None else 8)
        output_grid = _mapscene_output_grid(self.recipe)
        if output_format == "geotiff":
            from .export import render_to_geotiff

            render_to_geotiff({"rgba": rgba, "grid": output_grid}, target_path, overwrite=True)
            self.last_render_path = str(target_path)
        elif output_format == "exr" or bool(output.hdr if output is not None else False):
            import numpy as np
            hdr_path = target_path if output_format == "exr" else target_path.with_suffix(".exr")
            if hdr_frame is not None:
                if native_result.hdr_overlay_mask is not None and np.any(native_result.hdr_overlay_mask):
                    from .terrain_materials import _linear
                    linear = np.asarray(hdr_frame.to_numpy_f32(), dtype=np.float32).copy()
                    linear = _resize_nearest_array(linear, rgba.shape[:2])
                    mask = native_result.hdr_overlay_mask
                    linear[mask, :3] = _linear(rgba[mask, :3].astype(np.float32) / 255.0)
                    linear[mask, 3] = rgba[mask, 3].astype(np.float32) / 255.0
                    _write_exr_array(hdr_path, linear, channel_prefix="beauty")
                else:
                    hdr_frame.save(str(hdr_path))
            else:
                _write_exr_array(hdr_path, rgba.astype(np.float32) / 255.0, channel_prefix="beauty")
            if output_format != "exr":
                save_png_deterministic(target_path, rgba, bit_depth=bit_depth)
                self.last_render_path = str(target_path)
            else:
                self.last_render_path = str(hdr_path)
        else:
            save_png_deterministic(target_path, rgba, bit_depth=bit_depth)
            self.last_render_path = str(target_path)
        self.last_render_backend = backend
        provenance_paths: dict[str, str] = {}
        if emit_provenance:
            # VERITAS: seal the frame's provenance and write the sibling
            # artifacts next to the rendered image. No silent fallback â€” a
            # render that could not produce the source map already raised.
            if native_result.source_map is None or native_result.contributing_tiles is None:
                raise RuntimeError(
                    "MapScene provenance emission produced no source map; "
                    "the native render path did not capture provenance"
                )
            import numpy as np

            import forge3d as f3d

            if not hasattr(f3d, "seal_provenance"):
                raise RuntimeError(
                    "MapScene provenance emission requires the native "
                    "forge3d.seal_provenance entrypoint"
                )
            manifest_bytes = bytes(
                f3d.seal_provenance(
                    native_result.source_map,
                    native_result.contributing_tiles,
                    provenance_signing_key,
                    # The exact published image bytes â€” target_path was
                    # already written above, so the seal binds what a
                    # verifier will read back from disk.
                    target_path.read_bytes(),
                )
            )
            source_map_path = target_path.with_name(f"{target_path.stem}.source_map.npy")
            manifest_path = target_path.with_name(f"{target_path.stem}.provenance.json")
            np.save(source_map_path, native_result.source_map)
            manifest_path.write_bytes(manifest_bytes)
            provenance_paths = {
                "source_map": str(source_map_path),
                "manifest": str(manifest_path),
            }
        metadata = {
            "samples_used": int(native_metadata.get("samples_used", 1)),
            "compositing_mode": output.compositing_mode if output is not None else "legacy",
            "target_samples": int(native_metadata.get("target_samples", sample_count)),
            "denoiser_used": str(native_metadata.get("denoiser_used", "none")),
            "aov_paths": aov_paths,
            "hdr": bool(output.hdr if output is not None else False),
            "format": output_format,
            "bit_depth": bit_depth,
            "aa_seed": _mapscene_aa_seed(self.recipe),
        }
        if output_grid is not None:
            metadata["georeference"] = output_grid.to_dict()
        for key in ("final_p95_delta", "converged_ratio", "adaptive"):
            if key in native_metadata:
                metadata[key] = native_metadata[key]
        for key in (
            "native_pipeline",
            "building_backend",
            "building_coordinate_space",
            "building_batch_count",
            "building_batch_ids",
            "building_protected_swatches",
            "physical_vector_backend",
            "building_roof_types",
            "building_shadow_model",
            "building_scatter_stats",
            "gltf_textured_backend",
            "gltf_textured_layer_count",
            "gltf_material_count",
            "gltf_primitive_count",
            "gltf_asset_ids",
            "gltf_layer_stages",
            "gltf_material_model",
            "terrain_geometry_backend",
            "terrain_geometry_mode",
            "clipmap_ring_count",
            "clipmap_ring_resolution",
            "clipmap_triangle_count",
            "clipmap_vertex_count",
            "clipmap_triangle_reduction_pct",
            "clipmap_terrain_extent_m",
            "clipmap_resident_height_bytes",
            "clipmap_source_height_bytes",
            "clipmap_bounded_memory",
            "clipmap_error",
            "material_vt_stats",
            "raster_overlay_backend",
            "raster_overlay_layer_count",
            "thematic_backend",
            "frame_color_source",
            "thematic_legend",
            "categorical_sampling",
            "raster_recipe_identity",
            "surface_visibility",
            "visibility_sampling",
            "denoiser_guide_coverage",
            "hdr_overlay_encoding",
            "class_boundary_rule",
            "material_shading",
            "vector_backend",
            "precise_vector_blend_mode",
            "point_cloud_backend",
            "point_cloud_edl_backend",
            "tiles3d_backend",
            "tiles3d_source_bytes",
            "cloud_shadow_backend",
            "cloud_shadow_coverage",
            "cloud_shadow_strength",
            "cloud_shadow_quality",
            "cloud_shadow_offset",
            "screen_space_backend",
            "screen_space_effects",
            "screen_space_ssao_intensity",
            "screen_space_ssgi_intensity",
            "screen_space_ssr_intensity",
            "screen_space_taa_temporal_alpha",
            "terrain_main_pass_ms",
            "offline_accumulation_ms",
            "timing_source",
        ):
            if key in native_metadata:
                metadata[key] = native_metadata[key]
        self.last_render_metadata = metadata
        report = self._report_with_feature(report, "mapscene.render_backend", "supported")
        water_settings = _mapscene_water_settings(self.recipe)
        if water_settings is not None and bool(water_settings.enabled):
            report = self._report_with_feature(report, "mapscene.water_mask", "supported")
        if int(metadata["samples_used"]) > 1 or sample_count > 1:
            report = self._report_with_feature(report, "mapscene.offline_accumulation", "supported")
        if aov_paths:
            report = self._report_with_feature(report, "mapscene.aov_export", "supported")
        if output_format == "exr" or bool(output.hdr if output is not None else False):
            report = self._report_with_feature(report, "mapscene.hdr_output", "supported")
        if bit_depth == 16 and output_format == "png":
            report = self._report_with_feature(report, "mapscene.render_png_16bit", "supported")
        if any(isinstance(layer, VectorOverlay) for layer in self.recipe.layers):
            report = self._report_with_feature(report, "mapscene.vector_composite", "supported")
        if metadata.get("raster_overlay_backend") == "native_terrain_uv":
            report = self._report_with_feature(report, "mapscene.raster_overlay_composite", "supported")
        if metadata.get("vector_backend") == "python_precise_raster":
            report = self._report_with_feature(report, "mapscene.vector_precise_raster_composite", "supported")
        if any(isinstance(layer, LabelLayer) for layer in self.recipe.layers):
            report = self._report_with_feature(report, "mapscene.label_composite", "supported")
        if any(isinstance(layer, BuildingLayer) for layer in self.recipe.layers):
            report = self._report_with_feature(report, "mapscene.building_composite", "supported")
        if metadata.get("building_backend") in {"native_instanced_mesh", "terrain_scatter_instanced_mesh"}:
            report = self._report_with_feature(report, "mapscene.building_gpu_mesh_composite", "supported")
        if metadata.get("gltf_textured_backend") == "mapscene_textured_landmark":
            report = self._report_with_feature(report, "gltf.textured_mapscene_render", "supported")
            report = self._report_with_feature(report, "buildings.textured_pbr", "underdeveloped")
        if metadata.get("gltf_textured_backend") == "native_cartographic_landmark":
            report = self._report_with_feature(report, "gltf.textured_mapscene_render", "supported")
            report = self._report_with_feature(report, "buildings.textured_pbr", "underdeveloped")
        if metadata.get("terrain_geometry_backend") == "clipmap_indexed_pbr":
            report = self._report_with_feature(report, "terrain.clipmap_indexed", "supported")
            report = self._report_with_feature(report, "terrain.clipmap_planner", "supported")
            report = self._report_with_feature(report, "terrain.clipmap_bounded_memory", "supported")
        if metadata.get("point_cloud_backend") == "native_oit_points":
            report = self._report_with_feature(report, "point_cloud.mapscene_render", "supported")
        if metadata.get("point_cloud_edl_backend") == "weighted_oit_depth_edl":
            report = self._report_with_feature(report, "point_cloud.edl", "supported")
        if metadata.get("tiles3d_backend") == "native_oit_geometry":
            report = self._report_with_feature(report, "tiles3d.mapscene_render", "supported")
        if metadata.get("native_pipeline", {}).get("execution_report") and metadata.get("cloud_shadow_backend") == "native_concordia":
            report = self._report_with_feature(report, "mapscene.cloud_shadows", "supported")
        screen_space_effects = (set(metadata.get("screen_space_effects") or ())
            if metadata.get("native_pipeline", {}).get("execution_report") else set())
        if screen_space_effects:
            report = self._report_with_feature(report, "mapscene.screen_space", "supported")
        if "ssao" in screen_space_effects:
            report = self._report_with_feature(report, "mapscene.ssao", "supported")
        if "ssgi" in screen_space_effects:
            report = self._report_with_feature(report, "mapscene.ssgi", "supported")
        if "ssr" in screen_space_effects:
            report = self._report_with_feature(report, "mapscene.ssr", "supported")
        if "taa" in screen_space_effects:
            report = self._report_with_feature(report, "mapscene.taa",
                "supported" if metadata.get("native_pipeline", {}).get("temporal_history_used",False) else "underdeveloped")
        if self.recipe.map_furniture is not None:
            report = self._report_with_feature(report, "mapscene.furniture_composite", "supported")
        render_feature = f"mapscene.render_{output_format}"
        report = self._report_with_feature(report, render_feature, "supported")
        # Last step: the frame describes a render whose outputs all published.
        self._publish_frame(rgba, frame_planes, native_result, backend)
        return report

    def _bundle_path(self, path: str | Path) -> Path:
        bundle_path = Path(path)
        if not bundle_path.suffix:
            bundle_path = bundle_path.with_suffix(".forge3d")
        return bundle_path

    def _bundle_manifest(self, checksums: Mapping[str, str]) -> Any:
        from .bundle import BUNDLE_VERSION, COMPOSITION_BUNDLE_VERSION, BundleManifest

        manifest = BundleManifest(
            version=COMPOSITION_BUNDLE_VERSION if self.recipe.pass_specs else BUNDLE_VERSION,
            name="mapscene_review",
            created_at="1970-01-01T00:00:00+00:00",
            description="Deterministic MapScene review bundle",
            checksums={key: checksums[key] for key in sorted(checksums)},
        )
        return manifest

    def _write_bundle_json(self, bundle_path: Path, rel_path: str, payload: Any, checksums: dict[str, str]) -> None:
        file_path = bundle_path / rel_path
        try:
            file_path.resolve().relative_to(bundle_path.resolve())
        except ValueError as exc:
            raise ValueError(f"Bundle output escapes bundle: {rel_path}") from exc
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with file_path.open("w", encoding="utf-8") as handle:
            json.dump(_json_safe(payload), handle, indent=2, sort_keys=True)
            handle.write("\n")
        checksums[rel_path.replace("\\", "/")] = hashlib.sha256(file_path.read_bytes()).hexdigest()

    def _label_source_payload(self, layer: LabelLayer, layer_id: str) -> dict[str, Any]:
        metadata = _metadata_dict(layer.metadata)
        source_reference = {
            "layer_id": layer_id,
            "source_id": str(metadata.get("source_id") or layer_id),
            "source_hash": _stable_hash(layer.labels or layer.plan or {}),
        }
        return {
            "kind": "mapscene_label_source",
            "layer_id": layer_id,
            "source_reference": source_reference,
            "labels": _sequence(layer.labels),
            "metadata": _metadata(layer.metadata),
        }

    def _source_payload(self, layer: Any, layer_id: str, layer_type: str) -> dict[str, Any]:
        if hasattr(layer, "to_dict") and callable(layer.to_dict):
            payload = layer.to_dict()
        else:
            payload = _json_safe(layer)
        metadata = _metadata_dict(getattr(layer, "metadata", None))
        source_value = getattr(layer, "path", None)
        if source_value is None:
            source_value = getattr(layer, "source", None)
        source_id = metadata.get("source_id") or source_value or layer_id
        result = {
            "kind": "mapscene_layer_source",
            "layer_id": layer_id,
            "layer_type": layer_type,
            "source_reference": {
                "layer_id": layer_id,
                "source_id": str(source_id),
                "source_hash": _stable_hash(payload),
            },
            "payload": payload,
            "metadata": _metadata(metadata),
        }
        if isinstance(layer, VectorOverlay):
            result["features"] = _sequence(layer.features)
            result["style"] = _metadata(layer.style)
        return result

    def save_bundle(self, path: str | Path) -> ValidationReport:
        names = []
        for layer in self.recipe.layers:
            raw_id = getattr(layer, "layer_id", getattr(layer, "name", "layer"))
            names.append(_bundle_layer_filename(_layer_id(layer, "layer") if raw_id is None else raw_id))
        if len({name.casefold() for name in names}) != len(names):
            raise ValueError("Bundle layer IDs collide as filenames")
        compiled = self._compiled_plan_for_current_recipe()
        report = self._report_with_feature(compiled.validation_report, "mapscene.save_bundle", "supported")
        bundle_path = self._bundle_path(path)
        bundle_path.mkdir(parents=True, exist_ok=True)
        checksums: dict[str, str] = {}

        recipe_payload = self.recipe.to_dict(include_pass_data=False)
        if self.recipe.pass_specs:
            from ._render_pass_bundle import write_snapshots

            write_snapshots(bundle_path, compiled.render_pass_inputs, checksums)
        self._write_bundle_json(bundle_path, "scene/mapscene_recipe.json", recipe_payload, checksums)

        from .recipe_manifest import manifest_to_json

        self._write_bundle_json(
            bundle_path,
            "scene/compiled_plan.json",
            json.loads(manifest_to_json(compiled.manifest)),
            checksums,
        )

        renderable = not report.render_blocked(self.render_policy)
        review_payload = {
            "kind": "mapscene_review_bundle",
            "schema": "forge3d.mapscene.review.v1",
            "renderable": renderable,
            "render_status": "ready_for_render" if renderable else "blocked_by_diagnostics",
            "recipe_hash": _stable_hash(recipe_payload),
            "validation_report_hash": _stable_hash(report.to_dict()),
            "camera": self.recipe.camera.to_dict(),
            "lighting": self.recipe.lighting.to_dict(),
            "output": self.recipe.output.to_dict() if self.recipe.output is not None else None,
            "map_furniture": self.recipe.map_furniture.to_dict() if self.recipe.map_furniture is not None else None,
            "supported_features": dict(report.supported_features or {}),
            "unsupported_features": dict(report.unsupported_features or {}),
            "supported_export_settings": {
                "bundle_schema": "forge3d.mapscene.review.v1",
                "label_plan_persistence": True,
                "output_formats": ["exr", "png"],
            },
            "compiled_label_plan_ids": sorted(compiled.label_plans),
            "source_layer_ids": [],
            "last_render_path": self.last_render_path,
            "last_render_backend": self.last_render_backend,
            "last_render_metadata": _metadata(self.last_render_metadata),
        }

        layer_source_ids = {"terrain"}
        self._write_bundle_json(
            bundle_path,
            "scene/layer_sources/terrain.json",
            self._source_payload(self.recipe.terrain, "terrain", "terrain_source"),
            checksums,
        )

        for layer in self.recipe.layers:
            layer_source_ids.add(_layer_id(layer, "layer"))
            layer_type = str(layer.to_dict().get("kind")) if hasattr(layer, "to_dict") else type(layer).__name__
            self._write_bundle_json(
                bundle_path,
                f"scene/layer_sources/{_bundle_layer_filename(_layer_id(layer, 'layer'))}.json",
                self._source_payload(layer, _layer_id(layer, "layer"), layer_type),
                checksums,
            )

        review_payload["source_layer_ids"] = sorted(layer_source_ids)
        self._write_bundle_json(bundle_path, "scene/mapscene_review.json", review_payload, checksums)

        for layer in self.recipe.layers:
            if isinstance(layer, LabelLayer) and _has_labels_or_plan(layer):
                layer_id = _layer_id(layer, "labels")
                plan = compiled.label_plans.get(layer_id)
                if plan is not None:
                    self._write_bundle_json(
                        bundle_path,
                        f"scene/label_plans/{_bundle_layer_filename(layer_id)}.json",
                        plan.to_dict(),
                        checksums,
                    )
                self._write_bundle_json(
                    bundle_path,
                    f"scene/label_sources/{_bundle_layer_filename(layer_id)}.json",
                    self._label_source_payload(layer, layer_id),
                    checksums,
                )

        from .bundle import SceneState

        state = SceneState(validation_report=report)
        self._write_bundle_json(bundle_path, "scene/state.json", state.to_dict(), checksums)

        manifest = self._bundle_manifest(checksums)
        with (bundle_path / "manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(manifest.to_dict(), handle, indent=2, sort_keys=True)
            handle.write("\n")

        self.last_bundle_path = str(bundle_path)
        return report


__all__ = [
    "RenderPassInput",
    "RenderPassSpec",
    "MapScene",
    "MapSceneNativeUnavailable",
    "MapSceneTextLayoutError",
    "CompiledScenePlan",
    "SceneRecipe",
    "TerrainSource",
    "RasterOverlay",
    "VectorOverlay",
    "FontAtlas",
    "FontFallbackRange",
    "TypographySettings",
    "LabelLayer",
    "PointCloudLayer",
    "Tiles3DLayer",
    "BuildingLayer",
    "MapSceneBuildingLayer",
    "MapFurnitureLayer",
    "OrbitCamera",
    "LightingPreset",
    "OutputSpec",
    "ReproducibilityProfile",
]
