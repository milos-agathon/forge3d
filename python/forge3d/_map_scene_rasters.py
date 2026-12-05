"""Raster source identity and terrain-UV preparation for MapScene."""
from __future__ import annotations
import contextlib
import hashlib
import io
import json
import struct
import tempfile
from contextlib import contextmanager
from pathlib import Path


def area_majority_layer(recipe):
    from .map_scene import RasterOverlay
    from .raster_style import CategoricalRasterStyle

    return next((layer for layer in recipe.layers if isinstance(layer, RasterOverlay)
                 and isinstance(layer.style, CategoricalRasterStyle)
                 and layer.style.display_sampling == "area_majority"), None)


def categorical_sampling_evidence(layer):
    return {
        "layer_id": str(layer.layer_id),
        "policy": "area_majority",
        "storage": categorical_storage(layer),
        "version": 38,
        "coverage": "valid original source cells independently at each level",
        "georeferenced_alignment": (
            "exact overlap for proven affine CRS operations; source-area quadrature for supported rotated "
            "WGS84 to Web Mercator footprints; adaptive source-coordinate coverage for smooth nonlinear "
            "footprints, including geographic and supported cylindrical source wraps, enclosed geographic poles, "
            "poles on polar stereographic cell boundaries, finite cylindrical latitude support, "
            "the EPSG:9840 orthographic horizon, spherical, polar, and supported oblate azimuthal equidistant rims, "
            "and spherical or ellipsoidal Lambert azimuthal equal-area rims, all with supported cylindrical sources, "
            "or geographic and Transverse Mercator sources with one verified regional datum operation. "
            "Geographic source grids crossing supported regional datum operations are partitioned in source "
            "coordinates, including forward shifts on supported local horizontal GeoTIFF grids. "
            "Ellipsoidal azimuthal equidistant footprints beyond the half-meridian have no coverage. "
            "Discontinuities use GDAL area-weighted warp."
        ),
        "tie_break": "lowest class ID",
        "priority_classes": list(layer.style.priority_classes),
        "priority_min_coverage": layer.style.priority_min_coverage,
        "priority_coverage_basis": "valid covered area",
        "level_selection": "floor(log2(max(1, screen-pixel footprint in base categorical cells)))",
        "nodata": "no valid coverage",
        "edge_blending": False,
    }


def categorical_storage(layer):
    storage = (layer.metadata or {}).get("categorical_storage", "resident")
    if storage not in ("resident", "streamed"):
        raise ValueError("categorical_storage must be 'resident' or 'streamed'")
    return storage


def raster_content_hashes(recipe):
    """Identify source bytes before cache lookup, including in-place edits."""
    from .map_scene import MapSceneNativeUnavailable, RasterOverlay
    from ._map_scene_validation import diagnostic_block
    from .raster_style import BivariateRasterStyle, CategoricalRasterStyle, raster_values_to_dict
    from .terrain_materials import TerrainMaterialStyle
    from .geospatial_materials import MaterialRasterStyle
    identities = []
    for layer in (recipe.terrain, *recipe.layers):
        if not isinstance(layer, RasterOverlay) and not isinstance(getattr(layer, "style", None), TerrainMaterialStyle):
            continue
        sources = [("primary", layer.path, layer.data)]
        if isinstance(layer.style, (TerrainMaterialStyle, MaterialRasterStyle)):
            sources.extend((f"texture:{material.name}:{texture.channel}", texture.resolved_path, None)
                           for material in layer.style.recipe.layers for texture in material.textures())
        if isinstance(layer.style, BivariateRasterStyle):
            sources.append(("secondary", layer.secondary_path, layer.secondary_data))
        for role, source_path, data in sources:
            try:
                digest = hashlib.sha256()
                categorical = isinstance(layer.style, CategoricalRasterStyle)
                if data is not None:
                    payload = raster_values_to_dict(data, exact_integers=categorical)
                    digest.update(json.dumps(payload, sort_keys=True, allow_nan=False,
                                             separators=(",", ":")).encode("utf-8"))
                else:
                    path = Path(source_path or "")
                    if layer.style is None and path.suffix.lower() not in {".png", ".tif", ".tiff"}:
                        raise ValueError("supported unstyled raster sources are PNG and GeoTIFF")
                    with path.open("rb") as source:
                        while chunk := source.read(io.DEFAULT_BUFFER_SIZE):
                            digest.update(chunk)
                identity = {"layer_id": getattr(layer, "layer_id", "terrain-material"), "sha256": digest.hexdigest()}
                expected = (layer.metadata or {}).get("observation_snapshot_sha256")
                if expected is not None and identity["sha256"] != expected:
                    raise ValueError("compiled observation raster snapshot was modified")
                if layer.style is not None:
                    identity["source"] = role
                if categorical and layer.style.display_sampling == "area_majority":
                    identity["categorical_sampling"] = categorical_sampling_evidence(layer)
                    if data is None and path.suffix.lower() in (".tif", ".tiff"):
                        # GeoTIFF file masks and PAM metadata can live beside the raster.
                        for suffix in (".msk", ".aux.xml"):
                            companion = path.with_name(path.name + suffix)
                            if companion.is_file():
                                companion_digest = hashlib.sha256()
                                with companion.open("rb") as source:
                                    while chunk := source.read(io.DEFAULT_BUFFER_SIZE):
                                        companion_digest.update(chunk)
                                identity[suffix] = companion_digest.hexdigest()
                if role == "primary" and isinstance(layer.style, MaterialRasterStyle) and layer.style.recipe.has_surface_channels:
                    # Cached frames made before ordered channel composition may
                    # have omitted the raster maps, even for identical inputs.
                    identity["channel_composition"] = 1
                identities.append(identity)
            except (OSError, ValueError, TypeError) as exc:
                source_name = f" {role}" if layer.style is not None else ""
                raise MapSceneNativeUnavailable([diagnostic_block(
                    layer=str(getattr(layer, "layer_id", "terrain-material")), reason=f"RasterOverlay{source_name} source is unavailable: {exc}",
                    required_native="readable RasterOverlay source",
                )]) from exc
    return identities


def _read_categorical_geotiff(path, *, alignment, unsupported_dtype=None):
    from .alignment import _require_rasterio
    from ._raster_sampling import read_band_validity
    from .raster_registration import geotiff_registration

    with _require_rasterio().open(path) as dataset:
        if unsupported_dtype is not None and dataset.dtypes not in {("int64",), ("uint64",)}:
            raise unsupported_dtype
        if dataset.count != 1:
            raise ValueError("shape_mismatch: thematic sources must be single-band")
        if alignment and dataset.crs is None:
            raise ValueError("source raster is missing CRS metadata")
        registration = geotiff_registration(dataset)
        values, valid = read_band_validity(dataset, 1, exact_integer_nodata=True)
        return {"array": values, "mask": valid}, registration, dataset.crs, dataset.transform


def categorical_overlay_indices(layer, target, target_registration, *, evidence=None):
    """Read exact IDs and validity before aligning dense palette indices."""
    import numpy as np

    from .map_scene import _is_geotiff_path, _thematic_source
    from ._categorical_coverage import aligned_priority_levels, categorical_crs, priority_rule
    from .raster_registration import pixel_registration, require_compatible_registration

    metadata = layer.metadata or {}
    declared = metadata.get("registration")
    info = None
    src_crs = src_transform = None
    geotiff = (layer.data is None and layer.path is not None
               and _is_geotiff_path(Path(layer.path)) and Path(layer.path).is_file())
    if geotiff and target is not None:
        source, stored, src_crs, src_transform = _read_categorical_geotiff(layer.path, alignment=True)
    else:
        from collections.abc import Mapping
        from .map_scene import _decoded_thematic_grid

        try:
            source = _thematic_source(layer.data, layer.path)
        except TypeError as exc:
            if not geotiff or not str(exc).startswith("UnsupportedDType:"):
                raise
            # Keep the native reader for its supported input types. Wide
            # integer files also work on matching grids without an affine.
            source, stored, _, _ = _read_categorical_geotiff(
                layer.path, alignment=False, unsupported_dtype=exc,
            )
        else:
            info = source.get("info") if isinstance(source, Mapping) else None
            stored = info.get("registration") if isinstance(info, Mapping) else None
            if target is not None and isinstance(info, Mapping):
                src_crs, src_transform = _decoded_thematic_grid(info)

    if stored is not None and declared is not None and pixel_registration(declared) != stored:
        raise ValueError("thematic raster registration differs from its declaration")
    registration = pixel_registration(stored if stored is not None else "area" if declared is None else declared)
    if target_registration is not None:
        require_compatible_registration(registration, target_registration, metadata.get("registration_conversion"))

    indices = layer.style._display_indices(source)
    if evidence is not None:
        source_grid = (
            indices.shape,
            registration,
            str(src_crs) if src_crs is not None else None,
            tuple(float(value) or 0.0 for value in src_transform[:6]) if src_transform is not None else None,
        )
        digest = hashlib.sha256(json.dumps(source_grid, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        digest.update(np.ascontiguousarray(indices, dtype="<u4"))
        evidence["source_sha256"] = digest.hexdigest()
        palette = json.dumps(list(layer.style.palette.items()), separators=(",", ":")).encode("utf-8")
        evidence["palette_sha256"] = hashlib.sha256(palette).hexdigest()
    priority, minimum = priority_rule(layer.style)

    def aligned():
        levels = list(aligned_priority_levels(indices, priority, minimum)) if priority else None
        return indices, levels

    if src_transform is None:
        return aligned()
    if info is not None and indices.shape != (info.get("height"), info.get("width")):
        raise ValueError("decoded thematic raster dimensions differ from its grid")

    from rasterio.crs import CRS
    from rasterio.warp import Resampling, reproject
    from .alignment import _affine_from_metadata

    dst_transform = _affine_from_metadata(target["transform"])
    shape = (target["height"], target["width"])
    nearest = layer.style.display_sampling == "nearest"
    parse_crs = CRS.from_user_input if nearest else categorical_crs
    source_crs = parse_crs(src_crs)
    terrain_crs = parse_crs(target["crs"])
    same_crs = source_crs == terrain_crs
    if indices.shape == shape and src_transform == dst_transform and same_crs:
        return aligned()
    warp = dict(src_transform=src_transform, src_crs=source_crs, dst_crs=terrain_crs)
    if nearest:
        destination = np.zeros(shape, dtype=np.uint32)
        reproject(indices, destination, dst_transform=dst_transform, resampling=Resampling.nearest, **warp)
        return destination, None
    from ._categorical_coverage import (
        DiscontinuousFootprint, affine_categorical_levels, affine_horizontal_crs, nonlinear_categorical_levels,
        rotated_web_mercator_categorical_levels, terrain_to_source_pixels,
    )

    crs_affine = None if same_crs else affine_horizontal_crs(terrain_crs, source_crs)
    if same_crs or crs_affine is not None:
        relative = terrain_to_source_pixels(src_transform, dst_transform, crs_affine=crs_affine)
        base, *mip_levels = affine_categorical_levels(indices, shape, relative, priority, minimum)
        return base, mip_levels
    if source_crs == CRS.from_epsg(4326) and (dst_transform.b or dst_transform.d):
        from affine import Affine

        mercator_crs = CRS.from_epsg(3857)
        mercator_frame = (1, 0, 0) if terrain_crs == mercator_crs else affine_horizontal_crs(terrain_crs, mercator_crs)
        if mercator_frame is not None:
            scale, x, y = map(float, mercator_frame)
            mercator_transform = Affine(scale, 0, x, 0, scale, y) * dst_transform
            covered = rotated_web_mercator_categorical_levels(
                indices, shape, src_transform, mercator_transform, priority, minimum,
            )
            if covered is not None:
                base, *mip_levels = covered
                return base, mip_levels
    try:
        base, *mip_levels = nonlinear_categorical_levels(
            indices, shape, src_transform, dst_transform, source_crs, terrain_crs, priority, minimum,
        )
    except DiscontinuousFootprint:
        base, *mip_levels = _warp_categorical_pyramid(indices, shape, dst_transform, warp, priority, minimum)
    return base, mip_levels


def _footprint_spans(length, block):
    whole, remainder = divmod(length, block)
    if whole:
        yield slice(0, whole), 0, block
    if remainder:
        yield slice(whole, whole + 1), whole * block, remainder


def _warp_categorical_pyramid(indices, shape, transform, warp, priority, minimum):
    """Warp binary class coverage from the original grid for each terrain level."""
    import numpy as np
    from affine import Affine
    from rasterio.warp import Resampling, reproject

    height, width = shape
    classes = np.unique(indices)
    classes = classes[classes != 0]  # Coverage from nodata casts no vote.
    for level in range((max(shape) - 1).bit_length() + 1):
        block = 1 << level
        result = np.zeros(((height + block - 1) // block, (width + block - 1) // block), dtype=np.uint32)
        # Use smaller edge footprints so source outside the terrain cannot vote.
        for rows, y, dy in _footprint_spans(height, block):
            for columns, x, dx in _footprint_spans(width, block):
                tile = result[rows, columns]
                affine = transform * Affine.translation(x, y) * Affine.scale(dx, dy)
                best = np.zeros(tile.shape, dtype=np.float64)
                coverage = np.empty_like(best)
                for class_index in classes:
                    # Zeros are valid: normalizing all classes by the same support
                    # preserves their area ordering. Sorted indices retain lowest-ID ties.
                    coverage.fill(0)
                    reproject((indices == class_index).astype(np.uint8), coverage,
                              dst_transform=affine, resampling=Resampling.average, **warp)
                    better = coverage > best
                    best[better] = coverage[better]
                    tile[better] = class_index
                if priority:
                    valid = np.zeros_like(best)
                    reproject((indices != 0).astype(np.uint8), valid, dst_transform=affine,
                              resampling=Resampling.average, **warp)
                    # Overwrite lower priorities first so the listed first wins.
                    for class_index in reversed(priority):
                        coverage.fill(0)
                        reproject((indices == class_index).astype(np.uint8), coverage, dst_transform=affine,
                                  resampling=Resampling.average, **warp)
                        covered = (coverage > 0) & (valid > 0)
                        coverage[covered] /= valid[covered]
                        tile[covered & (coverage >= minimum)] = class_index
        yield result


def raster_route_blocks(recipe):
    """Reject raster stacks whose order the single thematic pass cannot preserve."""
    from .map_scene import RasterOverlay, VectorOverlay
    from ._map_scene_validation import diagnostic_block
    layers = [layer for layer in recipe.layers if isinstance(layer, RasterOverlay)]
    styled = [layer for layer in layers if layer.style is not None]
    from .terrain_materials import TerrainMaterialStyle
    from .geospatial_materials import MaterialRasterStyle
    from .raster_style import CategoricalRasterStyle
    categorical = area_majority_layer(recipe)
    for layer in layers:
        if (layer.metadata or {}).get("categorical_storage") == "streamed" and layer is not categorical:
            return [diagnostic_block(
                layer=str(layer.layer_id),
                reason="streamed categorical storage requires a CategoricalRasterStyle with area_majority sampling",
                required_native="terrain categorical VT albedo",
            )]
    if categorical is not None:
        from ._map_scene_materials import physical_vector
        physical_drapes = any(isinstance(layer, VectorOverlay) and physical_vector(layer) for layer in recipe.layers)
        if len(layers) != 1 or isinstance(recipe.terrain.style, TerrainMaterialStyle) or physical_drapes:
            return [diagnostic_block(
                layer=str(categorical.layer_id),
                reason="area-majority display sampling requires a single thematic raster without a material drape stack",
                required_native="one-shot terrain categorical raster",
            )]
    if (styled and len(styled) == len(layers) and
        any(isinstance(layer.style, MaterialRasterStyle) for layer in styled) and
        all(isinstance(layer.style, (TerrainMaterialStyle, MaterialRasterStyle, CategoricalRasterStyle)) for layer in styled)):
        return []  # Explicit C01 aligned, ordered colour stack.
    if len(styled) > 1 or (styled and len(styled) != len(layers)):
        return [diagnostic_block(
            layer=str(layer.layer_id),
            reason="native terrain supports one styled RasterOverlay or an ordered unstyled raster stack; "
                   "mixed styled/unstyled overlays cannot preserve recipe order",
            required_native="separate thematic and terrain-UV raster passes",
        ) for layer in layers]
    return []


def _overlay_in_terrain_uv(layer, recipe, shape):
    import numpy as np
    from .map_scene import (_load_native_raster_overlay, _terrain_alignment_grid,
                            _terrain_scene_diagonal, _raster_to_rgba8, _uses_linear_compositing)
    from ._map_scene_common import _metadata_dict, _same_crs
    from ._rgba_composite import RgbaLayer, to_linear_premultiplied
    from .raster_registration import (
        geotiff_registration, pixel_registration, require_compatible_registration,
    )
    path = Path(layer.path or '')
    metadata = _metadata_dict(layer.metadata)
    linear_light = _uses_linear_compositing(recipe)
    grid = _terrain_alignment_grid(recipe.terrain, target_crs=recipe.target_crs or recipe.terrain.crs,
                                   fallback_shape=shape)
    if path.suffix.lower() in {'.tif', '.tiff'}:
        if grid is None:
            raise ValueError('GeoTIFF draping requires a georeferenced terrain grid')
        from .alignment import _require_rasterio, _affine_from_metadata, _resampling_method
        rasterio = _require_rasterio()
        from rasterio.warp import reproject
        expected = metadata.get("observation_snapshot_sha256")
        with contextlib.ExitStack() as stack:
            if expected is None:
                source = stack.enter_context(rasterio.open(path))
            else:
                # The compiler's single-file snapshot excludes external masks
                # and PAM overrides. Verify the exact bytes being decoded.
                payload = path.read_bytes()
                if hashlib.sha256(payload).hexdigest() != expected:
                    raise ValueError("compiled observation raster snapshot was modified")
                memory = stack.enter_context(rasterio.MemoryFile(payload))
                source = stack.enter_context(memory.open())
            if source.crs is None:
                raise ValueError('GeoTIFF draping requires source CRS metadata')
            source_registration = geotiff_registration(source)
            if "registration" in metadata and pixel_registration(metadata["registration"]) != source_registration:
                raise ValueError("GeoTIFF drape registration differs from its declaration")
            require_compatible_registration(
                source_registration, grid["registration"], metadata.get("registration_conversion"),
            )
            raw = source.read()
            valid = np.min(source.read_masks(), axis=0) > 0
            if not np.isfinite(raw[:, valid]).all():
                raise ValueError('raster source contains non-finite valid samples')
            rgba = _raster_to_rgba8(np.moveaxis(raw, 0, -1), valid)
            # Preserve both nodata and source footprint even for opaque RGB input.
            rgba[..., 3] = np.minimum(rgba[..., 3], source.dataset_mask())
            if linear_light:
                working = to_linear_premultiplied(RgbaLayer(rgba, "srgb", "straight"))
                filtered = np.zeros((4, *shape), dtype=np.float64)
                transform = _affine_from_metadata(grid["transform"])
                method = _resampling_method(str(metadata.get("alignment_resampling") or metadata.get("resampling") or "nearest"))
                for band, destination in enumerate(filtered):
                    reproject(working.data[..., band], destination, src_transform=source.transform,
                              src_crs=source.crs, dst_transform=transform, dst_crs=grid["crs"],
                              src_nodata=None, init_dest_nodata=False, resampling=method)
                filtered[3] = np.clip(filtered[3], 0.0, 1.0)
                np.clip(filtered[:3], 0.0, filtered[3], out=filtered[:3])
                return RgbaLayer(np.moveaxis(filtered, 0, -1), "linear", "premultiplied")
            output = np.zeros((*shape, 4), dtype=np.uint8)
            # GDAL can move a valid zero byte to 1 when it coincides with the
            # destination nodata value. Warp into a floating-point band so its
            # nodata adjustment stays below one byte, then quantize explicitly.
            band_output = np.zeros(shape, dtype=np.float32)
            for band in range(4):
                band_output.fill(0)
                reproject(rgba[..., band], band_output, src_transform=source.transform,
                          src_crs=source.crs, dst_transform=_affine_from_metadata(grid['transform']),
                          dst_crs=grid['crs'], src_nodata=None, dst_nodata=0,
                          resampling=_resampling_method(str(metadata.get('alignment_resampling') or metadata.get('resampling') or 'nearest')))
                output[..., band] = np.clip(np.rint(band_output), 0, 255).astype(np.uint8)
            return output
    if not _same_crs(layer.crs, recipe.target_crs or recipe.terrain.crs):
        raise ValueError('PNG draping requires the terrain CRS; use a georeferenced GeoTIFF for reprojection')
    if grid is not None:
        require_compatible_registration(
            pixel_registration(metadata.get("registration", "area")),
            grid["registration"], metadata.get("registration_conversion"),
        )
    rgba = _load_native_raster_overlay(layer)
    if rgba is None:
        raise ValueError('raster source is missing, unreadable, or unsupported')
    working = to_linear_premultiplied(RgbaLayer(rgba, "srgb", "straight")) if linear_light else None
    bounds = metadata.get('bounds')
    if bounds is None:
        if metadata.get('transform') is not None or metadata.get('geotransform') is not None:
            raise ValueError('PNG transform requires explicit bounds; use GeoTIFF for affine reprojection')
        from .map_scene import _resize_nearest_array, _resize_nearest_rgba
        if working is not None:
            return RgbaLayer(_resize_nearest_array(working.data, shape), "linear", "premultiplied")
        return _resize_nearest_rgba(rgba, shape)
    bounds = np.asarray(bounds, dtype=np.float64)
    if bounds.shape != (4,) or not np.isfinite(bounds).all() or np.any(bounds[2:] <= bounds[:2]):
        raise ValueError('raster bounds must be finite [west, south, east, north] with positive extent')
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    if grid is not None:
        from .alignment import _affine_from_metadata
        transform = _affine_from_metadata(grid['transform'])
        east, north = transform * (xx + 0.5, yy + 0.5)
    else:
        span = max(1.0, _terrain_scene_diagonal(recipe.terrain))
        east = (xx / max(shape[1] - 1, 1) - 0.5) * span
        north = (0.5 - yy / max(shape[0] - 1, 1)) * span
    u = (east - bounds[0]) / (bounds[2] - bounds[0])
    v = (bounds[3] - north) / (bounds[3] - bounds[1])
    inside = (u >= 0.0) & (u < 1.0) & (v >= 0.0) & (v < 1.0)
    col = np.clip(np.floor(u * rgba.shape[1]).astype(np.int64), 0, rgba.shape[1] - 1)
    row = np.clip(np.floor(v * rgba.shape[0]).astype(np.int64), 0, rgba.shape[0] - 1)
    output = (working.data if working is not None else rgba)[row, col].copy()
    output[~inside] = 0
    return RgbaLayer(output, "linear", "premultiplied") if working is not None else output


@contextmanager
def terrain_raster_drape(recipe, heightmap):
    """Keep the composed UV albedo input alive through native draw."""
    import numpy as np
    from .map_scene import MapSceneNativeUnavailable, RasterOverlay, _uses_linear_compositing
    from ._map_scene_validation import diagnostic_block
    from ._native import get_native_module
    from ._rgba_composite import RgbaLayer, over, to_linear_premultiplied
    from .helpers.offscreen import save_png_deterministic
    blocks = raster_route_blocks(recipe)
    if blocks:
        raise MapSceneNativeUnavailable(blocks)
    layers = [layer for layer in recipe.layers if isinstance(layer, RasterOverlay) and layer.style is None]
    if not layers:
        yield None, 0
        return
    raster_content_hashes(recipe)
    shape = heightmap.shape
    linear_light = _uses_linear_compositing(recipe)
    dtype = np.float64 if linear_light else np.float32
    native = get_native_module()
    reserve = getattr(native, '_reserve_label_depth_host_allocation', None)
    if not callable(reserve):
        raise MapSceneNativeUnavailable([diagnostic_block(
            layer=str(layers[0].layer_id), reason='native host allocation tracking is unavailable',
            required_native='terrain-UV raster drape host allocation tracking')])
    # Reserve the simultaneous RGBA blend buffers and the affine/bounds grid
    # temporaries before allocating them. This uses the existing native host
    # budget, and derives bytes from array shapes/dtypes rather than a new cap.
    grid_bytes = int(np.prod(shape)) * (
        6 * 4 * np.dtype(dtype).itemsize +      # source-over/rounding temporaries
        np.dtype(np.float32).itemsize +        # GeoTIFF reprojection band
        8 * np.dtype(np.float64).itemsize +    # XY, UV, indices, affine temporaries
        2 * 4 * np.dtype(np.uint8).itemsize + np.dtype(np.bool_).itemsize)
    reservation = reserve(grid_bytes, 'mapscene.terrain_uv_raster')
    try:
        accum = np.zeros((*shape, 4), dtype=dtype)
        working = RgbaLayer(accum, "linear", "premultiplied") if linear_light else None
        for layer in layers:
            try:
                # Read dimensions without decoding; account for the source
                # pixels as well as the destination grid before a large decode.
                path = Path(layer.path)
                if path.suffix.lower() == '.png':
                    # PNG's signature and IHDR dimensions occupy 24 bytes;
                    # use the format header without adding a Pillow dependency.
                    with path.open('rb') as header_file:
                        header = header_file.read(24)
                    if len(header) != 24 or header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR':
                        raise ValueError('invalid PNG header')
                    width, height = struct.unpack('>II', header[16:24])
                    if not width or not height:
                        raise ValueError('PNG dimensions must be positive')
                    source_bytes = width * height * 4 * (
                        2 * np.dtype(np.uint16).itemsize + 2 * np.dtype(np.uint8).itemsize) + height
                else:
                    from .alignment import _require_rasterio
                    with _require_rasterio().open(path) as header:
                        width, height = header.width, header.height
                        source_bytes = width * height * (
                            sum(np.dtype(dtype).itemsize for dtype in header.dtypes) +
                            4 * header.count * np.dtype(np.float32).itemsize + 2 * 4)
                if linear_light:
                    # The source conversion keeps float RGBA, decode and
                    # premultiplication temporaries alive at the same time.
                    source_bytes += width * height * 3 * 4 * np.dtype(dtype).itemsize
                source_reservation = reserve(int(source_bytes), 'mapscene.terrain_uv_raster.source')
                try:
                    source = _overlay_in_terrain_uv(layer, recipe, shape)
                finally:
                    source_reservation.close()
                opacity = float(layer.opacity)
                if not np.isfinite(opacity):
                    raise ValueError('raster opacity must be finite')
                opacity = np.clip(opacity, 0.0, 1.0)
                if working is not None:
                    working = over(to_linear_premultiplied(source, coverage=opacity), working)
                else:
                    _blend_drape_legacy(accum, source, opacity)
            except Exception as exc:
                raise MapSceneNativeUnavailable([diagnostic_block(
                    layer=str(layer.layer_id), reason=f'RasterOverlay cannot be aligned to terrain UV: {exc}',
                    required_native='readable, aligned RasterOverlay source')]) from exc
        with tempfile.TemporaryDirectory(prefix='forge3d-terrain-drape-') as directory:
            if working is not None:
                # Private transfer to the filterable RGBA16F texture. Keep the
                # existing file snapshot and cache identity path, with no sRGB8
                # round trip between the CPU and GPU compositors.
                path = Path(directory) / 'albedo.rgba16f'
                height, width = working.shape[:2]
                with path.open('wb') as stream:
                    stream.write(struct.pack('<II', width, height))
                    working.data.astype('<f2').tofile(stream)
            else:
                np.divide(accum[..., :3], accum[..., 3:4], out=accum[..., :3], where=accum[..., 3:4] > 0.0)
                rgba = np.clip(np.rint(accum * 255.0), 0, 255).astype(np.uint8)
                path = Path(directory) / 'albedo.png'
                save_png_deterministic(path, rgba)
            yield str(path), len(layers)
    finally:
        reservation.close()


def _blend_drape_legacy(accum, pixels, opacity):
    import numpy as np

    source = pixels.astype(np.float32) / 255.0
    alpha = source[..., 3:4] * opacity
    accum[..., :3] = source[..., :3] * alpha + accum[..., :3] * (1.0 - alpha)
    accum[..., 3:4] = alpha + accum[..., 3:4] * (1.0 - alpha)


@contextmanager
def material_surface_maps(recipe):
    """Keep recipe-composed data images alive through the existing native draw."""
    from dataclasses import replace
    from collections.abc import Mapping
    import numpy as np
    from .raster_style import _single
    from .terrain_materials import TerrainMaterialStyle, _channel_rgba
    from .geospatial_materials import MaterialRasterStyle
    from .map_scene import RasterOverlay, _load_raw_heightmap, _thematic_source
    from .helpers.offscreen import save_png_deterministic
    ground = recipe.terrain.style
    ground = ground if isinstance(ground, TerrainMaterialStyle) else None
    rasters = [layer for layer in recipe.layers if isinstance(layer, RasterOverlay)
               and isinstance(layer.style, MaterialRasterStyle)]
    if ground is None and not rasters:
        yield recipe
        return
    channel_rasters = [layer for layer in rasters if layer.style.recipe.has_surface_channels]
    metadata = dict(recipe.terrain.metadata or {})
    legacy = metadata.get("material_maps") or metadata.get("materials")
    ground_has_channels = ground is not None and ground.recipe.has_surface_channels
    if legacy and (ground_has_channels or channel_rasters):
        raise ValueError("recipe surface channels and legacy material_maps are competing sources")

    channels = {}
    if ground_has_channels or channel_rasters:
        heights = _load_raw_heightmap(recipe.terrain)
    if ground_has_channels:
        prepared = ground.prepare(heights)
        # The base terrain map already supplies the native default over its grid.
        for name, data in (("normal", prepared.normals), ("roughness", prepared.roughness)):
            if data is not None:
                channels[name] = data, np.ones(data.shape[:2], dtype=bool)
    if channel_rasters:
        grid = ground.grid if ground is not None else rasters[0].style.grid
        for layer in channel_rasters:
            style = layer.style
            values = _single(_thematic_source(layer.data, layer.path))
            if style.grid != grid or values.shape != heights.shape:
                raise ValueError(f"raster {layer.layer_id!r} surface channels must match the terrain grid")
            valid = np.isfinite(values)
            if style.elevations is not None:
                valid &= np.isfinite(style.elevations)
            if not valid.any():
                continue
            normals, roughness = style.channels(values)
            for name, data in (("normal", normals), ("roughness", roughness)):
                if data is None:
                    continue
                if name in channels:
                    under, under_valid = channels[name]
                    selected = valid[..., None] if data.ndim == 3 else valid
                    data = np.where(selected, data, under)
                    channels[name] = data, valid | under_valid
                else:
                    channels[name] = data, valid

    masks = [valid for _, valid in channels.values()]
    mask = masks[0] if masks else None
    if mask is not None and any(not np.array_equal(mask, other) for other in masks[1:]):
        raise ValueError("normal and roughness channels have different coverage; the shared native material mask requires equal coverage")

    with tempfile.TemporaryDirectory(prefix="forge3d-material-channels-") as directory:
        maps = dict(legacy) if isinstance(legacy, Mapping) else {}
        maps.setdefault("physical_normals", True)
        for name, (data, _) in channels.items():
            if name == "normal":
                # Authoring/export: +X east, OpenGL +G north, +Z outward.
                # build_tbn in terrain_pbr_pom uses a south-facing bitangent.
                # Convert only at this native boundary, leaving exchange intact.
                data = data.copy()
                data[..., 1] *= -1
            rgba = _channel_rgba(name, data)
            path = Path(directory) / (name + ".png")
            save_png_deterministic(path, rgba)
            maps[name + "_path"] = str(path)
        if mask is not None and not mask.all():
            path = Path(directory) / "mask.png"
            save_png_deterministic(path, _channel_rgba("roughness", mask))
            maps["mask_path"] = str(path)
        metadata["material_maps"] = maps
        yield replace(recipe, terrain=replace(recipe.terrain, metadata=metadata))
