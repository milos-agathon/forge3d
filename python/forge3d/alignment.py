"""CRS and geotransform alignment helpers for MapScene recipes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ._checks import reject_if as _reject_if
from ._map_scene_common import _layer_id, _same_crs, _stable_hash
from .crs import transform_coords
from ._raster_sampling import output_nodata, read_band_validity
from .raster_registration import (
    PixelRegistration, RegistrationConversion, geotiff_registration,
    pixel_registration, require_compatible_registration,
)


def _is_point(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) >= 2


def _plain_position(point: Any) -> bool:
    # Batching reads several positions before the first projection. Retain
    # scalar error order for malformed inputs, conversion hooks and integers
    # that could overflow float() (including trailing Z or M values).
    return (
        type(point) in (list, tuple) and len(point) >= 2
        and all(type(v) is float or (type(v) is int and v.bit_length() < 1024) for v in point)
    )


def _plain_point_feature(feature: Any) -> bool:
    geometry = feature.get("geometry") if type(feature) is dict else None
    return (
        type(geometry) is dict
        and type(geometry.get("type")) is str and geometry["type"] == "Point"
        and _plain_position(geometry.get("coordinates"))
    )


def _position_batches(values):
    # Bound temporary XY arrays independently of the size of the input.
    size = 4096
    for start in range(0, len(values), size):
        yield values[start:start + size]


def _transform_points(points: Sequence[Any], from_crs: str, to_crs: str) -> list[list[float]]:
    xy = np.asarray([[float(point[0]), float(point[1])] for point in points], dtype=np.float64)
    transformed = transform_coords(xy, from_crs, to_crs)
    result: list[list[float]] = []
    for source, target in zip(points, transformed):
        item = [float(target[0]), float(target[1])]
        if len(source) > 2:
            item.extend(float(value) for value in source[2:])
        result.append(item)
    return result


def transform_geometry(geometry: Mapping[str, Any], from_crs: str, to_crs: str) -> dict[str, Any]:
    """Transform a GeoJSON-like Point, LineString, or Polygon geometry."""

    geometry_type = str(geometry.get("type", ""))
    if geometry_type == "GeometryCollection":
        return {**geometry, "geometries": [transform_geometry(g, from_crs, to_crs)
                                           for g in geometry.get("geometries", [])]}
    depths = {"Point": 0, "MultiPoint": 1, "LineString": 1,
              "MultiLineString": 2, "Polygon": 2, "MultiPolygon": 3}
    if geometry_type not in depths:
        raise ValueError(f"Unsupported geometry type: {geometry_type}")

    def transform(value, depth):
        if depth == 0:
            _reject_if(not _is_point(value), "Invalid geometry position")
            return _transform_points([value], from_crs, to_crs)[0]
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise ValueError("Invalid geometry coordinates")
        if (depth == 1 and type(value) in (list, tuple) and len(value) > 1
                and type(from_crs) is str and type(to_crs) is str
                and all(_plain_position(point) for point in value)):
            result = []
            for batch in _position_batches(value):
                result.extend(_transform_points(batch, from_crs, to_crs))
            return result
        return [transform(child, depth - 1) for child in value]

    return {**geometry, "coordinates": transform(geometry.get("coordinates"), depths[geometry_type])}


def transform_features(
    features: Sequence[Mapping[str, Any]],
    from_crs: str,
    to_crs: str,
) -> list[dict[str, Any]]:
    """Transform GeoJSON-like feature geometries into ``to_crs``."""

    transformed_features = []
    if (type(features) in (list, tuple) and len(features) > 1
            and type(from_crs) is str and type(to_crs) is str
            and all(_plain_point_feature(feature) for feature in features)):
        for batch in _position_batches(features):
            points = [feature["geometry"]["coordinates"] for feature in batch]
            projected = _transform_points(points, from_crs, to_crs)
            for feature, point in zip(batch, projected, strict=True):
                geometry = {**feature["geometry"], "coordinates": point}
                transformed_features.append({**feature, "geometry": geometry})
        return transformed_features

    for feature in features or ():
        item = dict(feature)
        geometry = item.get("geometry")
        if isinstance(geometry, Mapping):
            item["geometry"] = transform_geometry(geometry, from_crs, to_crs)
        transformed_features.append(item)
    return transformed_features


def _require_rasterio() -> Any:
    try:
        import rasterio
    except Exception as exc:  # pragma: no cover - exercised only without optional dep
        raise ImportError(
            "rasterio is required for raster alignment. "
            "Install with: pip install rasterio (or pip install 'forge3d[raster]')."
        ) from exc
    if getattr(rasterio, "__forge3d_stub__", False):
        raise ImportError(
            "rasterio is required for raster alignment. "
            "Install with: pip install rasterio (or pip install 'forge3d[raster]')."
        )
    return rasterio


def _resampling_method(name: str) -> Any:
    _require_rasterio()
    from rasterio.enums import Resampling

    key = str(name or "nearest").lower()
    aliases = {"bilinear": "bilinear", "nearest": "nearest", "mode": "mode", "cubic": "cubic"}
    _reject_if(key not in aliases, "resampling must be one of: nearest, bilinear, cubic, mode")
    return getattr(Resampling, aliases[key])


def _affine_to_metadata(transform: Any) -> list[float]:
    return [float(value) for value in transform.to_gdal()]


def _affine_from_metadata(value: Any) -> Any:
    from affine import Affine

    if isinstance(value, Affine):
        return value
    if isinstance(value, Mapping):
        if "transform" in value:
            return _affine_from_metadata(value["transform"])
        if "geotransform" in value:
            return _affine_from_metadata(value["geotransform"])
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        values = [float(item) for item in value]
        if len(values) == 6:
            return Affine.from_gdal(*values)
        if len(values) >= 9:
            return Affine(values[0], values[1], values[2], values[3], values[4], values[5])
    raise ValueError("target grid requires an Affine transform or a 6-value GDAL geotransform")


def _grid_shape(grid: Mapping[str, Any]) -> tuple[int, int]:
    if "height" in grid and "width" in grid:
        return int(grid["height"]), int(grid["width"])
    shape = grid.get("shape")
    if isinstance(shape, Sequence) and not isinstance(shape, (str, bytes)) and len(shape) >= 2:
        return int(shape[0]), int(shape[1])
    raise ValueError("target grid requires height/width or shape")


def _grid_metadata(crs: Any, transform: Any, width: int, height: int, nodata: Any = None,
                   *, registration: PixelRegistration = "area") -> dict[str, Any]:
    return {
        "crs": str(crs) if crs is not None else None,
        "width": int(width),
        "height": int(height),
        "geotransform": _affine_to_metadata(transform),
        "resolution": [abs(float(transform.a)), abs(float(transform.e))],
        "nodata": nodata,
        "registration": registration,
    }


def _warp_band(values, valid, destination, *, src_transform, src_crs, dst_transform,
               dst_crs, method, nodata):
    """Warp continuous values and support using identical kernel coordinates."""
    from rasterio.warp import reproject
    kwargs = dict(src_transform=src_transform, src_crs=src_crs,
                  dst_transform=dst_transform, dst_crs=dst_crs,
                  resampling=_resampling_method(method))
    if valid.all() or str(method).lower() in ("nearest", "mode"):
        scratch = values if valid.all() else np.where(valid, values, np.nan)
        # Coverage determines padding. Passing a finite destination marker here
        # lets GDAL perturb a real value that rounds onto that marker.
        reproject(scratch, destination, src_nodata=None if valid.all() else np.nan,
                  init_dest_nodata=False, **kwargs)
        # Distinguish real zero values (including integer imagery) from padding.
        weight = np.zeros(destination.shape, np.float64)
        reproject(valid.astype(np.float64), weight, dst_nodata=0, **kwargs)
        covered = weight >= 0.5
        destination[~covered] = nodata
        return covered
    weight = np.zeros(destination.shape, np.float64)
    total = np.zeros_like(weight)
    reproject(valid.astype(np.float64), weight, dst_nodata=0, **kwargs)
    reproject(np.where(valid, values, 0).astype(np.float64), total, dst_nodata=0, **kwargs)
    covered = weight >= 0.5
    result = total[covered] / weight[covered]
    if np.issubdtype(destination.dtype, np.integer):
        limits = np.iinfo(destination.dtype)
        result = np.clip(np.rint(result), limits.min, limits.max)
    destination.fill(nodata)
    destination[covered] = result
    return covered


def _verify_written_validity(rasterio, path, expected):
    with rasterio.open(path) as written:
        for _, window in written.block_windows(1):
            actual = np.ones((int(window.height), int(window.width)), dtype=bool)
            for band in written.indexes:
                _, valid = read_band_validity(written, band, window=window)
                actual &= valid
            if not np.array_equal(actual, expected[window.toslices()]):
                raise ValueError(f"GeoTIFF validity changed after writing {path} at {window}")


def _aligned_raster_result(
    rasterio, src, destination, validity, *, target_crs, transform, nodata,
    registration, resampling, output_path, registration_change=None,
):
    """Package the aligned grid and, if requested, verify its persisted mask."""
    height, width = destination.shape[-2:]
    dem = destination.ndim == 2  # DEM reprojection returns band one as float32.
    band_count = 1 if dem else destination.shape[0]
    profile = src.profile.copy()
    profile.update(driver="GTiff")
    if dem:
        profile.update(count=1, dtype="float32")
    profile.update(crs=target_crs, transform=transform, width=width, height=height, nodata=nodata)

    written_path = None
    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **profile) as dst:
            if dem:
                dst.write(destination, 1)
            else:
                dst.write(destination)
            dst.write_mask(validity)
            dst.update_tags(AREA_OR_POINT=registration.title())
            dst.scales = src.scales[:band_count]
            dst.offsets = src.offsets[:band_count]
        _verify_written_validity(rasterio, out_path, validity)
        written_path = str(out_path)

    metadata = _grid_metadata(target_crs, transform, width, height, nodata, registration=registration)
    if registration_change is not None:
        metadata["registration_conversion"] = registration_change
    metadata.update(
        scales=list(src.scales[:band_count]), offsets=list(src.offsets[:band_count]),
        source_crs=str(src.crs), target_crs=str(target_crs),
        source_geotransform=_affine_to_metadata(src.transform), resampling=str(resampling),
    )
    array = destination[0] if not dem and band_count == 1 else destination
    return {"array": array, "validity_mask": validity if dem else validity > 0,
            "metadata": metadata, "profile": profile, "path": written_path}


def reproject_dem_to_target(
    source: str | Path,
    target_crs: str,
    *,
    output_path: str | Path | None = None,
    resampling: str = "bilinear",
    dst_nodata: float | None = None,
) -> dict[str, Any]:
    """Reproject a single-band DEM GeoTIFF into ``target_crs``.

    Returns the reprojected array plus exact target grid metadata. If
    ``output_path`` is provided, the same data is written as a GeoTIFF.
    """

    rasterio = _require_rasterio()
    from rasterio.warp import calculate_default_transform

    src_path = Path(source)
    with rasterio.open(src_path) as src:
        _reject_if(src.crs is None, "source DEM is missing CRS metadata")
        registration = geotiff_registration(src)
        transform, width, height = calculate_default_transform(
            src.crs,
            target_crs,
            src.width,
            src.height,
            *src.bounds,
        )
        nodata = dst_nodata if dst_nodata is not None else src.nodata
        if nodata is None:
            nodata = -9999.0
        destination = np.full((height, width), np.nan, dtype=np.float32)
        raw, valid = read_band_validity(src, 1)
        validity = _warp_band(raw, valid, destination, src_transform=src.transform,
                              src_crs=src.crs, dst_transform=transform, dst_crs=target_crs,
                              method=resampling, nodata=np.nan)
        if np.any(validity & ~np.isfinite(destination)):
            raise ValueError("valid warped elevation cannot be represented as Float32")
        nodata = output_nodata(destination, validity, nodata)
        destination[~validity] = nodata
        return _aligned_raster_result(
            rasterio, src, destination, validity, target_crs=target_crs, transform=transform,
            nodata=nodata, registration=registration, resampling=resampling, output_path=output_path,
        )


def resample_raster_to_grid(
    source: str | Path,
    target_grid: Mapping[str, Any],
    *,
    output_path: str | Path | None = None,
    resampling: str = "nearest",
    dst_nodata: float | int | None = None,
    registration_conversion: RegistrationConversion | None = None,
) -> dict[str, Any]:
    """Resample a raster onto an explicit target grid."""

    rasterio = _require_rasterio()

    target_crs = target_grid.get("crs") or target_grid.get("target_crs")
    _reject_if(target_crs is None, "target grid requires crs")
    transform = _affine_from_metadata(target_grid.get("transform", target_grid.get("geotransform")))
    height, width = _grid_shape(target_grid)
    src_path = Path(source)
    with rasterio.open(src_path) as src:
        _reject_if(src.crs is None, "source raster is missing CRS metadata")
        source_registration = geotiff_registration(src)
        registration = pixel_registration(target_grid.get("registration", "area"))
        native_origin_shift = require_compatible_registration(
            source_registration, registration, registration_conversion,
        )
        nodata = dst_nodata if dst_nodata is not None else target_grid.get("nodata", src.nodata)
        fill = 0 if nodata is None else nodata
        destination = np.full((src.count, height, width), fill, dtype=src.dtypes[0])
        validity = np.ones((height, width), bool)
        for band in range(1, src.count + 1):
            raw, valid = read_band_validity(src, band)
            validity &= _warp_band(raw, valid, destination[band-1], src_transform=src.transform,
                                   src_crs=src.crs, dst_transform=transform, dst_crs=target_crs,
                                   method=resampling, nodata=fill)
        nodata = output_nodata(destination, validity, nodata)
        if nodata is not None and np.isnan(nodata):
            destination[:, ~validity] = nodata
        registration_change = None
        if native_origin_shift:
            registration_change = {
                "method": registration_conversion, "from": source_registration, "to": registration,
                "native_origin_shift_pixels": [native_origin_shift, native_origin_shift],
            }
        return _aligned_raster_result(
            rasterio, src, destination, validity, target_crs=target_crs, transform=transform,
            nodata=nodata, registration=registration, resampling=resampling, output_path=output_path,
            registration_change=registration_change,
        )


def alignment_residual(
    points: Sequence[Sequence[float]],
    from_crs: str,
    to_crs: str,
    *,
    expected: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Measure CRS transform residual for control points.

    Without ``expected`` this performs a forward/backward round trip and reports
    residuals in the source CRS coordinate units. With ``expected`` it compares
    forward-transformed points to the supplied target-CRS control points.
    """

    source = np.asarray([[float(point[0]), float(point[1])] for point in points], dtype=np.float64)
    if source.ndim != 2 or source.shape[0] == 0:
        raise ValueError("at least one control point is required")
    forward = transform_coords(source, from_crs, to_crs)
    if expected is None:
        comparison = transform_coords(forward, to_crs, from_crs)
        reference = source
        units = str(from_crs)
        mode = "roundtrip"
    else:
        reference = np.asarray([[float(point[0]), float(point[1])] for point in expected], dtype=np.float64)
        if reference.shape != forward.shape:
            raise ValueError("expected control points must match source point count")
        comparison = forward
        units = str(to_crs)
        mode = "expected"
    distances = np.linalg.norm(comparison[:, :2] - reference[:, :2], axis=1)
    return {
        "mode": mode,
        "count": int(distances.size),
        "mean": float(distances.mean()),
        "max": float(distances.max()),
        "rms": float(np.sqrt(np.mean(distances * distances))),
        "units": units,
        "source_crs": str(from_crs),
        "target_crs": str(to_crs),
    }


def alignment_report(scene_or_recipe: Any) -> dict[str, Any]:
    """Return deterministic CRS/geotransform alignment metadata for a scene."""

    recipe = getattr(scene_or_recipe, "recipe", scene_or_recipe)
    payload = recipe.to_dict() if hasattr(recipe, "to_dict") else dict(recipe)
    terrain = dict(payload.get("terrain") or {})
    target_crs = payload.get("target_crs") or terrain.get("crs")
    layers = []
    for index, layer in enumerate(payload.get("layers") or ()):
        if not isinstance(layer, Mapping):
            continue
        metadata = layer.get("metadata") if isinstance(layer.get("metadata"), Mapping) else {}
        source_crs = metadata.get("source_crs") or layer.get("crs")
        layer_target = layer.get("crs") or target_crs
        layers.append(
            {
                "layer_id": str(layer.get("layer_id") or _layer_id(layer, f"layer_{index}")),
                "kind": str(layer.get("kind", "layer")),
                "source_crs": source_crs,
                "target_crs": layer_target,
                "aligned": bool(target_crs and layer_target and _same_crs(str(layer_target), str(target_crs))),
                "transform_applied": bool(metadata.get("alignment_transform_applied")),
                "geotransform": metadata.get("geotransform") or metadata.get("transform"),
            }
        )
    return {
        "kind": "mapscene_alignment_report",
        "schema": "forge3d.mapscene.alignment.v1",
        "target_crs": target_crs,
        "terrain_crs": terrain.get("crs"),
        "terrain_geotransform": (terrain.get("metadata") or {}).get("geotransform") if isinstance(terrain.get("metadata"), Mapping) else None,
        "layers": layers,
        "hash": _stable_hash({"target_crs": target_crs, "terrain": terrain, "layers": layers}),
    }


__all__ = [
    "alignment_report",
    "alignment_residual",
    "reproject_dem_to_target",
    "resample_raster_to_grid",
    "transform_features",
    "transform_geometry",
]
