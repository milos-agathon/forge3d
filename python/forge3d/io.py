# python/forge3d/io.py
# High-level wrappers for OBJ import/export (Workstream F4/F5)
# DEM loading for terrain rendering (Milestone 5 - Task 5.1)

from __future__ import annotations

import os
from dataclasses import dataclass

from ._raster_sampling import output_nodata, read_band_validity
from .raster_registration import PixelRegistration, geotiff_registration
from typing import Dict, Iterator, List, Optional, Tuple, Any

import numpy as np

from .geometry import MeshBuffers, _mesh_from_py, _mesh_to_py  # internal helpers

from ._native import require_native_module as _ensure_native



# ========== Radiance HDR (RGBE) writing ==========

#: The exact header `write_hdr` emits before the ``-Y <height> +X <width>``
#: resolution line. Every line is LF-terminated; the blank line ends the
#: header block as the Radiance format requires.
RADIANCE_HEADER = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n"

# A peak below 2**-127 has no representable shared exponent above zero (the
# exponent byte would fall under 1), so the pixel is written as RGBE zero.
_RGBE_MIN_PEAK = 2.0 ** -127
# frexp exponent 127 is the largest the biased byte can hold (127 + 128 = 255).
_RGBE_MAX_PEAK = 2.0 ** 127


def rgbe_quantization_step(rgb: np.ndarray) -> np.ndarray:
    """Per-pixel decode step of `write_hdr` for ``(height, width, 3)`` radiance.

    A pixel whose largest channel is ``m * 2**e`` (``0.5 <= m < 1``) shares the
    exponent byte ``e + 128``; each channel is stored as ``floor(c * 256 /
    2**e)`` and decoded as ``byte * 2**(e - 8)`` (the engine's own reader uses
    the same rule). The decoded value is therefore never above the input and
    lies less than one step ``2**(e - 8)`` below it. Pixels written as zero
    report the step ``2**-134``, above anything they could have held.
    """
    image = np.asarray(rgb, dtype=np.float64)
    peak = image.max(axis=-1)
    _, exponent = np.frexp(np.where(peak >= _RGBE_MIN_PEAK, peak, _RGBE_MIN_PEAK))
    return np.exp2(exponent.astype(np.float64) - 8.0)


def _encode_rgbe(image: np.ndarray) -> np.ndarray:
    """``(H, W, 3)`` float64 radiance -> ``(H, W, 4)`` uint8 RGBE (Ward's encoding)."""
    peak = image.max(axis=2)
    nonzero = peak >= _RGBE_MIN_PEAK
    _, exponent = np.frexp(np.where(nonzero, peak, 1.0))
    scale = np.where(nonzero, np.exp2(8.0 - exponent.astype(np.float64)), 0.0)
    # floor(c * 256 / 2**e) < 256 for every channel because c <= peak < 2**e.
    mantissa = np.floor(image * scale[..., None])
    rgbe = np.zeros(image.shape[:2] + (4,), dtype=np.uint8)
    rgbe[..., :3] = np.clip(mantissa, 0.0, 255.0).astype(np.uint8)
    rgbe[..., 3] = np.where(nonzero, exponent + 128, 0).astype(np.uint8)
    return rgbe


def _rgbe_strips(source: np.ndarray) -> Iterator[np.ndarray]:
    # Keep the float64 encoder's scratch space to 64K pixels or one wide row.
    rows = max(1, 65_536 // source.shape[1])
    for start in range(0, source.shape[0], rows):
        yield source[start:start + rows].astype(np.float64, copy=False)


def write_hdr(path: "str | os.PathLike[str]", rgb: np.ndarray) -> None:
    """Write linear RGB radiance as an uncompressed Radiance ``.hdr`` file.

    The byte layout is fixed so callers can compare files directly:

    * ``#?RADIANCE``, ``FORMAT=32-bit_rle_rgbe`` and a blank line, each
      terminated by a single LF;
    * the resolution line ``-Y <height> +X <width>`` and an LF (row 0 is the
      top of the image, scanned left to right);
    * ``height * width`` flat (not run-length encoded) RGBE quads.

    Each pixel shares the exponent of its largest channel, biased by 128, and
    the channels are truncated to 8-bit mantissas (see
    `rgbe_quantization_step` for the exact error bound). A pixel whose largest
    channel is below ``2**-127`` is written as ``0 0 0 0``.

    Parameters
    ----------
    path : str | os.PathLike
        Destination file. It is replaced atomically: the encoded image is
        written to a sibling temporary file first, so an invalid input or a
        failed write never touches an existing destination.
    rgb : np.ndarray
        ``(height, width, 3)`` real, finite, non-negative linear radiance with
        ``height, width >= 1``. Values must be below ``2**127``.

    Raises
    ------
    ValueError
        For a wrong shape or dtype, an empty image, a non-finite, negative or
        unrepresentably large sample. Nothing is written in that case.
    """
    import uuid
    from pathlib import Path as _Path

    source = np.asarray(rgb)
    if source.dtype == np.bool_ or not (
        np.issubdtype(source.dtype, np.floating) or np.issubdtype(source.dtype, np.integer)
    ):
        raise ValueError(f"rgb must hold real numbers, got dtype {source.dtype}")
    if source.ndim != 3 or source.shape[2] != 3:
        raise ValueError(f"rgb must be a (height, width, 3) array, got shape {tuple(source.shape)}")
    height, width = int(source.shape[0]), int(source.shape[1])
    if height < 1 or width < 1:
        raise ValueError(f"rgb must be at least 1x1, got {height}x{width}")
    # Validate before opening a file. A non-finite sample takes precedence
    # over range errors even if it is in a later strip.
    negative = too_large = False
    for strip in _rgbe_strips(source):
        if not np.isfinite(strip).all():
            raise ValueError("rgb must be finite (no NaN or infinity)")
        negative = negative or bool((strip < 0.0).any())
        too_large = too_large or bool((strip >= _RGBE_MAX_PEAK).any())
    if negative:
        raise ValueError("rgb must be non-negative radiance")
    if too_large:
        raise ValueError("rgb samples must be below 2**127 to fit the RGBE exponent")

    destination = _Path(os.fspath(path))
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    # O_EXCL: the sibling name is fresh and never follows an existing link.
    # Mode 0o666 lets the umask apply exactly as a plain open() would.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    handle = os.open(temporary, flags, 0o666)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(RADIANCE_HEADER + f"-Y {height} +X {width}\n".encode("ascii"))
            for strip in _rgbe_strips(source):
                stream.write(_encode_rgbe(strip))
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


# ========== DEM (Digital Elevation Model) Loading ==========

@dataclass
class DEMData:
    """Container for Digital Elevation Model data.

    Attributes
    ----------
    data : np.ndarray
        2D array of elevation values (float32), shape (height, width)
    domain : Tuple[float, float]
        (min_elevation, max_elevation) value range
    nodata_value : Optional[float]
        Value representing missing data (None if no nodata)
    crs : Optional[str]
        Coordinate Reference System (e.g., "EPSG:4326")
    transform : Optional[Any]
        Affine transform for georeferencing
    resolution : Tuple[float, float]
        (x_resolution, y_resolution) in CRS units
    bounds : Optional[Tuple[float, float, float, float]]
        (minx, miny, maxx, maxy) bounding box in CRS units
    stats : Dict[str, float]
        Statistics: mean, std, min, max, median, etc.
    """
    data: np.ndarray
    domain: Tuple[float, float]
    nodata_value: Optional[float] = None
    crs: Optional[str] = None
    transform: Optional[Any] = None
    resolution: Tuple[float, float] = (1.0, 1.0)
    bounds: Optional[Tuple[float, float, float, float]] = None
    stats: Dict[str, float] = None  # type: ignore
    registration: PixelRegistration = "area"

    fill_record: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        """Initialize stats if not provided."""
        if self.stats is None:
            self.stats = calculate_dem_stats(self.data, self.nodata_value)


def _valid_dem_mask(data: np.ndarray, nodata: Optional[float]) -> np.ndarray:
    valid = np.isfinite(data)
    if nodata is not None and not np.isnan(nodata):
        valid &= data != nodata
    return valid


def calculate_dem_stats(data: np.ndarray, nodata: Optional[float] = None) -> Dict[str, float]:
    """Calculate statistics for DEM data.

    Parameters
    ----------
    data : np.ndarray
        2D elevation array
    nodata : Optional[float]
        Value to exclude from statistics

    Returns
    -------
    Dict[str, float]
        Statistics including min, max, mean, std, median, percentiles
    """
    valid_data = data[_valid_dem_mask(data, nodata)]

    if len(valid_data) == 0:
        return {
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "p01": 0.0,
            "p99": 0.0,
            "count": 0,
        }

    return {
        "min": float(np.min(valid_data)),
        "max": float(np.max(valid_data)),
        "mean": float(np.mean(valid_data)),
        "std": float(np.std(valid_data)),
        "median": float(np.median(valid_data)),
        "p01": float(np.percentile(valid_data, 1)),
        "p99": float(np.percentile(valid_data, 99)),
        "count": int(len(valid_data)),
    }


def robust_dem_domain(
    heightmap: np.ndarray,
    *,
    q_lo: float = 0.0,
    q_hi: float = 1.0,
    fallback: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float]:
    """Compute a percentile-clamped domain from finite DEM samples.

    This mirrors the terrain demo's robust domain computation but is exposed as a
    reusable helper for any DEM-like heightmap array.
    """

    data = np.asarray(heightmap, dtype=np.float32).reshape(-1)
    finite = data[np.isfinite(data)]
    if finite.size:
        lo = float(np.quantile(finite, q_lo))
        hi = float(np.quantile(finite, q_hi))
        if hi > lo:
            return (lo, hi)
    return (0.0, 1.0) if fallback is None else fallback


def _increasing_dem_range(pair: Any) -> Optional[Tuple[float, float]]:
    try:
        lo = float(pair[0])
        hi = float(pair[1])
    except Exception:
        return None
    return (lo, hi) if hi > lo else None


def infer_dem_domain(
    dem: Any,
    *,
    fallback: Tuple[float, float] = (0.0, 1.0),
) -> Tuple[float, float]:
    """Infer DEM domain from common metadata fields on DEM-like objects.

    Tries attributes like ``domain``, ``elevation_range``, ``height_range``, or a
    callable ``stats()`` that returns a mapping with ``min``/``max`` keys.
    """

    for name in ("domain", "elevation_range", "height_range", "bounds", "range"):
        value = getattr(dem, name, None)
        if isinstance(value, (tuple, list)) and len(value) == 2:
            domain = _increasing_dem_range(value)
            if domain is not None:
                return domain

    min_keys = ("min_elevation", "min_height", "minimum")
    max_keys = ("max_elevation", "max_height", "maximum")
    for min_name in min_keys:
        for max_name in max_keys:
            lo_val = getattr(dem, min_name, None)
            hi_val = getattr(dem, max_name, None)
            if lo_val is None or hi_val is None:
                continue
            domain = _increasing_dem_range((lo_val, hi_val))
            if domain is not None:
                return domain

    stats_fn = getattr(dem, "stats", None)
    if callable(stats_fn):
        try:
            result = stats_fn()
        except Exception:
            return fallback
        if isinstance(result, dict):
            return _increasing_dem_range((result.get("min"), result.get("max"))) or fallback

    return fallback


def fill_nodata(data: np.ndarray, nodata: float, method: str = "nearest") -> np.ndarray:
    """Fill nodata values in DEM using interpolation.

    This legacy array-returning helper is the owner-approved exception to
    EXTREMA repair records. Use dem_audit.fill_missing for a recorded repair.

    Parameters
    ----------
    data : np.ndarray
        2D elevation array
    nodata : float
        Value representing missing data
    method : str, default "nearest"
        Interpolation method: "nearest", "linear", or "cubic"

    Returns
    -------
    np.ndarray
        Filled elevation data
    """
    return _fill_nodata_with_method(data, ~_valid_dem_mask(data, nodata), method)[0]


def _fill_nodata_with_method(data, nodata_mask, method):
    if not np.any(nodata_mask) or np.all(nodata_mask):
        return data.copy(), None

    try:
        from scipy import interpolate
        from scipy.ndimage import distance_transform_edt

        if method not in ("linear", "cubic"):
            # The distance transform already supplies the source of every cell.
            rows, cols = distance_transform_edt(
                nodata_mask, return_distances=False, return_indices=True
            )
            return data[rows, cols], "nearest"

        valid_mask = ~nodata_mask
        values = interpolate.griddata(
            np.argwhere(valid_mask), data[valid_mask], np.argwhere(nodata_mask), method=method
        )
    except ImportError:
        # Fallback to simple mean filling if scipy not available
        method = "mean"
        values = np.mean(data[~nodata_mask])

    filled = data.copy()
    filled[nodata_mask] = values
    return filled, method


def load_dem(
    path: str,
    *,
    fill_nodata_values: bool = True,
    fill_method: str = "nearest",
    normalize: bool = False,
    target_domain: Optional[Tuple[float, float]] = None,
    dtype: np.dtype = np.float32,
) -> DEMData:
    """Load a Digital Elevation Model from a GeoTIFF file.

    Parameters
    ----------
    path : str
        Path to GeoTIFF file (.tif, .tiff)
    fill_nodata_values : bool, default True
        Whether to fill nodata values using interpolation
    fill_method : str, default "nearest"
        Interpolation method: "nearest", "linear", or "cubic"
    normalize : bool, default False
        Whether to normalize elevation to [0, 1] range
    target_domain : Optional[Tuple[float, float]]
        If provided, remap values to this domain
    dtype : np.dtype, default np.float32
        Output data type

    Returns
    -------
    DEMData
        Loaded DEM with metadata and statistics

    Examples
    --------
    >>> dem = load_dem("terrain.tif", fill_nodata_values=True)
    >>> print(f"Elevation range: {dem.domain}")
    >>> print(f"Mean elevation: {dem.stats['mean']:.1f}m")

    Notes
    -----
    Requires rasterio package for GeoTIFF loading.
    """
    data, nodata, metadata = _read_dem_band(
        path, fill_nodata_values=fill_nodata_values, fill_method=fill_method, dtype=dtype
    )
    domain = None
    if normalize or target_domain is not None:
        valid_mask = _valid_dem_mask(data, nodata)
        valid_data = data[valid_mask]
        domain = (float(valid_data.min()), float(valid_data.max())) if valid_data.size else (0.0, 1.0)
        del valid_data
        data = data.astype(np.float64, copy=True)
        if normalize:
            data[valid_mask] = (data[valid_mask] - domain[0]) / max(domain[1] - domain[0], 1e-8)
            domain = (0.0, 1.0)

        if target_domain is not None:
            normalized = (data[valid_mask] - domain[0]) / max(domain[1] - domain[0], 1e-8)
            data[valid_mask] = normalized * (target_domain[1] - target_domain[0]) + target_domain[0]
            domain = target_domain

        if nodata is not None and np.any(data[valid_mask] == nodata):
            nodata = np.nan
            data[~valid_mask] = nodata

    stats = calculate_dem_stats(data, nodata)
    if domain is None:
        domain = (stats["min"], stats["max"]) if stats["count"] else (0.0, 1.0)
    return DEMData(data=data, domain=domain, nodata_value=nodata, stats=stats, **metadata)


def _read_dem_band(
    path: str | os.PathLike[str],
    *,
    fill_nodata_values: bool = True,
    fill_method: str = "nearest",
    dtype: np.dtype = np.float32,
) -> tuple[np.ndarray, Optional[float], dict[str, Any]]:
    """Read elevations, the output marker and metadata without computing a summary."""
    try:
        import rasterio
    except ImportError:
        raise ImportError(
            "rasterio is required for DEM loading. "
            "Install with: pip install rasterio (or pip install 'forge3d[raster]')"
        )
    except Exception as exc:
        # Some environments raise KeyError or other loader errors when rasterio is missing;
        # normalize to a clear dependency message.
        raise ImportError(
            "Failed to import rasterio (required for DEM loading). "
            "Install with: pip install rasterio (or pip install 'forge3d[raster]')."
        ) from exc

    if getattr(rasterio, "__forge3d_stub__", False):
        raise ImportError(
            "rasterio is required for DEM loading. "
            "Install with: pip install rasterio (or pip install 'forge3d[raster]')."
        )

    # Open GeoTIFF
    with rasterio.open(path) as src:
        # Read first band (elevation)
        data, valid_mask = read_band_validity(src, 1)
        data = data.astype(dtype, copy=False)
        nodata = output_nodata(data, valid_mask, src.nodata)
        if not valid_mask.all():
            if nodata is None:
                nodata = np.nan
            if not np.isfinite(nodata) and not np.issubdtype(data.dtype, np.floating):
                data = data.astype(np.float64)
            data[~valid_mask] = nodata
        crs = src.crs.to_string() if src.crs else None
        transform = src.transform
        resolution = (abs(transform.a), abs(transform.e))
        bounds = src.bounds
        registration = geotiff_registration(src)

    # Fill nodata if requested
    fill_record = {"requested": fill_nodata_values, "requested_method": fill_method,
                   "method": None, "cells_filled": 0}
    if fill_nodata_values and nodata is not None and valid_mask.any():
        invalid = ~_valid_dem_mask(data, nodata)
        if invalid.any():
            data, method = _fill_nodata_with_method(data, invalid, fill_method)
            filled_count = int(np.count_nonzero(invalid & np.isfinite(data)))
            fill_record.update(method=method if filled_count else None, cells_filled=filled_count)
        nodata = None

    return data, nodata, {
        "crs": crs,
        "transform": transform,
        "registration": registration,
        "resolution": resolution,
        "bounds": (bounds.left, bounds.bottom, bounds.right, bounds.top) if bounds else None,
        "fill_record": fill_record,
    }


def load_dem_from_array(
    data: np.ndarray,
    *,
    domain: Optional[Tuple[float, float]] = None,
    nodata: Optional[float] = None,
) -> DEMData:
    """Create DEMData from a NumPy array.

    Parameters
    ----------
    data : np.ndarray
        2D elevation array (will be converted to float32)
    domain : Optional[Tuple[float, float]]
        Value range (computed from data if not provided)
    nodata : Optional[float]
        Value representing missing data

    Returns
    -------
    DEMData
        DEM data object
    """
    data = np.asarray(data, dtype=np.float32)

    if data.ndim != 2:
        raise ValueError(f"DEM data must be 2D, got shape {data.shape}")

    stats = calculate_dem_stats(data, nodata)
    if domain is None:
        domain = (stats["min"], stats["max"]) if stats["count"] else (0.0, 1.0)
    return DEMData(data=data, domain=domain, nodata_value=nodata, stats=stats)


@dataclass
class ObjMaterial:
    name: str
    diffuse_color: np.ndarray  # (3,)
    ambient_color: np.ndarray  # (3,)
    specular_color: np.ndarray  # (3,)
    diffuse_texture: Optional[str]


@dataclass
class GltfTextureTransform:
    offset: np.ndarray  # (2,)
    rotation: float
    scale: np.ndarray  # (2,)
    tex_coord: Optional[int]


@dataclass
class GltfTextureSlot:
    texture_index: int
    image_index: int
    tex_coord: int
    transform: Optional[GltfTextureTransform]


@dataclass
class GltfMaterial:
    index: int
    name: Optional[str]
    base_color_factor: np.ndarray  # (4,)
    metallic_factor: float
    roughness_factor: float
    alpha_mode: str
    alpha_cutoff: Optional[float]
    double_sided: bool
    emissive_factor: np.ndarray  # (3,)
    has_base_color_texture: bool
    has_metallic_roughness_texture: bool
    has_normal_texture: bool
    has_occlusion_texture: bool
    has_emissive_texture: bool
    unlit: bool
    base_color_texture: Optional[GltfTextureSlot]
    metallic_roughness_texture: Optional[GltfTextureSlot]
    normal_texture: Optional[GltfTextureSlot]
    occlusion_texture: Optional[GltfTextureSlot]
    emissive_texture: Optional[GltfTextureSlot]


def _gltf_texture_slot_from_py(value: Any) -> Optional[GltfTextureSlot]:
    if value is None:
        return None
    transform_value = value.get("transform")
    transform = None
    if transform_value is not None:
        transform = GltfTextureTransform(
            offset=np.asarray(transform_value["offset"], dtype=np.float32),
            rotation=float(transform_value["rotation"]),
            scale=np.asarray(transform_value["scale"], dtype=np.float32),
            tex_coord=(
                None
                if transform_value["tex_coord"] is None
                else int(transform_value["tex_coord"])
            ),
        )
    return GltfTextureSlot(
        texture_index=int(value["texture_index"]),
        image_index=int(value["image_index"]),
        tex_coord=int(value["tex_coord"]),
        transform=transform,
    )


def load_obj(
    path: str,
    *,
    return_metadata: bool = False,
) -> MeshBuffers | Tuple[
    MeshBuffers,
    List[ObjMaterial],
    Dict[str, np.ndarray],  # material_groups
    Dict[str, np.ndarray],  # g_groups
    Dict[str, np.ndarray],  # o_groups
]:
    """Load a Wavefront OBJ file.

    Parameters
    ----------
    path: str
        Path to the OBJ file.
    return_metadata: bool, default False
        If True, also return a list of `ObjMaterial` entries and a mapping of material name to
        triangle ordinal indices (one per triangle in reading order).

    Returns
    -------
    MeshBuffers or (MeshBuffers, materials, material_groups, g_groups, o_groups)
        If `return_metadata` is False, returns only the mesh.
        Otherwise returns a tuple with materials parsed from MTL and group indices per material,
        plus `g` and `o` groupings as triangle ordinal arrays.

    Notes
    -----
    - Faces are triangulated on import.
    - MTL parsing is minimal: `Kd`, `Ka`, `Ks`, and `map_Kd` are supported.
    """
    _forge3d = _ensure_native()
    result = _forge3d.io_import_obj_py(str(path))
    # result is a dict with keys: mesh, materials, groups
    mesh = _mesh_from_py(result["mesh"])  # type: ignore[arg-type]
    if not return_metadata:
        return mesh

    materials: List[ObjMaterial] = []
    for md in result["materials"]:
        materials.append(
            ObjMaterial(
                name=str(md["name"]),
                diffuse_color=np.asarray(md["diffuse_color"], dtype=np.float32),
                ambient_color=np.asarray(md["ambient_color"], dtype=np.float32),
                specular_color=np.asarray(md["specular_color"], dtype=np.float32),
                diffuse_texture=(None if md["diffuse_texture"] is None else str(md["diffuse_texture"]))
            )
        )

    # Backward-compat: prefer "material_groups" if present, otherwise fallback to "groups"
    mat_groups_src: Dict[str, Any] = result.get("material_groups", result.get("groups", {}))
    return (
        mesh,
        materials,
        _obj_groups(mat_groups_src),
        _obj_groups(result.get("g_groups", {})),
        _obj_groups(result.get("o_groups", {})),
    )


def _obj_groups(groups: Dict[str, Any]) -> Dict[str, np.ndarray]:
    result: Dict[str, np.ndarray] = {}
    for key, indices in groups.items():
        result[str(key)] = np.asarray(indices, dtype=np.uint32)
    return result


def save_obj(
    mesh: MeshBuffers,
    path: str,
    *,
    materials: Optional[List[ObjMaterial]] = None,
    material_groups: Optional[Dict[str, np.ndarray]] = None,
    g_groups: Optional[Dict[str, np.ndarray]] = None,
    o_groups: Optional[Dict[str, np.ndarray]] = None,
) -> None:
    """Save a MeshBuffers as a Wavefront OBJ file, optionally with materials and groups.

    Parameters
    ----------
    mesh: MeshBuffers
        Geometry to export.
    path: str
        Destination OBJ path. If materials are provided, a sibling .mtl will be written.
    materials: Optional[List[ObjMaterial]]
        Materials to write to the MTL file (minimal fields: name, Kd/Ka/Ks, map_Kd).
    material_groups: Optional[Dict[str, np.ndarray]]
        Mapping material name -> triangle ordinal indices.
    g_groups: Optional[Dict[str, np.ndarray]]
        Mapping 'g' group name -> triangle ordinal indices.
    o_groups: Optional[Dict[str, np.ndarray]]
        Mapping 'o' object name -> triangle ordinal indices.

    Notes
    -----
    - Exports v/vt/vn/f records. If UV or normal arrays are empty, the corresponding tokens
      are omitted in faces.
    - Faces are written as triangle-list.
    - If materials are provided, mtllib/usemtl statements are emitted and a .mtl is written.
    - Groups are emitted as g/o prior to the corresponding faces.
    """
    _forge3d = _ensure_native()
    payload = _mesh_to_py(mesh)
    mats_payload = None
    if materials is not None:
        mats_payload = []
        for m in materials:
            md = {
                "name": m.name,
                "diffuse_color": tuple(np.asarray(m.diffuse_color, dtype=np.float32).tolist()),
                "ambient_color": tuple(np.asarray(m.ambient_color, dtype=np.float32).tolist()),
                "specular_color": tuple(np.asarray(m.specular_color, dtype=np.float32).tolist()),
            }
            if m.diffuse_texture is not None:
                md["diffuse_texture"] = m.diffuse_texture
            mats_payload.append(md)

    mg, gg, og = (
        None if groups is None else _obj_groups(groups)
        for groups in (material_groups, g_groups, o_groups)
    )
    _forge3d.io_export_obj_py(str(path), payload, mats_payload, mg, gg, og)


def save_stl(mesh: MeshBuffers, path: str, *, validate: bool = False) -> bool:
    """Export a mesh to binary STL.

    Parameters
    ----------
    mesh: MeshBuffers
        Geometry to export (triangle list).
    path: str
        Destination STL path.
    validate: bool
        If True, performs a watertight edge check and returns the result.

    Returns
    -------
    bool
        Watertightness result if `validate=True`, otherwise False.
    """
    _forge3d = _ensure_native()
    payload = _mesh_to_py(mesh)
    return bool(_forge3d.io_export_stl_py(str(path), payload, bool(validate)))


def import_osm_buildings_extrude(
    features: list[dict],
    *,
    default_height: float = 10.0,
    height_key: str | None = None,
) -> MeshBuffers:
    """Extrude OSM building footprints into a merged mesh.

    Parameters
    ----------
    features: list of dict
        Each dict must contain 'coords' as an (N,2) float array in XY.
        Optionally include 'height' (float) or a custom height_key.
    default_height: float
        Default height when none is provided per feature.
    height_key: Optional[str]
        Custom key in each feature dict to read the height from.
    """
    _forge3d = _ensure_native()
    # Minimal sanity conversion: ensure coords are float32 (N,2)
    conv: list[dict] = []
    for f in features:
        d: dict = {}
        coords = np.asarray(f["coords"], dtype=np.float32)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError("feature 'coords' must have shape (N,2)")
        d["coords"] = coords
        if height_key is not None and height_key in f:
            d[height_key] = float(f[height_key])
        if "height" in f:
            d["height"] = float(f["height"])
        conv.append(d)

    result = _forge3d.import_osm_buildings_extrude_py(conv, float(default_height), height_key)
    return _mesh_from_py(result)  # type: ignore[arg-type]


def import_osm_buildings_from_geojson(
    geojson: str,
    *,
    default_height: float = 10.0,
    height_key: str | None = None,
) -> MeshBuffers:
    """Parse a GeoJSON FeatureCollection of building footprints and extrude to a merged mesh.

    Parameters
    ----------
    geojson: str
        Full GeoJSON string for a FeatureCollection with Polygon/MultiPolygon features.
    default_height: float
        Default height when feature properties lack a height field.
    height_key: Optional[str]
        Name of a property field to read height from (fallback to "height" when None).
    """
    _forge3d = _ensure_native()
    result = _forge3d.import_osm_buildings_from_geojson_py(
        str(geojson), float(default_height), height_key
    )
    return _mesh_from_py(result)  # type: ignore[arg-type]


def import_gltf(
    path: str,
    *,
    with_materials: bool = False,
) -> MeshBuffers | Tuple[MeshBuffers, List[GltfMaterial], List[Optional[int]]]:
    """Import mesh primitives from a glTF 2.0 file (.gltf or .glb).

    Parameters
    ----------
    path: str
        Path to a .gltf (JSON) or .glb (binary) file. Supports embedded buffers and external.
    with_materials: bool, default False
        If True, also return material summaries and per-imported-primitive material indices.
    """
    _forge3d = _ensure_native()
    if with_materials:
        result = _forge3d.io_import_gltf_with_materials_py(str(path))
        mesh = _mesh_from_py(result["mesh"])  # type: ignore[arg-type]
        materials: List[GltfMaterial] = []
        for md in result["materials"]:
            materials.append(
                GltfMaterial(
                    index=int(md["index"]),
                    name=(None if md["name"] is None else str(md["name"])),
                    base_color_factor=np.asarray(md["base_color_factor"], dtype=np.float32),
                    metallic_factor=float(md["metallic_factor"]),
                    roughness_factor=float(md["roughness_factor"]),
                    alpha_mode=str(md["alpha_mode"]),
                    alpha_cutoff=(None if md["alpha_cutoff"] is None else float(md["alpha_cutoff"])),
                    double_sided=bool(md["double_sided"]),
                    emissive_factor=np.asarray(md["emissive_factor"], dtype=np.float32),
                    has_base_color_texture=bool(md["has_base_color_texture"]),
                    has_metallic_roughness_texture=bool(md["has_metallic_roughness_texture"]),
                    has_normal_texture=bool(md["has_normal_texture"]),
                    has_occlusion_texture=bool(md["has_occlusion_texture"]),
                    has_emissive_texture=bool(md["has_emissive_texture"]),
                    unlit=bool(md["unlit"]),
                    base_color_texture=_gltf_texture_slot_from_py(md["base_color_texture"]),
                    metallic_roughness_texture=_gltf_texture_slot_from_py(
                        md["metallic_roughness_texture"]
                    ),
                    normal_texture=_gltf_texture_slot_from_py(md["normal_texture"]),
                    occlusion_texture=_gltf_texture_slot_from_py(md["occlusion_texture"]),
                    emissive_texture=_gltf_texture_slot_from_py(md["emissive_texture"]),
                )
            )
        primitive_materials = [
            None if item is None else int(item)
            for item in result["primitive_materials"]
        ]
        return mesh, materials, primitive_materials

    result = _forge3d.io_import_gltf_py(str(path))
    return _mesh_from_py(result)  # type: ignore[arg-type]
