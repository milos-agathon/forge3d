"""Raster preparation and image processing shared by the GHSL examples."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.warp import reproject


def is_fresh(output_path: Path, input_paths: list[Path]) -> bool:
    return output_path.exists() and all(
        path.exists() and path.stat().st_mtime <= output_path.stat().st_mtime
        for path in input_paths
    )


def download(url: str, dest: Path, *, force: bool) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest
    with urlopen(url, timeout=120) as response:
        with tempfile.NamedTemporaryFile(
            prefix=dest.stem,
            suffix=dest.suffix,
            dir=str(dest.parent),
            delete=False,
        ) as handle:
            tmp = Path(handle.name)
            shutil.copyfileobj(response, handle, length=1024 * 1024)
    tmp.replace(dest)
    return dest


def write_on_dem_grid(
    source_path: Path,
    boundary_wgs84,
    dem_path: Path,
    output: Path,
    *,
    force: bool,
) -> Path:
    if is_fresh(output, [source_path, dem_path]) and not force:
        return output

    with rasterio.open(dem_path) as dem, rasterio.open(source_path) as src:
        dem_data = dem.read(1, masked=True)
        destination = np.zeros((dem.height, dem.width), dtype=np.float32)
        src_nodata = src.nodata if src.nodata is not None else 0.0
        dst_nodata = 0.0

        reproject(
            source=rasterio.band(src, 1),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src_nodata,
            dst_transform=dem.transform,
            dst_crs=dem.crs,
            dst_nodata=dst_nodata,
            init_dest_nodata=True,
            resampling=Resampling.nearest,
        )

        boundary_dem = gpd.GeoSeries([boundary_wgs84], crs="EPSG:4326").to_crs(dem.crs).iloc[0]
        outside_boundary = geometry_mask(
            [boundary_dem],
            out_shape=(dem.height, dem.width),
            transform=dem.transform,
            invert=False,
        )
        destination[np.asarray(dem_data.mask) | outside_boundary] = dst_nodata

        profile = dem.profile.copy()
        profile.update(
            driver="GTiff",
            width=dem.width,
            height=dem.height,
            count=1,
            crs=dem.crs,
            transform=dem.transform,
            dtype="float32",
            nodata=dst_nodata,
            compress="lzw",
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output, "w", **profile) as dst:
        dst.write(destination.astype(np.float32), 1)
    return output


def relief_multiplier(
    shade: np.ndarray, valid: np.ndarray, *, floor: float, gain: float, gamma: float
) -> np.ndarray:
    multiplier = np.ones_like(shade, dtype=np.float32)
    finite = valid & np.isfinite(shade)
    if not np.any(finite):
        return multiplier

    values = shade[finite].astype(np.float32)
    low = float(np.percentile(values, 1.0))
    high = float(np.percentile(values, 99.0))
    span = high - low
    if span <= 1e-6:
        return multiplier

    normalized = np.zeros_like(shade, dtype=np.float32)
    normalized[finite] = np.clip((shade[finite].astype(np.float32) - low) / span, 0.0, 1.0)
    relief = floor + gain * np.power(normalized, gamma)
    multiplier[finite] = np.clip(relief[finite], 0.0, 1.0)
    return multiplier


def subject_alpha(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    corners = np.asarray([arr[0, 0, :3], arr[0, -1, :3], arr[-1, 0, :3], arr[-1, -1, :3]], dtype=np.float32)
    bg = np.median(corners, axis=0)
    dist = np.abs(arr[:, :, :3].astype(np.float32) - bg[None, None, :]).max(axis=2)
    return np.clip((dist - 8.0) / 18.0, 0.0, 1.0)
