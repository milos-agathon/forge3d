"""P3: Cloud Optimized GeoTIFF (COG) streaming API.

This module provides streaming access to terrain data from Cloud Optimized GeoTIFFs
without requiring pre-tiling. Data is fetched on-demand via HTTP range requests
and cached with an LRU eviction policy.

Example:
    >>> from forge3d.cog import CogDataset
    >>> ds = CogDataset("https://example.com/terrain.tif", cache_size_mb=256)
    >>> tile = ds.read_tile(x=5, y=3, lod=2)
    >>> print(f"Tile shape: {tile.shape}")
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from os import PathLike
from typing import Dict, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

from ._native import get_native_symbol


def is_cog_available() -> bool:
    """Check if COG streaming is available.
    
    Returns:
        True if the forge3d extension was built with cog_streaming feature.
    """
    return get_native_symbol("CogDataset") is not None


def _rasterio_available() -> bool:
    try:
        import rasterio

        return not getattr(rasterio, "__forge3d_stub__", False)
    except Exception:
        return False


@dataclass
class CogStats:
    """COG streaming statistics.
    
    Attributes:
        cache_hits: Number of tile cache hits
        cache_misses: Number of tile cache misses
        cache_evictions: Number of tiles evicted from cache
        memory_used_bytes: Current cache memory usage in bytes
        memory_budget_bytes: Cache memory budget in bytes
    hit_rate_percent: Cache hit rate as percentage
        byte_cache_used_bytes: Current range byte-cache memory usage
        byte_cache_budget_bytes: Range byte-cache memory budget
        disk_cache_used_bytes: Current on-disk range-cache usage
        disk_cache_budget_bytes: On-disk range-cache budget
    """
    cache_hits: int
    cache_misses: int
    cache_evictions: int
    memory_used_bytes: int
    memory_budget_bytes: int
    hit_rate_percent: float
    byte_cache_used_bytes: int = 0
    byte_cache_budget_bytes: int = 0
    disk_cache_used_bytes: int = 0
    disk_cache_budget_bytes: int = 0
    
    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "CogStats":
        """Create from stats dictionary."""
        return cls(
            cache_hits=int(d.get("cache_hits", 0)),
            cache_misses=int(d.get("cache_misses", 0)),
            cache_evictions=int(d.get("cache_evictions", 0)),
            memory_used_bytes=int(d.get("memory_used_bytes", 0)),
            memory_budget_bytes=int(d.get("memory_budget_bytes", 0)),
            hit_rate_percent=d.get("hit_rate_percent", 0.0),
            byte_cache_used_bytes=int(d.get("byte_cache_used_bytes", 0)),
            byte_cache_budget_bytes=int(d.get("byte_cache_budget_bytes", 0)),
            disk_cache_used_bytes=int(d.get("disk_cache_used_bytes", 0)),
            disk_cache_budget_bytes=int(d.get("disk_cache_budget_bytes", 0)),
        )


@dataclass
class IfdInfo:
    """Information about a TIFF IFD (Image File Directory) / overview level.
    
    Attributes:
        width: Image width in pixels
        height: Image height in pixels
        tile_width: Tile width in pixels
        tile_height: Tile height in pixels
        tiles_across: Number of tiles horizontally
        tiles_down: Number of tiles vertically
        bits_per_sample: Bits per sample (e.g., 32 for float32)
        compression: TIFF compression code
        tile_count: Total number of tiles
    """
    width: int
    height: int
    tile_width: int
    tile_height: int
    tiles_across: int
    tiles_down: int
    bits_per_sample: int
    compression: int
    tile_count: int
    
    @classmethod
    def from_dict(cls, d: Dict[str, int]) -> "IfdInfo":
        """Create from info dictionary."""
        return cls(
            width=d.get("width", 0),
            height=d.get("height", 0),
            tile_width=d.get("tile_width", 256),
            tile_height=d.get("tile_height", 256),
            tiles_across=d.get("tiles_across", 0),
            tiles_down=d.get("tiles_down", 0),
            bits_per_sample=d.get("bits_per_sample", 32),
            compression=d.get("compression", 1),
            tile_count=d.get("tile_count", 0),
        )


class CogDataset:
    """Stream tiles from a Cloud Optimized GeoTIFF.
    
    This class provides access to terrain elevation data stored in COG format.
    Data is fetched on-demand via HTTP range requests (for remote files) or
    direct file I/O (for local files) and cached with LRU eviction.
    
    Args:
        url: HTTP(S) URL or file:// path to COG file
        cache_size_mb: Tile cache memory budget in MB (default: 256)
    
    Example:
        >>> ds = CogDataset("https://example.com/dem.tif", cache_size_mb=128)
        >>> print(f"Bounds: {ds.bounds}")
        >>> print(f"Overview levels: {ds.overview_count}")
        >>> tile = ds.read_tile(0, 0, lod=0)
    
    Raises:
        RuntimeError: If COG streaming feature is not available
    """
    
    def __init__(
        self,
        url: str,
        *,
        cache_size_mb: int = 256,
        cache_dir: str | PathLike[str] | None = None,
        cache_budget_mb: int | None = None,
    ):
        native_cls = get_native_symbol("CogDataset")
        if native_cls is None:
            raise RuntimeError(
                "COG streaming is not available. "
                "Rebuild forge3d with: maturin develop --release --features cog_streaming"
            )
        
        cache_dir_str = None if cache_dir is None else str(cache_dir)
        range_cache_budget_mb = cache_size_mb if cache_budget_mb is None else cache_budget_mb
        self._native = native_cls(url, cache_size_mb, cache_dir_str, range_cache_budget_mb)
        self._url = url
        self._cache_size_mb = cache_size_mb
        self._cache_dir = cache_dir_str
        self._cache_budget_mb = range_cache_budget_mb
    
    @property
    def url(self) -> str:
        """URL of this COG dataset."""
        return self._url
    
    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        """Geographic bounds (minx, miny, maxx, maxy).
        
        Note: These are pixel bounds unless the COG has geotransform metadata.
        """
        return self._native.bounds
    
    @property
    def overview_count(self) -> int:
        """Number of overview (pyramid) levels in this COG."""
        return self._native.overview_count
    
    def read_tile(
        self,
        x: int,
        y: int,
        lod: int = 0,
    ) -> NDArray[np.float32]:
        """Read a single tile at specified coordinates and LOD.
        
        Args:
            x: Tile X coordinate (0-indexed from left)
            y: Tile Y coordinate (0-indexed from top)
            lod: Level of detail (0 = full resolution, higher = coarser)
        
        Returns:
            2D numpy array of float32 heights with shape (tile_height, tile_width)
        
        Raises:
            RuntimeError: If tile fetch fails (e.g., network error, invalid coords)
        """
        return self._native.read_tile(x, y, lod)
    
    def stats(self) -> CogStats:
        """Get cache statistics.
        
        Returns:
            CogStats with hit/miss counts, memory usage, etc.
        """
        raw = self._native.stats()
        return CogStats.from_dict(raw)
    
    def ifd_info(self, level: int = 0) -> IfdInfo:
        """Get information about a specific IFD/overview level.
        
        Args:
            level: Overview level (0 = full resolution)
        
        Returns:
            IfdInfo with dimensions, tile size, compression, etc.
        """
        raw = self._native.ifd_info(level)
        return IfdInfo.from_dict(raw)
    
    def __repr__(self) -> str:
        return (
            f"CogDataset(url={self._url!r}, cache_size_mb={self._cache_size_mb}, "
            f"cache_dir={self._cache_dir!r}, cache_budget_mb={self._cache_budget_mb})"
        )


class CogDatasetFallback:
    """Fallback COG dataset using rasterio (when native COG streaming unavailable).
    
    This provides basic COG access via rasterio's built-in support for
    HTTP range requests and overviews, but without the optimized caching
    of the native implementation.
    
    Note: This fallback requires rasterio to be installed.
    """
    
    def __init__(
        self,
        url: str,
        *,
        cache_size_mb: int = 256,
        cache_dir: str | PathLike[str] | None = None,
        cache_budget_mb: int | None = None,
    ):
        try:
            import rasterio
        except Exception as exc:
            raise RuntimeError(
                "Neither native COG streaming nor rasterio is available. "
                "Install rasterio or rebuild forge3d with cog_streaming feature."
            ) from exc

        if getattr(rasterio, "__forge3d_stub__", False):
            raise RuntimeError(
                "Neither native COG streaming nor rasterio is available. "
                "Install rasterio or rebuild forge3d with cog_streaming feature."
            )
        
        self._url = url
        self._cache_size_mb = cache_size_mb
        self._cache_dir = None if cache_dir is None else str(cache_dir)
        self._cache_budget_mb = cache_size_mb if cache_budget_mb is None else cache_budget_mb
        self._src = rasterio.open(url)
        self._cache: OrderedDict[Tuple[int, int, int], np.ndarray] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
    
    @property
    def url(self) -> str:
        return self._url
    
    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        b = self._src.bounds
        return (b.left, b.bottom, b.right, b.top)
    
    @property
    def overview_count(self) -> int:
        return len(self._src.overviews(1)) + 1
    
    def read_tile(
        self,
        x: int,
        y: int,
        lod: int = 0,
    ) -> NDArray[np.float32]:
        from rasterio.windows import Window
        
        cache_key = (x, y, lod)
        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            self._hits += 1
            return self._cache[cache_key]
        
        self._misses += 1
        
        tile_size = 256
        scale = 2 ** lod
        
        window = Window(
            x * tile_size * scale,
            y * tile_size * scale,
            tile_size * scale,
            tile_size * scale,
        )
        
        data = self._src.read(
            1,
            window=window,
            boundless=True,
            fill_value=self._src.nodata if self._src.nodata is not None else np.nan,
            out_dtype="float32",
            out_shape=(tile_size, tile_size),
        )

        max_cached = (self._cache_size_mb * 1024 * 1024) // data.nbytes
        if max_cached < 1:
            return data
        if len(self._cache) >= max_cached:
            self._cache.popitem(last=False)
            self._evictions += 1
        self._cache[cache_key] = data
        return data
    
    def stats(self) -> CogStats:
        total = self._hits + self._misses
        hit_rate = (self._hits / total * 100) if total > 0 else 0.0
        
        tile_size = 256
        memory_used = len(self._cache) * tile_size * tile_size * 4
        
        return CogStats(
            cache_hits=self._hits,
            cache_misses=self._misses,
            cache_evictions=self._evictions,
            memory_used_bytes=memory_used,
            memory_budget_bytes=self._cache_size_mb * 1024 * 1024,
            hit_rate_percent=hit_rate,
            byte_cache_budget_bytes=self._cache_budget_mb * 1024 * 1024,
            disk_cache_budget_bytes=0,
        )
    
    def ifd_info(self, level: int = 0) -> IfdInfo:
        scale = 2 ** level
        return IfdInfo(
            width=self._src.width // scale,
            height=self._src.height // scale,
            tile_width=256,
            tile_height=256,
            tiles_across=(self._src.width // scale + 255) // 256,
            tiles_down=(self._src.height // scale + 255) // 256,
            bits_per_sample=32,
            compression=1,
            tile_count=0,
        )
    
    def close(self):
        """Close the underlying rasterio dataset."""
        self._src.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.close()
    
    def __repr__(self) -> str:
        return f"CogDatasetFallback(url={self._url!r})"


def open_cog(
    url: str,
    *,
    cache_size_mb: int = 256,
    prefer_native: bool = True,
    cache_dir: str | PathLike[str] | None = None,
    cache_budget_mb: int | None = None,
) -> CogDataset:
    """Open a COG dataset, using native streaming if available.
    
    This is the recommended way to open COG files as it automatically
    selects the best available implementation.
    
    Args:
        url: HTTP(S) URL or file:// path to COG file
        cache_size_mb: Tile cache memory budget in MB
        prefer_native: If True, prefer native implementation over rasterio fallback
    
    Returns:
        CogDataset or CogDatasetFallback depending on availability
    
    Example:
        >>> ds = open_cog("https://example.com/dem.tif")
        >>> tile = ds.read_tile(0, 0)
    """
    if prefer_native and is_cog_available():
        ds = CogDataset(
            url,
            cache_size_mb=cache_size_mb,
            cache_dir=cache_dir,
            cache_budget_mb=cache_budget_mb,
        )
        if _rasterio_available() and ds.ifd_info(0).compression == 5:
            return CogDatasetFallback(
                url,
                cache_size_mb=cache_size_mb,
                cache_dir=cache_dir,
                cache_budget_mb=cache_budget_mb,
            )
        return ds
    
    try:
        return CogDatasetFallback(
            url,
            cache_size_mb=cache_size_mb,
            cache_dir=cache_dir,
            cache_budget_mb=cache_budget_mb,
        )
    except RuntimeError:
        if is_cog_available():
            return CogDataset(
                url,
                cache_size_mb=cache_size_mb,
                cache_dir=cache_dir,
                cache_budget_mb=cache_budget_mb,
            )
        raise


__all__ = [
    "CogDataset",
    "CogDatasetFallback",
    "CogStats",
    "IfdInfo",
    "is_cog_available",
    "open_cog",
]
