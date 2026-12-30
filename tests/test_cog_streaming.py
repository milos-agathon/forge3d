"""P3: COG streaming tests.

Tests for Cloud Optimized GeoTIFF streaming functionality including:
- P3.1: Range reads
- P3.2: Overview detection  
- P3.3: Cache eviction
- Remote COG integration tests (network-dependent)
"""

from __future__ import annotations

import os
import socket
import pytest
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

AVAILABLE_DEMS = {
    "fuji": PROJECT_ROOT / "assets/tif/Mount_Fuji_30m.tif",
    "rainier": PROJECT_ROOT / "assets/tif/dem_rainier.tif",
}

PUBLIC_COG_URLS = [
    "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/1/C/CV/2023/1/S2B_1CCV_20230101_0_L2A/B04.tif",
]


@pytest.fixture(scope="class")
def remote_cog_network():
    """Probe S3 once, only when a remote test is about to run."""
    reason = "Network access unavailable or FORGE3D_SKIP_NETWORK_TESTS=1"
    if os.environ.get("FORGE3D_SKIP_NETWORK_TESTS") == "1":
        pytest.skip(reason)
    try:
        with socket.create_connection(
            ("sentinel-cogs.s3.us-west-2.amazonaws.com", 443), timeout=2.0
        ):
            pass
    except OSError:
        pytest.skip(reason)


def get_test_dem() -> Path:
    """Get a local DEM for testing."""
    for _name, path in AVAILABLE_DEMS.items():
        if path.exists():
            return path
    pytest.skip("No test DEM available in assets/tif/")


@pytest.fixture
def local_dem_url():
    """Fixture providing a file:// URL to a local DEM."""
    dem_path = get_test_dem()
    return f"file://{dem_path.absolute()}"


def cog_available():
    """Check if COG streaming is available."""
    try:
        from forge3d.cog import is_cog_available
        return is_cog_available()
    except ImportError:
        return False


def rasterio_available():
    """Check if rasterio fallback is available."""
    try:
        import rasterio
        return not getattr(rasterio, "__forge3d_stub__", False)
    except Exception:
        return False


class TestCogApi:
    """Test COG Python API."""

    
    @pytest.mark.skipif(
        not cog_available() and not rasterio_available(),
        reason="Neither native COG nor rasterio available"
    )
    def test_bounds(self, tmp_path):
        from _cog_http_fixtures import _write_tiled_tiff
        from forge3d.cog import IfdInfo, open_cog

        path = tmp_path / "geometry.tif"
        data = np.arange(512 * 768, dtype=np.float32).reshape(512, 768)
        _write_tiled_tiff(path, data, transform=(0.01, 0, 10, 0, -0.01, 50), tile=256)

        ds = open_cog(f"file://{path}", cache_size_mb=4)
        assert ds.bounds == pytest.approx((10.0, 44.88, 17.68, 50.0))
        assert ds.overview_count == 1
        info = ds.ifd_info(0)
        assert isinstance(info, IfdInfo)
        assert (info.width, info.height) == (768, 512)
        assert (info.tile_width, info.tile_height) == (256, 256)
        assert (info.tiles_across, info.tiles_down) == (3, 2)
        for x, y in ((0, 0), (1, 0), (0, 1), (2, 1)):
            tile = ds.read_tile(x, y, lod=0)
            assert tile.dtype == np.float32
            np.testing.assert_array_equal(tile, data[y * 256:(y + 1) * 256, x * 256:(x + 1) * 256])


class TestCogRangeRead:
    """P3.1: Test COG range read functionality."""
    
    @pytest.mark.skipif(
        not cog_available() and not rasterio_available(),
        reason="Neither native COG nor rasterio available"
    )
    def test_read_tile_basic(self, local_dem_url):
        """Test basic tile read."""
        from forge3d.cog import open_cog
        
        ds = open_cog(local_dem_url, cache_size_mb=64)
        assert ds.url == local_dem_url
        
        tile = ds.read_tile(0, 0, lod=0)
        
        assert isinstance(tile, np.ndarray)
        assert tile.dtype == np.float32
        assert tile.ndim == 2
        assert tile.shape[0] > 0
        assert tile.shape[1] > 0
    
    
    def test_native_reads_deflate_predictor_tiled_tiff(self, tmp_path):
        """Test native COG path decodes horizontal-predictor tiled TIFF data."""
        if not cog_available():
            pytest.skip("Native COG unavailable")
        if not rasterio_available():
            pytest.skip("rasterio unavailable for predictor fixture generation")

        import rasterio
        from rasterio.transform import from_origin
        from forge3d.cog import CogDataset

        expected = (np.arange(16 * 16, dtype=np.uint16).reshape(16, 16) * 3) + 7
        path = tmp_path / "predictor_deflate_tiled.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=16,
            height=16,
            count=1,
            dtype="uint16",
            tiled=True,
            blockxsize=16,
            blockysize=16,
            compress="deflate",
            predictor=2,
            transform=from_origin(0, 16, 1, 1),
            # The native reader requires GeoTIFF transform + CRS metadata.
            crs="EPSG:4326",
        ) as dst:
            dst.write(expected, 1)

        ds = CogDataset(f"file://{path}", cache_size_mb=4)
        actual = ds.read_tile(0, 0, lod=0)

        np.testing.assert_array_equal(actual, expected.astype(np.float32))


class TestCogOverviews:
    """P3.2: Test COG overview detection and selection."""
    
    
    @pytest.mark.skipif(not rasterio_available(), reason="rasterio is needed to write internal overviews")
    def test_overview_dimensions_decrease(self, tmp_path):
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.transform import from_origin
        from forge3d.cog import open_cog

        path = tmp_path / "pyramid.tif"
        with rasterio.open(
            path, "w", driver="GTiff", width=128, height=64, count=1,
            dtype="uint16", tiled=True, blockxsize=32, blockysize=32,
            crs="EPSG:4326", transform=from_origin(10, 50, 0.01, 0.01),
        ) as dst:
            dst.write(np.arange(128 * 64, dtype=np.uint16).reshape(64, 128), 1)
            dst.build_overviews([2, 4], Resampling.nearest)

        ds = open_cog(f"file://{path}", cache_size_mb=4)
        assert ds.overview_count == 3
        levels = [ds.ifd_info(level) for level in range(ds.overview_count)]
        assert [(level.width, level.height) for level in levels] == [(128, 64), (64, 32), (32, 16)]


class TestCogCache:
    """P3.3: Test COG cache functionality."""
    
    
    @pytest.mark.skipif(
        not cog_available() and not rasterio_available(),
        reason="Neither native COG nor rasterio available"
    )
    def test_cache_hit(self, local_dem_url):
        from forge3d.cog import CogStats, open_cog

        ds = open_cog(local_dem_url, cache_size_mb=64)
        first = ds.read_tile(0, 0, lod=0)
        stats_after_first = ds.stats()
        second = ds.read_tile(0, 0, lod=0)
        stats_after_second = ds.stats()

        assert isinstance(stats_after_first, CogStats)
        assert stats_after_first.cache_misses >= 1
        assert stats_after_first.memory_budget_bytes == 64 * 1024 * 1024
        assert stats_after_second.cache_hits > stats_after_first.cache_hits
        np.testing.assert_array_equal(first, second)
    
    @pytest.mark.skipif(not cog_available(), reason="Native COG unavailable")
    def test_cache_memory_budget(self, tmp_path):
        from _cog_http_fixtures import _write_tiled_tiff
        from forge3d.cog import CogDataset

        path = tmp_path / "cache.tif"
        tile_size = 256
        data = np.arange(6 * tile_size ** 2, dtype=np.float32).reshape(512, 768)
        _write_tiled_tiff(path, data, transform=(0.01, 0, 10, 0, -0.01, 50), tile=tile_size)
        ds = CogDataset(f"file://{path}", cache_size_mb=1)
        for y in range(2):
            for x in range(3):
                actual = ds.read_tile(x, y, lod=0)
                expected = data[y * tile_size:(y + 1) * tile_size, x * tile_size:(x + 1) * tile_size]
                np.testing.assert_array_equal(actual, expected)

        stats = ds.stats()
        assert stats.cache_misses >= 6
        assert stats.cache_evictions >= 2
        assert 0 < stats.memory_used_bytes <= stats.memory_budget_bytes == 1024 * 1024


class TestCogDataclasses:
    """Test COG dataclass helpers."""
    
    def test_cog_stats_from_dict(self):
        """Test CogStats.from_dict."""
        from forge3d.cog import CogStats
        
        d = {
            "cache_hits": 100.0,
            "cache_misses": 50.0,
            "cache_evictions": 10.0,
            "memory_used_bytes": 1024000.0,
            "memory_budget_bytes": 2048000.0,
            "hit_rate_percent": 66.7,
        }
        
        stats = CogStats.from_dict(d)
        
        assert stats.cache_hits == 100
        assert stats.cache_misses == 50
        assert stats.cache_evictions == 10
        assert stats.memory_used_bytes == 1024000
        assert stats.memory_budget_bytes == 2048000
        assert stats.hit_rate_percent == 66.7
    
    def test_ifd_info_from_dict(self):
        """Test IfdInfo.from_dict."""
        from forge3d.cog import IfdInfo
        
        d = {
            "width": 1024,
            "height": 768,
            "tile_width": 256,
            "tile_height": 256,
            "tiles_across": 4,
            "tiles_down": 3,
            "bits_per_sample": 32,
            "compression": 8,
            "tile_count": 12,
        }
        
        info = IfdInfo.from_dict(d)
        
        assert info.width == 1024
        assert info.height == 768
        assert info.tile_width == 256
        assert info.tile_height == 256
        assert info.tiles_across == 4
        assert info.tiles_down == 3
        assert info.bits_per_sample == 32
        assert info.compression == 8
        assert info.tile_count == 12

    def test_cog_dataset_forwards_cache_dir_and_budget(self, monkeypatch, tmp_path):
        """Test native constructor receives disk-cache options."""
        from forge3d import cog

        captured = {}

        class FakeNativeCogDataset:
            def __init__(self, *args):
                captured["args"] = args

        from forge3d import _native
        from types import SimpleNamespace
        monkeypatch.setattr(_native, "NATIVE_MODULE", SimpleNamespace(CogDataset=FakeNativeCogDataset))

        ds = cog.CogDataset(
            "file:///tmp/test.tif",
            cache_size_mb=8,
            cache_dir=tmp_path,
            cache_budget_mb=4,
        )

        assert captured["args"] == ("file:///tmp/test.tif", 8, str(tmp_path), 4)
        assert ds._cache_dir == str(tmp_path)
        assert ds._cache_budget_mb == 4


class TestCogAvailability:
    """Test COG availability checking."""
    
    
    def test_cog_dataset_unavailable_error(self, monkeypatch):
        from forge3d import cog

        monkeypatch.setattr(cog, "get_native_symbol", lambda name: None)
        assert cog.is_cog_available() is False
        with pytest.raises(RuntimeError, match="COG streaming is not available"):
            cog.CogDataset("file:///nonexistent.tif")


@pytest.mark.skipif(
    not cog_available() and not rasterio_available(),
    reason="Neither native COG nor rasterio available",
)
@pytest.mark.usefixtures("remote_cog_network")
class TestRemoteCog:
    """Remote COG integration tests. Set FORGE3D_SKIP_NETWORK_TESTS=1 to opt out."""

    def test_remote_cog_cache_stats(self):
        """Check metadata and cold and cached tile reads on one HTTP dataset."""
        from forge3d.cog import open_cog

        ds = open_cog(PUBLIC_COG_URLS[0], cache_size_mb=32)
        assert ds.overview_count >= 1
        bounds = ds.bounds
        assert isinstance(bounds, tuple)
        assert len(bounds) == 4

        tile1 = ds.read_tile(0, 0, lod=0)
        stats1 = ds.stats()
        assert isinstance(tile1, np.ndarray)
        assert tile1.ndim == 2
        assert tile1.shape[0] > 0
        assert tile1.shape[1] > 0

        tile2 = ds.read_tile(0, 0, lod=0)
        stats2 = ds.stats()
        np.testing.assert_array_equal(tile1, tile2)
        assert stats1.cache_misses >= 1
        assert stats2.cache_hits > stats1.cache_hits
