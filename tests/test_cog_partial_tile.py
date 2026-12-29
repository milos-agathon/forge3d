import numpy as np
import rasterio
from rasterio.transform import from_origin
from forge3d.cog import CogDatasetFallback

def test_edge_tile_is_padded_without_stretching(tmp_path):
    path=tmp_path/"edge.tif"
    data=np.broadcast_to(np.arange(300,dtype=np.float32),(300,300))
    with rasterio.open(path,"w",driver="GTiff",width=300,height=300,count=1,dtype="float32",nodata=-9999,transform=from_origin(0,300,1,1)) as dst: dst.write(data,1)
    with CogDatasetFallback(str(path)) as dataset:
        edge=dataset.read_tile(1,0)
        np.testing.assert_array_equal(edge[:,:44],data[:256,256:])
        assert np.all(edge[:,44:] == -9999)
        np.testing.assert_array_equal(dataset.read_tile(0,0),data[:256,:256])


def test_fallback_keeps_recently_read_tiles_within_budget(tmp_path):
    path = tmp_path / "strip.tif"
    data = np.broadcast_to(np.arange(5 * 256, dtype=np.int16), (256, 5 * 256))
    with rasterio.open(
        path, "w", driver="GTiff", width=data.shape[1], height=256, count=1,
        dtype=data.dtype, transform=from_origin(0, 256, 1, 1),
    ) as dst:
        dst.write(data, 1)

    # Four float32 tiles fit. Revisiting tile zero should spare it when tile four arrives.
    with CogDatasetFallback(str(path), cache_size_mb=1) as dataset:
        for x in (0, 1, 2, 3, 0, 4, 0, 1):
            tile = dataset.read_tile(x, 0)
            assert tile.dtype == np.float32
            np.testing.assert_array_equal(tile, data[:, x * 256:(x + 1) * 256])
        stats = dataset.stats()
        assert (stats.cache_hits, stats.cache_misses, stats.cache_evictions) == (2, 6, 2)
        assert stats.memory_used_bytes == stats.memory_budget_bytes == 1024**2

    with CogDatasetFallback(str(path), cache_size_mb=0) as dataset:
        for _ in range(2):
            np.testing.assert_array_equal(dataset.read_tile(0, 0), data[:, :256])
        stats = dataset.stats()
        assert (stats.cache_hits, stats.cache_misses, stats.cache_evictions) == (0, 2, 0)
        assert stats.memory_used_bytes == 0
