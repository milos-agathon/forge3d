import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from forge3d.io import load_dem

@pytest.mark.parametrize("options", [{"normalize":True},{"target_domain":(10,20)},{"normalize":True,"target_domain":(10,20)}])
def test_transforms_preserve_nodata(tmp_path, options):
    path = tmp_path / "dem.tif"
    with rasterio.open(path,"w",driver="GTiff",width=2,height=2,count=1,dtype="float32",nodata=-9999,crs="EPSG:3857",transform=from_origin(0,2,1,1)) as dst:
        dst.write(np.array([[1,2],[-9999,3]],np.float32),1)
    dem = load_dem(path,fill_nodata_values=False,**options)
    assert dem.data[1,0] == dem.nodata_value == -9999
    assert dem.stats["count"] == 3


def test_integer_normalization_keeps_fractions(tmp_path):
    path = tmp_path / "integer.tif"
    with rasterio.open(path, "w", driver="GTiff", width=3, height=1, count=1,
                       dtype="int16", crs="EPSG:3857", transform=from_origin(0,1,1,1)) as dst:
        dst.write(np.array([[1, 2, 3]], np.int16), 1)
    result = load_dem(path, dtype="int16", normalize=True)
    assert result.data.dtype == np.float64
    np.testing.assert_array_equal(result.data, [[0., 0.5, 1.]])


def test_normalized_valid_minimum_can_equal_source_marker(tmp_path):
    path = tmp_path / "zero-marker.tif"
    with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=1,
                       dtype="float32", nodata=0, transform=from_origin(0, 2, 1, 1)) as ds:
        ds.write(np.array([[1, 2], [0, 3]], np.float32), 1)
    dem = load_dem(path, fill_nodata_values=False, normalize=True)
    assert dem.stats["count"] == 3
    assert dem.data[0, 0] == 0
    assert np.isnan(dem.data[1, 0])


def test_scene_heightmaps_skip_statistics_and_preserve_missing_cell_policy(tmp_path, monkeypatch):
    from forge3d import io
    from forge3d._map_scene_labels import _terrain_heightmap_array
    from forge3d.map_scene import TerrainSource, _load_raw_heightmap

    path = tmp_path / "masked.tif"
    values = np.arange(12, dtype=np.float64).reshape(3, 4)
    values[0, 0] = -9999
    with rasterio.open(path, "w", driver="GTiff", width=4, height=3, count=1,
                       dtype=values.dtype, nodata=-9999, transform=from_origin(0, 3, 1, 1)) as ds:
        ds.write(values, 1)
        ds.write_mask(values != 6)

    filled = load_dem(path)
    assert filled.stats["count"] == 12
    assert filled.fill_record["cells_filled"] == 2
    expected = values.astype(np.float32)
    expected[(values == -9999) | (values == 6)] = np.nan

    def unexpected_stats(*args, **kwargs):
        pytest.fail("A heightmap-only read should not compute DEM statistics")

    monkeypatch.setattr(io, "calculate_dem_stats", unexpected_stats)
    terrain = TerrainSource(path=path)
    np.testing.assert_array_equal(_load_raw_heightmap(terrain), filled.data)
    np.testing.assert_array_equal(_terrain_heightmap_array(terrain), filled.data)
    preserve = TerrainSource(path=path, nodata_policy="preserve", dtype="float64")
    np.testing.assert_array_equal(_load_raw_heightmap(preserve), expected)
    # Label sampling has always used the loader's default fill policy.
    np.testing.assert_array_equal(_terrain_heightmap_array(preserve), filled.data)


@pytest.mark.parametrize("method", ["linear", "cubic"])
def test_fill_uses_matching_coordinates_on_a_strided_plane(method):
    pytest.importorskip("scipy.interpolate")
    from forge3d.io import fill_nodata

    plane = np.arange(35, dtype=np.float64).reshape(5, 7)[:, ::-1]
    samples = plane.copy(order="F")
    samples[1, 5] = samples[3, 2] = np.nan
    samples.setflags(write=False)

    filled = fill_nodata(samples, np.nan, method)
    np.testing.assert_allclose(filled, plane, atol=1e-5)
    assert not np.shares_memory(filled, samples)


@pytest.mark.parametrize("method", ["nearest", "linear", "cubic"])
def test_fill_uses_mean_without_scipy(monkeypatch, method):
    import sys
    from forge3d.io import fill_nodata

    monkeypatch.setitem(sys.modules, "scipy", None)
    samples = np.array([[1.0, np.nan], [np.nan, 5.0]])
    samples.setflags(write=False)

    filled = fill_nodata(samples, np.nan, method)
    np.testing.assert_array_equal(filled, [[1.0, 3.0], [3.0, 5.0]])
    assert not np.shares_memory(filled, samples)
