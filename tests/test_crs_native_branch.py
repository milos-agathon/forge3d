import numpy as np
import pytest
from forge3d import crs


def test_native_branch_without_pyproj(monkeypatch):
    monkeypatch.setattr(crs, "HAS_PYPROJ", False)
    monkeypatch.setattr(crs, "HAS_PYPROJ_LEGACY", False)
    xy = crs.transform_coords([[10., 0.]], "EPSG:4326", "EPSG:3857")
    np.testing.assert_allclose(xy, [[6378137 * np.deg2rad(10), 0]], atol=1e-8)
    np.testing.assert_allclose(crs.transform_coords([[0., 10.]], "EPSG:4326", "EPSG:3857", always_xy=False), xy)


@pytest.mark.parametrize("always_xy", [True, False])
@pytest.mark.parametrize("projected", ["EPSG:3857", "EPSG:32654"])
def test_coordinate_batch_matches_scalar_in_both_directions(always_xy, projected):
    points = np.random.default_rng(42).uniform([138, 34], [140, 36], size=(129, 2))
    if not always_xy:
        points = points[:, ::-1]
    for src, dst in [("EPSG:4326", projected), (projected, "EPSG:4326")]:
        transform = crs._crs_transform(src, dst, always_xy=always_xy)
        expected = np.array([transform.transform_point(*xy) for xy in points])
        unaligned = np.ndarray(points.shape, dtype=np.float64, buffer=bytearray(points.nbytes + 1), offset=1)
        unaligned[:] = points
        for data in [points, np.asfortranarray(points), unaligned, points[::-1]]:
            saved = data.tobytes()
            data.flags.writeable = False
            result = crs.transform_coords(data, src, dst, always_xy=always_xy)
            assert result.dtype == np.float64 and result.flags.writeable
            assert not np.shares_memory(data, result)
            assert saved == data.tobytes()
            assert result.tobytes() == (expected[::-1] if data.strides[0] < 0 else expected).tobytes()
        points = expected


@pytest.mark.parametrize("bad", [(10., np.nan), (0., 92.), (np.inf, 1.)])
def test_coordinate_batch_raises_first_scalar_error_and_keeps_source(bad):
    src, dst = "EPSG:4326", "EPSG:3857"
    points = np.array([(1., 2.), bad, (3., 93.)])
    saved = points.tobytes()
    with pytest.raises((ValueError, RuntimeError)) as scalar:
        crs._crs_transform(src, dst).transform_point(*bad)
    with pytest.raises(type(scalar.value)) as batch:
        crs.transform_coords(points, src, dst)
    assert str(batch.value) == str(scalar.value)
    assert points.tobytes() == saved


def test_coordinate_array_uses_one_native_call_and_supports_older_extensions(monkeypatch):
    src, dst = "EPSG:4326", "EPSG:3857"
    transform = crs._crs_transform(src, dst)
    calls = []

    class Batch:
        def _transform_xy_inplace(self, array):
            calls.append(array.shape)
            transform._transform_xy_inplace(array)

    class Scalar:
        transform_point = staticmethod(transform.transform_point)

    points = np.tile([11., 44.], (1000, 1))
    monkeypatch.setattr(crs, "_crs_transform", lambda *a, **k: Batch())
    actual = crs.transform_coords(points, src, dst)
    assert calls == [(1000, 2)]
    monkeypatch.setattr(crs, "_crs_transform", lambda *a, **k: Scalar())
    np.testing.assert_array_equal(actual, crs.transform_coords(points, src, dst))


def test_large_coordinate_arrays_use_bounded_calls(monkeypatch):
    src, dst = "EPSG:4326", "EPSG:3857"
    transform = crs._crs_transform(src, dst)
    calls = []

    class Batch:
        def _transform_xy_inplace(self, array):
            calls.append(len(array))
            transform._transform_xy_inplace(array)

    monkeypatch.setattr(crs, "_crs_transform", lambda *a, **k: Batch())
    points = np.random.default_rng(39).uniform([138, 34], [140, 36], size=(65537, 2))
    expected = points.copy()
    transform._transform_xy_inplace(expected)
    for data in (points, np.asfortranarray(points)):
        calls.clear()
        saved = data.tobytes()
        projected = crs.transform_coords(data, src, dst)
        assert sum(calls) == len(data) and max(calls) <= 16384
        assert projected.strides == data.strides
        assert projected.tobytes() == expected.tobytes()
        assert data.tobytes() == saved

    # A failure in a later block must leave every earlier input row intact.
    points[-1, 1] = 92.
    saved = points.tobytes()
    with pytest.raises(ValueError, match="invalid_latitude_range"):
        crs.transform_coords(points, src, dst)
    assert points.tobytes() == saved
