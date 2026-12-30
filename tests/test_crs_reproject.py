# tests/test_crs_reproject.py
# Unit tests for P3-reproject: CRS reprojection utilities
"""
Tests for the forge3d.crs module which provides coordinate reprojection.

Covers:
- transform_coords() for coordinate arrays
- crs_to_epsg() parsing
- Edge cases (empty arrays, same CRS, invalid CRS)
"""

import numpy as np
import pytest

from forge3d.crs import (
    proj_available,
    transform_coords,
    crs_to_epsg,
)


class TestCrsToEpsg:
    """Tests for crs_to_epsg() function."""

    @pytest.mark.parametrize(("crs", "code"), [
        ("EPSG:4326", 4326),
        ("EPSG:32654", 32654),
        ("epsg:4326", 4326),
    ])
    def test_epsg_4326(self, crs, code):
        assert crs_to_epsg(crs) == code

    def test_invalid_format(self, monkeypatch):
        from forge3d import crs

        with monkeypatch.context() as absent:
            absent.setattr(crs, "HAS_PYPROJ", False)
            assert crs_to_epsg("WGS84") is None

        if crs.HAS_PYPROJ:
            assert crs_to_epsg("WGS84") == 4326

    def test_invalid_number(self):
        """EPSG with non-numeric code returns None."""
        assert crs_to_epsg("EPSG:invalid") is None


class TestTransformCoords:
    """Tests for transform_coords() function."""

    def test_empty_array(self):
        """Empty coordinate array returns empty array."""
        coords = np.array([]).reshape(0, 2)
        result = transform_coords(coords, "EPSG:4326", "EPSG:32654")
        assert result.shape == (0, 2)

    @pytest.mark.parametrize("convert", [np.asarray, np.float32, list], ids=["float64", "float32", "list"])
    def test_same_crs_returns_copy(self, convert):
        coords = convert([[138.73, 35.36], [138.74, 35.37]])
        result = transform_coords(coords, "EPSG:4326", "EPSG:4326")
        np.testing.assert_array_equal(result, np.asarray(coords, dtype=np.float64))
        assert result.dtype == np.float64
        if isinstance(coords, np.ndarray):
            assert not np.shares_memory(result, coords)

    def test_invalid_shape_raises(self):
        """Invalid coordinate shape raises ValueError."""
        coords = np.array([1.0, 2.0, 3.0])  # 1D array
        with pytest.raises(ValueError, match="shape"):
            transform_coords(coords, "EPSG:4326", "EPSG:32654")

    @pytest.mark.skipif(not proj_available(), reason="proj/pyproj not available")
    def test_wgs84_to_utm(self):
        """Transform WGS84 to UTM zone 54N."""
        # Mt. Fuji approximate location
        coords = np.array([[138.7274, 35.3606]])
        result = transform_coords(coords, "EPSG:4326", "EPSG:32654")

        # UTM zone 54N coordinates should be roughly in these ranges
        assert result.shape == (1, 2)
        assert 250_000 < result[0, 0] < 500_000, f"X out of range: {result[0, 0]}"
        assert 3_900_000 < result[0, 1] < 4_000_000, f"Y out of range: {result[0, 1]}"

    @pytest.mark.skipif(not proj_available(), reason="proj/pyproj not available")
    def test_roundtrip(self):
        """WGS84 -> UTM -> WGS84 roundtrip preserves coordinates."""
        original = np.array([[138.70, 35.35], [138.72, 35.36], [138.74, 35.37], [138.76, 35.38]])
        utm = transform_coords(original, "EPSG:4326", "EPSG:32654")
        assert utm.shape == original.shape
        assert np.std(utm[:, 0]) < 10_000
        assert np.all(np.diff(utm[:, 1]) > 0)
        back = transform_coords(utm, "EPSG:32654", "EPSG:4326")

        np.testing.assert_allclose(back, original, rtol=1e-5, atol=1e-6)

    def test_no_backend_raises(self, monkeypatch):
        from forge3d import crs

        monkeypatch.setattr(crs, "get_native_module", lambda: None)
        with pytest.raises(ImportError, match="_forge3d"):
            transform_coords([[138.73, 35.36]], "EPSG:4326", "EPSG:32654")


def test_multipoint_uses_one_coordinate_array(monkeypatch):
    shapely = pytest.importorskip("shapely", minversion="2.0")
    from forge3d import crs

    points = np.random.default_rng(16).uniform([138, 34], [140, 36], (4096, 2))
    points[2] = points[0]
    original = shapely.set_srid(shapely.multipoints(points), 4326)
    saved = shapely.to_wkb(original, include_srid=True)
    calls = []

    def observe(xy, *args, **kwargs):
        calls.append(xy.shape)
        return transform_coords(xy, *args, **kwargs)

    monkeypatch.setattr(crs, "transform_coords", observe)
    args = ("EPSG:4326", "EPSG:32654")
    projected = crs.reproject_geom(original, *args)
    assert calls == [(4096, 2)]
    assert type(projected) is shapely.MultiPoint
    expected = shapely.MultiPoint(transform_coords(points, *args))
    assert shapely.to_wkb(projected, include_srid=True) == shapely.to_wkb(expected, include_srid=True)
    assert shapely.to_wkb(original, include_srid=True) == saved
    assert crs.reproject_geom(original, args[0], args[0]) is original
    with pytest.raises(ValueError, match="invalid_latitude_range"):
        crs.reproject_geom(shapely.MultiPoint([(3, 5), (1, 92)]), args[0], "EPSG:3857")


def test_multipoint_preserves_empty_and_non_xy_parts(monkeypatch):
    shapely = pytest.importorskip("shapely", minversion="2.0")
    from forge3d import crs
    from shapely import ops

    seen = []

    def observe(fn, geom):
        seen.append(geom)
        return geom

    monkeypatch.setattr(ops, "transform", observe)
    for geom in [
        shapely.MultiPoint([]),
        shapely.from_wkt("MULTIPOINT ((1 2), EMPTY)"),
        shapely.MultiPoint([(3, 5, 1), (7, 9, 2)]),
        shapely.Point(1, 2),
    ]:
        assert crs.reproject_geom(geom, "EPSG:4326", "EPSG:3857") is geom
        assert seen.pop() is geom

    plain = shapely.MultiPoint([(1, 2), (3, 4)])
    monkeypatch.delattr(shapely, "get_parts")
    assert crs.reproject_geom(plain, "EPSG:4326", "EPSG:3857") is plain
    assert seen.pop() is plain


class TestEdgeCases:
    """Edge case tests for CRS module."""

    @pytest.mark.skipif(not proj_available(), reason="proj/pyproj not available")
    def test_large_batch(self):
        """Handle large coordinate arrays efficiently."""
        # Generate 10,000 random points in WGS84
        np.random.seed(42)
        coords = np.column_stack([
            np.random.uniform(138.0, 139.0, 10_000),
            np.random.uniform(35.0, 36.0, 10_000),
        ])
        result = transform_coords(coords, "EPSG:4326", "EPSG:32654")
        assert result.shape == (10_000, 2)
        # All points should be in valid UTM range
        assert np.all(result[:, 0] > 200_000)
        assert np.all(result[:, 1] > 3_800_000)
