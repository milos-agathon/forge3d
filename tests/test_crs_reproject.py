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
