"""Projected terrain masks must use world UV and retain the original pixel order."""
import numpy as np
import pytest

from forge3d._map_scene_projection import _projected_polygon_mask
from forge3d._map_scene_render import _ring_contains


def _ring(n, center, size):
    t = np.arange(n) * (2 * np.pi / n)
    radius = size * (1 + 0.25 * np.cos(3 * t))
    points = np.column_stack((center + radius * np.cos(t), center + radius * np.sin(t))).tolist()
    return points + [points[0]]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("size", [0, 4095, 4096, 262161])
def test_projected_multipolygon_matches_unsorted_edges_with_holes(dtype, size):
    a, b = _ring(33, 0.4, 0.3), _ring(13, 0.4, 0.1)
    c = _ring(13, 0.7, 0.16)
    uv = np.random.default_rng(42).random((size, 2)).astype(dtype)
    if size:
        # Exact vertices, clipped terrain, repeated rows and a non-contiguous order.
        uv[:len(a)] = a
        uv[::37] = np.nan
        uv[19::23, 1] = 0.5
    uv = uv[::-1]
    x, y = uv.T
    expected = (_ring_contains(a, x, y) & ~_ring_contains(b, x, y)) | _ring_contains(c, x, y)
    feature = {"_terrain_polygons_uv": [[a, b], [c]]}
    actual = _projected_polygon_mask(feature, "MultiPolygon", uv)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("scalar", [float, np.float64])
def test_projected_polygon_keeps_horizontal_edges_and_rounded_ties(scalar):
    # Some vertex ordinates round across a float32 sample. Keep its membership
    # under both scalar promotion rules supported by the Python package.
    y0 = scalar(0.25 - 1e-10)
    y1 = scalar(0.75 + 1e-10)
    box = [(0.1, y0), (0.9, y0), (0.9, y1), (0.1, y1), (0.1, y0)]
    ring = [p for p in box for _ in range(8)]
    values = np.array([0.25, 0.5, 0.75], dtype=np.float32)
    rows = np.concatenate((values, np.nextafter(values, 0 * values), np.nextafter(values, 2 * values)))
    x, y = np.meshgrid(np.linspace(0, 1, 512, dtype=np.float32), rows)
    uv = np.column_stack((x.ravel(), y.ravel()))
    expected = _ring_contains(ring, uv[:, 0], uv[:, 1])
    result = _projected_polygon_mask({"_terrain_rings_uv": [ring]}, "Polygon", uv)
    np.testing.assert_array_equal(result, expected)
    assert result.any() and not result.all()
