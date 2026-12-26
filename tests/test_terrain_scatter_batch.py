"""Seeded placement must not change when sampling the grid in batches."""
import numpy as np
import pytest

from forge3d import terrain_scatter as ts


class _ScalarSource(ts.TerrainScatterSource):
    """Use the public per-point sampling hooks, even for an all-finite grid."""


def _place(source, method, **kwargs):
    common = dict(seed=291, scale_range=(0.6, 1.4), yaw_range_deg=(-44.0, 369.0))
    if method == "random":
        return ts.seeded_random_transforms(source, count=4133, **common, **kwargs)
    return ts.grid_jitter_transforms(source, spacing=1.5, jitter=1.25, **common, **kwargs)


@pytest.mark.parametrize("method", ["random", "grid"])
def test_dense_placement_matches_scalar_without_per_point_sampling(monkeypatch, method):
    heights = np.arange(61 * 78, dtype=np.float32).reshape(61, 78)[:, ::-1]
    args = dict(terrain_width=100.0, z_scale=0.25)
    expected = _place(_ScalarSource(heights, **args), method)
    source = ts.TerrainScatterSource(heights, **args)

    def unexpected(*args):
        pytest.fail("one scalar sampler call per attribute and instance")

    monkeypatch.setattr(ts, "bilinear_sample", unexpected)
    actual = _place(source, method)
    assert actual.flags.c_contiguous and actual.dtype == np.float32
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("method", ["random", "grid"])
def test_late_missing_sample_preserves_draw_order(method):
    heights = np.ones((100, 100), dtype=np.float32)
    heights[98:, 97:] = np.nan
    source = ts.TerrainScatterSource(heights)
    reference = _ScalarSource(heights)
    assert _place(source, method).tobytes() == _place(reference, method).tobytes()


def test_instance_height_override_is_respected():
    source = ts.TerrainScatterSource(np.ones((8, 8), dtype=np.float32))
    source.pixel_to_contract = lambda row, col: (col, -17.0, row)
    transforms = ts.seeded_random_transforms(source, count=128, seed=7)
    assert np.all(transforms[:, 7] == -17.0)


@pytest.mark.parametrize("change", ["shape", "dtype", "stale"])
def test_changed_source_samples_match_the_public_samplers(change):
    def place(cls):
        heights = np.arange(100, dtype=np.float32).reshape(10, 10)
        if change == "stale":
            heights[6, 6] = np.nan
        source = cls(heights)
        if change == "shape":
            source.heightmap = heights[:4, :4]
        elif change == "dtype":
            source.heightmap = heights.astype(np.float64)
            source.heightmap[3, 1] = 1e77
        else:
            # Editing the two public arrays doesn't rebuild the scaled grid.
            source.heightmap[6, 6] = source.slope_degrees[6, 6] = 0.0
        with np.errstate(over="ignore"):
            return ts.seeded_random_transforms(source, count=256, seed=827)

    assert place(ts.TerrainScatterSource).tobytes() == place(_ScalarSource).tobytes()
