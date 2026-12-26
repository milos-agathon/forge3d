"""Regression cases for validating the outer edges of long viewer ribbons."""

import pytest

from forge3d import VectorLineLayer, vector_line


@pytest.mark.parametrize("vertical", [False, True])
def test_separated_edges_do_not_all_need_orientation_checks(monkeypatch, vertical):
    original = vector_line._cross
    calls = 0

    def counted(a, b):
        nonlocal calls
        calls += 1
        return original(a, b)

    monkeypatch.setattr(vector_line, "_cross", counted)
    points = [(5 * i, i, 0) for i in range(256)]
    if vertical:
        points = [(z, y, x) for x, y, z in points]
    config = VectorLineLayer("straight", points, width=2).to_overlay_config()
    assert len(config.indices) == 6 * (len(points) - 1)
    assert calls < 64 * len(points)


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("gap", [-0.1, 0, 0.1])
def test_halo_touch_at_sweep_boundary_uses_horizontal_coordinates(vertical, gap):
    # The outer edge of the first segment lies at z=1. The end cap extends
    # 0.25 units beyond the final point, at a different display height.
    points = [(5 * i, 0, 0) for i in range(41)]
    points += [(200, 20, 20), (12, 50, 20), (12, 100, 1.25 + gap)]
    if vertical:
        points = [(z, y, x) for x, y, z in points]
    line = VectorLineLayer("return", points, width=1.5, halo=0.25)
    if gap > 0:
        assert line.to_overlay_config().indices
    else:
        with pytest.raises(ValueError, match="crossing or folded ribbon"):
            line.to_overlay_config()


def test_nearly_straight_bevel_preserves_crossing_rejection():
    # Keep a long straight prefix so the final bevel uses batched validation.
    # A tiny offset separates the bounds, but the original floating-point
    # orientation tests still straddle the extended segments in both directions.
    points = [(-2.25 * i, 0, 5 * i) for i in range(31, -1, -1)]
    points[-5] = (-8.99999999999, 0, 20)
    points[-1] = (-1e-10, 0, 0)
    line = VectorLineLayer("bevel", points, width=0.25, join="bevel", halo=2, drape=False)
    with pytest.raises(ValueError, match="crossing or folded ribbon"):
        line.to_overlay_config()
