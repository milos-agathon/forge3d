"""Regression checks for continuous MSDF contour distances."""

import numpy as np
import pytest

from tests import _littera_coverage as coverage


def test_farthest_point_is_between_endpoints():
    # Each endpoint has a match. The nearest segment changes at x=1.
    source = np.array([[[0., 0.], [2., 0.]]])
    target = np.array([[[0., 0.], [0., 1.]], [[2., 0.], [2., 1.]],
                       [[8., 0.], [8., 0.]]])
    assert len(coverage._nearest_candidates(*source[0], target)) == 2
    assert coverage.directed_hausdorff(source, target) == 1.


def test_midpoint_bound_retains_ties_at_an_endpoint():
    source = np.array([[0., 0.], [2., 0.]])
    target = np.array([[[0., 0.], [0., 0.]], [[4., 0.], [4., 0.]]])
    np.testing.assert_array_equal(coverage._nearest_candidates(*source, target), target)


def test_pruning_matches_all_target_switches(monkeypatch):
    rng = np.random.default_rng(42)
    cases = []
    for offset in (0., 1.e6):
        for _ in range(8):
            source = offset + rng.normal(size=(4, 2, 2)) * .2
            target = offset + rng.normal(size=(10, 2, 2))
            source[0, 1] = source[0, 0]
            target[0, 1] = target[0, 0]
            target[-1] = target[1]
            cases.append((source, target))

    actual = [coverage.directed_hausdorff(a, b) for a, b in cases]
    monkeypatch.setattr(coverage, "_nearest_candidates", lambda sa, sb, target: target)
    for distance, (a, b) in zip(actual, cases):
        assert distance == pytest.approx(coverage.directed_hausdorff(a, b), abs=1.e-12)
