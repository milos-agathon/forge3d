"""Exercise priority sampling against the exact clipped-footprint rule."""
from fractions import Fraction

import numpy as np
import pytest

from forge3d import _categorical_coverage as coverage


@pytest.mark.parametrize("scale", [(3, 5), (-3, 5), (3, -5), (-3, -5)])
@pytest.mark.parametrize("minimum", [0.0, 2 / 11, 0.5, 1.0])
def test_priority_axis_matches_clipped_footprints(monkeypatch, scale, minimum):
    source = np.array([
        [3, 0, 2, 1, 4], [2, 1, 3, 3, 0], [1, 2, 0, 0, 1],
        [0, 4, 1, 3, 2], [4, 2, 0, 1, 3],
    ], dtype=np.uint32)[:, ::-1]
    a, e = scale
    transform = (
        Fraction(a, 2), 0, Fraction(-3, 4) + (5 if a < 0 else 0),
        0, Fraction(e, 3), Fraction(-1, 3) + (5 if e < 0 else 0),
    )
    args = source, (5, 7), transform, (4, 2, 3), minimum

    def unexpected_clipping(*args):
        pytest.fail("axis-parallel coverage reached polygon clipping")

    with monkeypatch.context() as patch:
        patch.setattr(coverage, "_footprint_coverage", unexpected_clipping)
        actual = list(coverage.affine_categorical_levels(*args))
    # Exact rational intersections, independent of the integer area table.
    def classify(corners):
        footprint = [(transform[0] * x + transform[2], transform[4] * y + transform[5])
                     for x, y in corners]
        return coverage._coverage_winner(
            coverage._footprint_coverage(source, footprint), args[3], minimum,
        )

    expected = list(coverage._classify_footprints(args[1], classify))
    assert len(actual) == len(expected)
    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result, reference)
        assert result.dtype == np.uint32


def test_priority_axis_uses_valid_area_and_binary64_threshold():
    data = np.array([[1] * 9 + [2, 2, 0]], dtype=np.uint32)
    transform = tuple(map(Fraction, (12, 0, 0, 0, 1, 0)))
    for threshold, winner in [(2 / 11, 2), (np.nextafter(2 / 11, 1), 1)]:
        levels = coverage.affine_categorical_levels(data, (1, 1), transform, (2,), threshold)
        np.testing.assert_array_equal(next(levels), [[winner]])


def test_priority_axis_large_denominator_keeps_exact_clipping(monkeypatch):
    def unexpected_prefix(*args):
        pytest.fail("the integer area bound is too large for binary64 division")

    monkeypatch.setattr(coverage, "_axis_categorical_levels", unexpected_prefix)
    transform = (Fraction(2), 0, Fraction(1, 2**53), 0, Fraction(1), Fraction(0))
    data = np.array([[2, 1]], dtype=np.uint32)
    levels = coverage.affine_categorical_levels(data, (1, 1), transform, (2,), 0.5)
    np.testing.assert_array_equal(next(levels), [[1]])


def test_priority_axis_sparse_classes_keep_clipped_coverage(monkeypatch):
    def unexpected_prefix(*args):
        pytest.fail("sparse IDs should not use the bounded prefix path")

    monkeypatch.setattr(coverage, "_axis_categorical_levels", unexpected_prefix)
    data = np.array([[1, 2**32 - 1]], dtype=np.uint32)
    for transform in [(2, 0, 0, 0, 1, 0), (2.0, 0, 0.0, 0, 1.0, 0.0)]:
        levels = coverage.affine_categorical_levels(data, (1, 1), transform, (2**32 - 1,), 0.5)
        np.testing.assert_array_equal(next(levels), [[2**32 - 1]])
