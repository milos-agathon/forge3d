"""Aligned priority levels must count valid source cells at every scale."""
from collections import Counter

import numpy as np
import pytest

from forge3d import _categorical_coverage as coverage


def _reference(data, step, priority, minimum):
    def winner(block):
        counts = Counter(map(int, block.flat))
        counts.pop(0, None)
        valid = sum(counts.values())
        for index in priority:
            if counts[index] and counts[index] / valid >= minimum:
                return index
        return min(counts, key=lambda index: (-counts[index], index), default=0)

    return np.array([
        [winner(data[y:y + step, x:x + step]) for x in range(0, data.shape[1], step)]
        for y in range(0, data.shape[0], step)
    ], dtype=np.uint32)


@pytest.mark.parametrize("shape", [(1, 1), (1, 13), (11, 1), (13, 19), (97, 193)])
@pytest.mark.parametrize("minimum", [0.0, 2 / 11, 0.5, 1.0])
def test_priority_levels_match_original_cell_counts(shape, minimum):
    data = np.random.default_rng(59).integers(0, 5, size=shape, dtype=np.uint32)[:, ::-1]
    priority = (5, 4, 2)
    levels = list(coverage.aligned_priority_levels(data, priority, minimum))
    assert len(levels) == (max(shape) - 1).bit_length()
    for level, actual in enumerate(levels, 1):
        assert actual.dtype == np.uint32
        np.testing.assert_array_equal(actual, _reference(data, 2**level, priority, minimum))


def test_priority_levels_do_not_sort_each_small_block(monkeypatch):
    # The larger row crosses batch boundaries. Missing IDs and repeated
    # zero values must not produce winners, even with a zero threshold.
    data = np.zeros((3, 10001), dtype=np.uint32)
    data[:, 1::5] = 2
    data[:, 4::7] = 1
    calls = 0
    original = np.unique

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "unique", counted)
        first = next(coverage.aligned_priority_levels(data, (3, 1), 0.0))
    assert calls <= 1
    np.testing.assert_array_equal(first, _reference(data, 2, (3, 1), 0.0))


def test_sparse_uint32_ids_do_not_size_dense_count_tables():
    high = 2**32 - 1
    data = np.array([[high, 4, 0], [1, high, 1]], dtype=np.uint32)
    levels = list(coverage.aligned_priority_levels(data, (4, high), 0.5))
    np.testing.assert_array_equal(levels[0], [[high, 1]])
    np.testing.assert_array_equal(levels[1], [[1]])
