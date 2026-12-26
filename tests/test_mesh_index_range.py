import warnings

import numpy as np
import pytest

from forge3d.mesh import make_mesh


@pytest.mark.parametrize("dtype,value", [(np.uint64, 2**32), (np.int64, -1), (np.int64, 2**32)])
def test_reject_indices_before_narrowing(dtype, value):
    with pytest.raises(RuntimeError, match="range"):
        make_mesh(np.zeros((3, 3), np.float32), np.array([[value, 1, 2]], dtype=dtype))


@pytest.mark.parametrize("dtype", [np.uint32, np.int64])
def test_preserve_in_range_indices(dtype):
    indices = np.array([[0, 1, 2]], dtype=dtype)
    mesh = make_mesh(np.zeros((3, 3), np.float32), indices)
    np.testing.assert_array_equal(mesh["indices"], indices)
    assert mesh["indices"].dtype == np.uint32


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64, np.uint64])
def test_repeated_indices_warn_once_per_mesh_and_count_each_triangle_once(dtype):
    # Coincident positions alone do not count as a repeated index.
    vertices = np.zeros((3, 3), dtype=np.float32)
    indices = np.tile(np.array([0, 1, 2], dtype=dtype), (65539, 1))
    indices[[0, 65535, 65536, -1]] = [[1, 1, 2], [0, 2, 2], [2, 1, 2], [0, 0, 0]]
    indices.flags.writeable = False

    with pytest.warns(UserWarning, match=r"^Mesh contains 4 degenerate triangles \(repeated vertices\)$") as seen:
        mesh = make_mesh(vertices, indices)

    assert len(seen) == 1
    assert mesh["triangle_count"] == len(indices)
    np.testing.assert_array_equal(mesh["indices"], indices)
    assert mesh["vertices"] is vertices
    if dtype is np.uint32:
        assert mesh["indices"] is indices


@pytest.mark.parametrize("count", [0, 1, 65536])
def test_distinct_indices_do_not_warn(count):
    vertices = np.zeros((3, 3), dtype=np.float32)
    indices = np.tile(np.array([2, 1, 0], dtype=np.uint32), (count, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mesh = make_mesh(vertices, indices)
    assert mesh["triangle_count"] == count


def test_large_mesh_checks_indices_in_bounded_batches(monkeypatch):
    indices = np.tile(np.array([2, 1, 0], dtype=np.uint32), (131073, 1))
    vertices = np.zeros((3, 3), dtype=np.float32)
    batches = []
    count = np.count_nonzero

    def observe(mask, *args, **kwargs):
        batches.append(mask.size)
        return count(mask, *args, **kwargs)

    monkeypatch.setattr(np, "count_nonzero", observe)
    make_mesh(vertices, indices)
    # Check the amount of work and maximum mask size without a clock limit.
    assert sum(batches) == len(indices)
    assert len(batches) < 10
    assert max(batches) <= 65536
