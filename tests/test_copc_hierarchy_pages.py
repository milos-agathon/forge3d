import io
import struct
import pytest
from forge3d.pointcloud import CopcDataset, OctreeKey, OctreeBounds


def test_follow_pages_and_keep_empty_parents():
    dataset = CopcDataset.__new__(CopcDataset)
    dataset._hierarchy = {}
    dataset._info = {"root_hier_offset": 0, "root_hier_size": 64, "spacing": 1}
    dataset._root_bounds = OctreeBounds((0, 0, 0), (4, 4, 4))
    page_reference = struct.pack("<iiiiQii", 0, 0, 0, 0, 0, 64, -1)
    with pytest.raises(ValueError, match="cyclic"):
        dataset._load_hierarchy_pages(io.BytesIO(page_reference * 2))


def test_copc_file_constructor_follows_real_laz_hierarchy():
    from pathlib import Path
    path = Path(__file__).parent / "data" / "copc" / "hierarchy-pages.copc.laz"
    dataset = CopcDataset(path)
    assert dataset._is_copc
    assert dataset._header["point_count"] == 50
    assert dataset.node_count == 3
    assert dataset.root_node().point_count == 0
    parent, = dataset.children(OctreeKey.root())
    assert parent.point_count == 0
    child, = dataset.children(parent.key)
    assert child.point_count == 50 and child.key.depth == 2
