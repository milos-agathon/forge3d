"""P5.2: 3D Tiles SSE and traversal tests.

Tests screen-space error computation and LOD traversal behavior.
"""

import pytest
import json

from forge3d.tiles3d import (
    load_tileset,
    Tiles3dDataset,
    Tiles3dRenderer,
    SseParams,
    BoundingVolume,
)


class TestSseComputation:
    """Tests for Screen-Space Error computation."""

    def test_sse_factor(self):
        params = SseParams()
        assert params.viewport_height == 1080.0
        assert params.fov_y == pytest.approx(0.785398)
        assert params.sse_factor() == pytest.approx(1303.67565, rel=1e-6)

    def test_sse_decreases_with_distance(self):
        renderer = Tiles3dRenderer()
        renderer.set_viewport(800.0, 1.5707963267948966)  # 90-degree vertical FOV
        bounds = BoundingVolume("sphere", [0.0, 0.0, 0.0, 10.0])

        assert renderer.compute_sse(10.0, bounds, (0.0, 0.0, 100.0)) == pytest.approx(40.0)
        assert renderer.compute_sse(10.0, bounds, (0.0, 0.0, 1000.0)) == pytest.approx(4.0)
        assert renderer.compute_sse(1.0, bounds, (0.0, 0.0, 100.0)) == pytest.approx(4.0)

    def test_sse_at_zero_distance(self):
        renderer = Tiles3dRenderer()
        bv = BoundingVolume("sphere", [0.0, 0.0, 0.0, 10.0])
        camera = (0.0, 0.0, 0.0)  # At center
        
        sse = renderer.compute_sse(10.0, bv, camera)
        
        assert sse == float("inf")


class TestTraversal:
    """Tests for tileset traversal."""

    @pytest.fixture
    def sample_tileset_path(self, tmp_path):
        """Create a sample tileset for testing."""
        tileset_json = {
            "asset": {"version": "1.0"},
            "geometricError": 500.0,
            "root": {
                "boundingVolume": {"sphere": [0, 0, 0, 100]},
                "geometricError": 100.0,
                "refine": "REPLACE",
                "content": {"uri": "root.b3dm"},
                "children": [
                    {
                        "boundingVolume": {"sphere": [-50, 0, 0, 50]},
                        "geometricError": 20.0,
                        "content": {"uri": "left.b3dm"},
                        "children": [
                            {
                                "boundingVolume": {"sphere": [-50, -25, 0, 25]},
                                "geometricError": 5.0,
                                "content": {"uri": "left_front.b3dm"},
                            },
                            {
                                "boundingVolume": {"sphere": [-50, 25, 0, 25]},
                                "geometricError": 5.0,
                                "content": {"uri": "left_back.b3dm"},
                            },
                        ],
                    },
                    {
                        "boundingVolume": {"sphere": [50, 0, 0, 50]},
                        "geometricError": 20.0,
                        "content": {"uri": "right.b3dm"},
                    },
                ],
            },
        }
        
        path = tmp_path / "tileset.json"
        path.write_text(json.dumps(tileset_json), encoding="utf-8")
        return path

    def test_dataset_traverse_uses_native_sse(self, sample_tileset_path):
        dataset = Tiles3dDataset.from_tileset_json(sample_tileset_path)

        visible = dataset.traverse((0.0, 0.0, 200.0), sse_threshold=16.0)

        assert visible
        assert {"uri", "resolved_path", "sse", "depth"} <= set(visible[0])
        assert all(tile["uri"].endswith(".b3dm") for tile in visible)

    @pytest.mark.parametrize(
        ("camera", "threshold", "max_depth", "expected"),
        [
            ((0.0, 0.0, 10000.0), 16.0, 32, {"root.b3dm": 0}),
            ((0.0, 0.0, 50.0), 16.0, 32, {"left_front.b3dm": 2, "left_back.b3dm": 2, "right.b3dm": 1}),
            ((0.0, 0.0, 200.0), 4.0, 32, {"left_front.b3dm": 2, "left_back.b3dm": 2, "right.b3dm": 1}),
            ((0.0, 0.0, 200.0), 128.0, 32, {"left.b3dm": 1, "right.b3dm": 1}),
            ((0.0, 0.0, 10.0), 1.0, 1, {"left.b3dm": 1, "right.b3dm": 1}),
        ],
        ids=["far", "near", "low-threshold", "high-threshold", "depth-cap"],
    )
    def test_visible_tiles_and_depth(self, sample_tileset_path, camera, threshold, max_depth, expected):
        tileset = load_tileset(sample_tileset_path)
        renderer = Tiles3dRenderer(sse_threshold=threshold, max_depth=max_depth)
        visible = renderer.get_visible_tiles(tileset, camera)

        assert len(visible) == len(expected)
        assert {entry.tile.content_uri(): entry.depth for entry in visible} == expected



if __name__ == "__main__":
    pytest.main([__file__, "-v"])
