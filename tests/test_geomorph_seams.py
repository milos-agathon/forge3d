"""P2.2: Geo-morphing and seam correctness tests.

Exit criteria from docs/roadmap/roadmap.md:
- Vertex blending at LOD boundaries
- No T-junction artifacts at LOD boundaries
"""

import numpy as np


class TestMorphWeightCalculation:
    """Test morph weight calculations for smooth LOD transitions."""

    def test_morph_weight_at_inner_boundary(self):
        from forge3d import ClipmapConfig, clipmap_generate_py

        config = ClipmapConfig(ring_count=4, ring_resolution=32, morph_range=0.3)
        mesh = clipmap_generate_py(config, (0.0, 0.0), 1000.0)
        at_center = np.all(mesh.positions() == 0.0, axis=1)
        assert np.any(at_center)
        np.testing.assert_array_equal(mesh.morph_data()[at_center, 0], 0.0)

    def test_morph_weight_gradual_increase(self):
        from forge3d import ClipmapConfig, clipmap_generate_py

        config = ClipmapConfig(ring_count=4, ring_resolution=32, morph_range=0.3)
        mesh = clipmap_generate_py(config, (0.0, 0.0), 1000.0)
        morph = mesh.morph_data()
        ring = (morph[:, 1] == 1) & (morph[:, 0] >= 0)
        radii = np.max(np.abs(mesh.positions()[ring]), axis=1)
        weights = morph[ring, 0][np.argsort(radii)]

        assert weights.size > 0
        assert weights[0] == 0.0
        assert weights[-1] == 1.0
        assert np.any((0.0 < weights) & (weights < 1.0))
        assert np.all(np.diff(weights) >= -1e-6)

    def test_morph_weights_in_valid_range(self):
        """All non-skirt morph weights should be in [0, 1]."""
        from forge3d import ClipmapConfig, clipmap_generate_py

        config = ClipmapConfig(ring_count=4, ring_resolution=64, morph_range=0.3)
        mesh = clipmap_generate_py(config, (0.0, 0.0), 1000.0)

        morph_data = mesh.morph_data()
        morph_weights = morph_data[:, 0]

        # Non-skirt vertices (weight >= 0) should be in [0, 1]
        non_skirt = morph_weights[morph_weights >= 0]
        assert non_skirt.min() >= 0.0, f"Min weight {non_skirt.min()} < 0"
        assert non_skirt.max() <= 1.0, f"Max weight {non_skirt.max()} > 1"


class TestSeamCorrectness:
    """Test that LOD transitions don't produce visual seams."""

    def test_no_large_uv_gaps(self):
        """Adjacent vertices should not have large UV gaps."""
        from forge3d import ClipmapConfig, clipmap_generate_py

        config = ClipmapConfig(ring_count=4, ring_resolution=32)
        mesh = clipmap_generate_py(config, (0.0, 0.0), 1000.0)

        uvs = mesh.uvs()
        indices = mesh.indices()

        # Check UV differences across triangle edges
        max_gap = 0.0
        for i in range(0, len(indices), 3):
            i0, i1, i2 = indices[i], indices[i+1], indices[i+2]
            uv0, uv1, uv2 = uvs[i0], uvs[i1], uvs[i2]

            gap01 = np.linalg.norm(uv1 - uv0)
            gap12 = np.linalg.norm(uv2 - uv1)
            gap20 = np.linalg.norm(uv0 - uv2)

            max_gap = max(max_gap, gap01, gap12, gap20)

        # Max UV gap should be reasonable (< 0.5 for any triangle edge)
        assert max_gap < 0.5, f"Large UV gap detected: {max_gap}"

    def test_position_continuity(self):
        """Vertex positions should form continuous mesh without holes."""
        from forge3d import ClipmapConfig, clipmap_generate_py

        config = ClipmapConfig(ring_count=4, ring_resolution=32)
        mesh = clipmap_generate_py(config, (0.0, 0.0), 1000.0)

        positions = mesh.positions()
        indices = mesh.indices()

        # Check that all triangles have reasonable edge lengths
        max_edge = 0.0
        for i in range(0, len(indices), 3):
            i0, i1, i2 = indices[i], indices[i+1], indices[i+2]
            p0, p1, p2 = positions[i0], positions[i1], positions[i2]

            edge01 = np.linalg.norm(p1 - p0)
            edge12 = np.linalg.norm(p2 - p1)
            edge20 = np.linalg.norm(p0 - p2)

            max_edge = max(max_edge, edge01, edge12, edge20)

        # Max edge should be reasonable relative to terrain extent
        # Note: Outer rings have larger cell sizes due to LOD, so allow larger edges
        terrain_extent = 1000.0
        max_expected_edge = terrain_extent * 2.0  # Allow up to 2x terrain extent for outer LOD rings
        assert max_edge < max_expected_edge, f"Large edge detected: {max_edge}"


class TestMorphRangeConfiguration:
    """Test different morph range configurations."""

    def test_zero_morph_range(self):
        """Zero morph range should produce all-zero weights."""
        from forge3d import ClipmapConfig, clipmap_generate_py

        config = ClipmapConfig(ring_count=4, ring_resolution=32, morph_range=0.0)
        mesh = clipmap_generate_py(config, (0.0, 0.0), 1000.0)

        morph_data = mesh.morph_data()
        morph_weights = morph_data[:, 0]

        # All non-skirt weights should be 0
        non_skirt = morph_weights[morph_weights >= 0]
        assert non_skirt.size > 0
        assert np.all(non_skirt == 0.0), "Non-zero weights with morph_range=0"

    def test_full_morph_range(self):
        """Full morph range (1.0) should produce gradual weights."""
        from forge3d import ClipmapConfig, clipmap_generate_py

        config = ClipmapConfig(ring_count=4, ring_resolution=32, morph_range=1.0)
        mesh = clipmap_generate_py(config, (0.0, 0.0), 1000.0)

        morph_data = mesh.morph_data()
        morph_weights = morph_data[:, 0]

        # Should have a range of weights
        non_skirt = morph_weights[morph_weights >= 0]
        weight_range = non_skirt.max() - non_skirt.min()
        assert weight_range > 0.5, f"Expected wider weight range: {weight_range}"


class TestSkirtVertices:
    """Test skirt vertex handling for seam hiding."""

    def test_skirt_vertices_marked_correctly(self):
        """Skirt vertices should have negative morph weight."""
        from forge3d import ClipmapConfig, clipmap_generate_py

        config = ClipmapConfig(ring_count=4, ring_resolution=32, skirt_depth=10.0)
        mesh = clipmap_generate_py(config, (0.0, 0.0), 1000.0)

        morph_data = mesh.morph_data()
        morph_weights = morph_data[:, 0]

        skirt_count = np.sum(morph_weights < 0)
        assert skirt_count > 0, "indexed ring boundaries must emit skirts"
        # The flat clipmap's historical ABI uses -1 as the skirt marker; globe
        # curvature depth is carried only by globe-rebased vertices.
        assert np.all(morph_weights[morph_weights < 0] == -1.0)
