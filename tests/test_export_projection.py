"""Tests for vector export projection utilities (P5-export).

Tests:
- 2D to screen coordinate mapping
- Bounds calculation from geometry
"""

import pytest
import numpy as np

from forge3d.export import Bounds


class TestPythonProjection:
    """Test Python-side projection utilities."""

    @pytest.mark.parametrize(("bounds", "size", "samples"), [
        ((0, 0, 100, 100), (800, 600), [((0, 0), (0, 600)), ((100, 100), (800, 0)), ((50, 50), (400, 300))]),
        ((0, 0, 200, 100), (800, 400), [((50, 25), (200, 300))]),
        ((-100, -100, 100, 100), (400, 400), [((0, 0), (200, 200)), ((-100, -100), (0, 400))]),
        ((-1e10, -1e10, 1e10, 1e10), (100, 100), [((0, 0), (50, 50))]),
        ((0, 0, 100, 100), (1, 1), [((50, 50), (0.5, 0.5))]),
    ], ids=["corners", "non-square", "signed", "large", "one-pixel"])
    def test_2d_to_screen_corners(self, bounds, size, samples):
        from forge3d.export import _project_to_screen

        for (x, y), expected in samples:
            assert _project_to_screen(x, y, Bounds(*bounds), *size) == pytest.approx(expected, abs=0.01)

    def test_2d_to_screen_degenerate_bounds(self):
        """Test projection with zero-width or zero-height bounds."""
        from forge3d.export import _project_to_screen

        # Zero-width bounds (vertical line)
        bounds = Bounds(min_x=50, min_y=0, max_x=50, max_y=100)
        width, height = 100, 100

        x, y = _project_to_screen(50, 50, bounds, width, height)
        # Should not crash, x should be normalized somehow
        assert not np.isnan(x)
        assert not np.isnan(y)


class TestBoundsCalculation:
    """Test bounds calculation utilities."""

    def test_bounds_with_labels(self):
        """Test bounds include label positions."""
        from forge3d.export import VectorScene

        scene = VectorScene()
        scene.add_polygon(exterior=[(0, 0), (10, 0), (5, 10)])
        scene.add_label(text="Far Label", position=(100, 100))

        bounds = scene.compute_bounds()

        assert bounds.max_x == 100
        assert bounds.max_y == 100


class TestProjectionIntegration:
    """Integration tests for projection pipeline."""

    def test_round_trip_coordinates(self):
        """Test that projection produces valid screen coordinates."""
        from forge3d.export import VectorScene, generate_svg
        import xml.etree.ElementTree as ET

        # Create scene with known coordinates
        scene = VectorScene()
        scene.add_polygon(exterior=[(0, 0), (100, 0), (50, 100)])

        bounds = Bounds(min_x=0, min_y=0, max_x=100, max_y=100)
        svg = generate_svg(scene, width=100, height=100, bounds=bounds)

        # Parse SVG and extract polygon points
        root = ET.fromstring(svg)
        # Find polygon element
        polygon = root.find('.//{http://www.w3.org/2000/svg}polygon')
        if polygon is None:
            polygon = root.find('.//polygon')

        assert polygon is not None
        points_str = polygon.get('points')

        # Parse points
        points = []
        for pair in points_str.split():
            x, y = pair.split(',')
            points.append((float(x), float(y)))

        assert points == [(0, 100), (100, 100), (50, 0)]


class TestProjectionEdgeCases:
    """Test edge cases in projection."""

    def test_very_small_bounds(self):
        """Test projection with very small coordinate range."""
        from forge3d.export import _project_to_screen

        bounds = Bounds(min_x=0, min_y=0, max_x=1e-10, max_y=1e-10)
        width, height = 100, 100

        # Should not produce NaN or Inf
        x, y = _project_to_screen(0, 0, bounds, width, height)
        assert np.isfinite(x)
        assert np.isfinite(y)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
