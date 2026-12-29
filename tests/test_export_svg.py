"""Tests for SVG export functionality (P5-export).

Tests:
- SVG generation from VectorScene
- Polygon rendering (simple and with holes)
- Polyline rendering
- Label rendering with halos
- Bounds calculation
- XML validity
"""

import pytest
import xml.etree.ElementTree as ET
from pathlib import Path
import tempfile

from forge3d.export import (
    VectorScene,
    Bounds,
    generate_svg,
    export_svg,
    export_pdf,
    validate_svg,
)

pytestmark = pytest.mark.usefixtures("pro_license")


class TestBounds:
    """Test Bounds class."""

    def test_bounds_creation(self):
        """Test basic bounds creation."""
        bounds = Bounds(min_x=0, min_y=0, max_x=100, max_y=100)
        assert bounds.width == 100
        assert bounds.height == 100
        assert bounds.center == (50, 50)

    def test_bounds_from_points(self):
        """Test bounds from point list."""
        points = [(10, 20), (30, 40), (5, 35)]
        bounds = Bounds.from_points(points)
        assert bounds is not None
        assert bounds.min_x == 5
        assert bounds.min_y == 20
        assert bounds.max_x == 30
        assert bounds.max_y == 40

    def test_bounds_empty_points(self):
        """Test bounds from empty point list."""
        bounds = Bounds.from_points([])
        assert bounds is None

    def test_bounds_expand(self):
        """Test bounds expansion."""
        bounds = Bounds(min_x=0, min_y=0, max_x=10, max_y=10)
        bounds.expand_to_include(20, -5)
        assert bounds.min_x == 0
        assert bounds.min_y == -5
        assert bounds.max_x == 20
        assert bounds.max_y == 10

    def test_bounds_padding(self):
        """Test bounds with padding."""
        bounds = Bounds(min_x=10, min_y=10, max_x=90, max_y=90)
        padded = bounds.with_padding(5)
        assert padded.min_x == 5
        assert padded.min_y == 5
        assert padded.max_x == 95
        assert padded.max_y == 95


class TestVectorScene:
    """Test VectorScene class."""

    def test_compute_bounds(self):
        """Test bounds computation."""
        scene = VectorScene()
        scene.add_polygon(exterior=[(10, 10), (90, 10), (50, 90)])
        scene.add_polyline(path=[(0, 50), (100, 50)])

        bounds = scene.compute_bounds()
        assert bounds.min_x == 0
        assert bounds.max_x == 100
        assert bounds.min_y == 10
        assert bounds.max_y == 90

    def test_clear(self):
        """Test clearing scene."""
        scene = VectorScene()
        assert not scene.polygons and not scene.polylines and not scene.labels
        scene.add_polygon(exterior=[(0, 0), (1, 0), (0, 1)])
        scene.add_polyline(path=[(0, 0), (1, 1)])
        scene.add_label(text="Test", position=(0.5, 0.5))

        assert len(scene.polygons) == len(scene.polylines) == len(scene.labels) == 1
        scene.clear()
        assert len(scene.polygons) == 0
        assert len(scene.polylines) == 0
        assert len(scene.labels) == 0


class TestSvgGeneration:
    """Test SVG generation."""

    def test_empty_svg(self):
        """Test SVG from empty scene."""
        scene = VectorScene()
        assert scene.compute_bounds() == Bounds(0, 0, 100, 100)
        svg = generate_svg(scene, width=640, height=480)
        assert ET.fromstring(svg).attrib["viewBox"] == "0 0 640 480"

        assert '<?xml version="1.0"' in svg
        assert '<svg' in svg
        assert '</svg>' in svg
        assert validate_svg(svg)

    def test_polygon_svg(self):
        """Test SVG with polygon."""
        scene = VectorScene()
        scene.add_polygon(
            exterior=[(10, 10), (90, 10), (50, 90)],
            fill_color=(1, 0, 0, 1),
            stroke_color=(0, 0, 0, 1),
            stroke_width=2.0,
        )

        assert len(scene.polygons) == 1
        assert scene.polygons[0].style.fill_color == (1, 0, 0, 1)
        assert scene.polygons[0].style.stroke_width == 2.0
        svg = generate_svg(scene, width=100, height=100)
        polygon = ET.fromstring(svg).find("{http://www.w3.org/2000/svg}polygon")
        assert polygon is not None
        assert polygon.attrib["fill"] == "#ff0000"
        assert polygon.attrib["stroke"] == "#000000"
        assert float(polygon.attrib["stroke-width"]) == 2.0
        assert validate_svg(svg)

    def test_polygon_with_holes_svg(self):
        """Test SVG with polygon containing holes."""
        scene = VectorScene()
        scene.add_polygon(
            exterior=[(0, 0), (100, 0), (100, 100), (0, 100)],
            holes=[[(25, 25), (75, 25), (75, 75), (25, 75)]],
        )

        svg = generate_svg(scene)
        assert '<path' in svg
        assert 'fill-rule="evenodd"' in svg
        assert validate_svg(svg)

    def test_polyline_svg(self):
        """Test SVG with polyline."""
        scene = VectorScene()
        scene.add_polyline(
            path=[(0, 50), (100, 50)],
            stroke_color=(0, 0, 1, 1),
            stroke_width=2.0,
        )

        svg = generate_svg(scene)
        assert '<polyline' in svg
        assert 'stroke="#0000ff"' in svg
        assert 'fill="none"' in svg
        assert validate_svg(svg)

    def test_label_svg(self):
        """Test SVG with labels."""
        scene = VectorScene()
        scene.add_label(
            text="Mountain Peak",
            position=(50, 50),
            font_size=14,
            halo_width=2.0,
        )

        svg = generate_svg(scene, include_labels=True)
        assert '<path' in svg
        assert '<text' not in svg
        assert validate_svg(svg)
        disabled = generate_svg(scene, include_labels=False)
        assert '<path' not in disabled
        assert '<text' not in disabled
        assert 'Mountain Peak' not in disabled

    def test_label_halo_svg(self):
        """Test SVG label with halo."""
        scene = VectorScene()
        scene.add_label(
            text="Label",
            position=(50, 50),
            font_size=14,
            halo_width=2.0,
            halo_color=(1, 1, 1, 0.8),
        )

        assert len(scene.labels) == 1
        assert scene.labels[0].text == "Label"
        assert scene.labels[0].style.halo_width == 2.0
        svg = generate_svg(scene)
        # Halo and fill are two copies of the same native outline path.
        assert svg.count('<path') == 2
        assert 'stroke=' in svg  # Halo uses stroke

    def test_background_color(self):
        """Test SVG with background color."""
        scene = VectorScene()
        svg = generate_svg(scene, background=(0.9, 0.9, 0.9, 1.0))
        assert '<rect' in svg
        assert validate_svg(svg)

    @pytest.mark.parametrize(("precision", "first_pair"), [(1, "0.1,0.9"), (6, "0.123457,0.876543")])
    def test_coordinate_precision(self, precision, first_pair):
        scene = VectorScene()
        scene.add_polygon(exterior=[(0.123456789, 0.123456789), (1, 0), (0.5, 1)])

        root = ET.fromstring(generate_svg(scene, precision=precision, width=1, height=1, bounds=Bounds(0, 0, 1, 1)))
        polygon = root.find("{http://www.w3.org/2000/svg}polygon")
        assert polygon is not None
        assert polygon.attrib["points"].split()[0] == first_pair

    def test_xml_escape(self):
        """Label source text is replaced entirely by safe outline geometry."""
        scene = VectorScene()
        scene.add_label(text="<Test & Label>", position=(50, 50), halo_width=0)

        svg = generate_svg(scene)
        assert '<path' in svg
        assert '<text' not in svg
        assert '<Test & Label>' not in svg
        assert validate_svg(svg)


class TestSvgExport:
    """Test SVG file export."""

    def test_export_svg_file(self):
        """Test exporting SVG to file."""
        scene = VectorScene()
        scene.add_polygon(exterior=[(0, 0), (100, 0), (50, 100)])
        scene.add_polyline(path=[(0, 50), (100, 50)])
        scene.add_label(text="Test", position=(50, 50))

        with tempfile.NamedTemporaryFile(suffix='.svg', delete=False) as f:
            path = Path(f.name)

        try:
            export_svg(scene, path)
            assert path.exists()

            content = path.read_text(encoding='utf-8')
            assert '<?xml version' in content
            assert '<svg' in content
            assert '<polygon' in content
            assert '<polyline' in content
            assert '<path' in content
            assert '<text' not in content
            assert validate_svg(content)
        finally:
            path.unlink(missing_ok=True)

    def test_export_with_custom_bounds(self, tmp_path):
        scene = VectorScene()
        scene.add_polygon(exterior=[(0, 0), (10, 0), (5, 10)])
        path = tmp_path / "bounds.svg"
        bounds = Bounds(min_x=-10, min_y=-20, max_x=30, max_y=20)

        export_svg(scene, path, width=400, height=200, bounds=bounds)

        polygon = ET.parse(path).find("{*}polygon")
        assert polygon is not None
        points = [tuple(map(float, xy.split(","))) for xy in polygon.attrib["points"].split()]
        assert points == [(100.0, 100.0), (200.0, 100.0), (150.0, 50.0)]


class TestPdfExport:
    """Test PDF export (requires cairosvg)."""

    def test_pdf_export_import_error(self, tmp_path, monkeypatch):
        import sys

        scene = VectorScene()
        scene.add_polygon(exterior=[(0, 0), (100, 0), (50, 100)])
        path = tmp_path / "export.pdf"

        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "cairosvg", None)
            with pytest.raises(ImportError, match="cairosvg is required for PDF export"):
                export_pdf(scene, path)
        assert not path.exists()

        try:
            __import__("cairosvg")
        except (ImportError, OSError):
            return
        export_pdf(scene, path)
        assert path.read_bytes().startswith(b"%PDF-")


class TestSvgValidation:
    """Test SVG validation."""

    def test_valid_svg(self):
        """Test valid SVG passes validation."""
        svg = '<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"></svg>'
        assert validate_svg(svg)

    def test_valid_svg_with_dimensions(self):
        """Test valid SVG with width/height."""
        svg = '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"></svg>'
        assert validate_svg(svg)

    def test_invalid_xml(self):
        """Test invalid XML fails validation."""
        svg = '<svg><unclosed>'
        with pytest.raises(ET.ParseError):
            validate_svg(svg)

    def test_missing_viewbox_and_dimensions(self):
        """Test SVG without viewBox or dimensions fails."""
        svg = '<svg xmlns="http://www.w3.org/2000/svg"></svg>'
        assert not validate_svg(svg)


class TestColorConversion:
    """Test color conversion utilities."""

    def test_transparent_color(self):
        """Test semi-transparent color conversion."""
        scene = VectorScene()
        scene.add_polygon(
            exterior=[(0, 0), (1, 0), (0.5, 1)],
            fill_color=(1.0, 0.0, 0.0, 0.5),  # 50% transparent red
        )
        svg = generate_svg(scene)
        assert 'rgba(255,0,0,0.50)' in svg

    def test_fully_transparent_no_fill(self):
        """Test fully transparent fill becomes 'none'."""
        scene = VectorScene()
        scene.add_polygon(
            exterior=[(0, 0), (1, 0), (0.5, 1)],
            fill_color=(1.0, 0.0, 0.0, 0.0),  # Fully transparent
        )
        svg = generate_svg(scene)
        assert 'fill="none"' in svg


class TestIntegration:
    """Integration tests with complex scenes."""

    def test_complex_scene(self):
        """Test scene with multiple elements."""
        scene = VectorScene()

        # Multiple polygons
        for i in range(5):
            scene.add_polygon(
                exterior=[(i*20, 0), (i*20+15, 0), (i*20+7.5, 15)],
                fill_color=(i/5, 0, 1-i/5, 0.8),
            )

        # Multiple polylines
        for i in range(3):
            scene.add_polyline(
                path=[(0, i*30+20), (100, i*30+20)],
                stroke_color=(0, 0, 0, 1),
                stroke_width=1+i,
            )

        # Multiple labels
        for i, name in enumerate(["A", "B", "C"]):
            scene.add_label(
                text=name,
                position=(25+i*25, 80),
                font_size=12+i*2,
            )

        svg = generate_svg(scene, width=800, height=600)

        # Verify all elements present
        assert svg.count('<polygon') == 5
        assert svg.count('<polyline') == 3
        # Labels have 2 identical outline paths each (halo + main)
        assert svg.count('<path') == 6
        assert '<text' not in svg

        # Validate XML
        assert validate_svg(svg)

    def test_large_coordinate_values(self):
        """Test with large coordinate values (geographic-like)."""
        scene = VectorScene()

        # Simulate lat/lon coordinates
        scene.add_polygon(
            exterior=[
                (-122.4194, 37.7749),
                (-122.4000, 37.7749),
                (-122.4100, 37.7900),
            ]
        )

        bounds = Bounds(
            min_x=-122.5,
            min_y=37.7,
            max_x=-122.3,
            max_y=37.9,
        )

        svg = generate_svg(scene, bounds=bounds, precision=4)
        polygon = ET.fromstring(svg).find("{*}polygon")
        assert polygon is not None
        assert polygon.attrib["points"] == "322.4000,375.3000 400.0000,375.3000 360.0000,330.0000"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
