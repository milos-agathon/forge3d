# tests/test_style_visual.py
"""Visual diff tests for style-driven rendering.

These tests verify that style spec application produces visually
different output compared to default styling.
"""

from __future__ import annotations

import pytest

from forge3d.style import (
    parse_style,
    evaluate_color_expr,
    paint_to_vector_style,
)
from forge3d.style_expressions import evaluate, EvalContext

pytestmark = pytest.mark.usefixtures("pro_license")


# Test style with data-driven expressions
EXPRESSION_STYLE = {
    "version": 8,
    "name": "Expression Test Style",
    "sources": {},
    "layers": [
        {
            "id": "roads-width",
            "type": "line",
            "source": "composite",
            "source-layer": "road",
            "paint": {
                "line-color": ["match", ["get", "class"],
                    "motorway", "#ff0000",
                    "primary", "#ffa500",
                    "secondary", "#ffff00",
                    "#888888"
                ],
                "line-width": ["interpolate", ["linear"], ["zoom"],
                    5, 1,
                    10, 2,
                    15, 4,
                    20, 8
                ]
            }
        },
        {
            "id": "buildings",
            "type": "fill",
            "source": "composite",
            "source-layer": "building",
            "paint": {
                "fill-color": ["step", ["get", "height"],
                    "#e0e0e0",
                    10, "#c0c0c0",
                    50, "#a0a0a0",
                    100, "#808080"
                ],
                "fill-opacity": 0.8
            }
        },
        {
            "id": "labels",
            "type": "symbol",
            "source": "composite",
            "source-layer": "place_label",
            "layout": {
                "text-field": "{name}",
                "text-size": ["interpolate", ["linear"], ["zoom"],
                    8, 10,
                    12, 14,
                    16, 18
                ]
            },
            "paint": {
                "text-color": ["case",
                    [">", ["get", "population"], 1000000], "#000000",
                    [">", ["get", "population"], 100000], "#333333",
                    "#666666"
                ]
            }
        }
    ]
}


class TestExpressionEvaluation:
    """Test expression evaluation functions."""

    def test_interpolate_linear_zoom(self):
        """Test linear zoom interpolation."""
        expr = ["interpolate", ["linear"], ["zoom"], 5, 1, 15, 10]
        
        ctx = EvalContext(properties={}, zoom=5.0)
        assert evaluate(expr, ctx) == 1
        
        ctx = EvalContext(properties={}, zoom=10.0)
        result = evaluate(expr, ctx)
        assert abs(result - 5.5) < 0.1
        
        ctx = EvalContext(properties={}, zoom=15.0)
        assert evaluate(expr, ctx) == 10

    def test_interpolate_exponential(self):
        """Test exponential interpolation."""
        expr = ["interpolate", ["exponential", 2], ["zoom"], 0, 1, 10, 100]
        
        ctx = EvalContext(properties={}, zoom=0.0)
        assert evaluate(expr, ctx) == 1
        
        assert evaluate(expr, EvalContext(properties={}, zoom=5.0)) == pytest.approx(4.0)
        assert evaluate(expr, EvalContext(properties={}, zoom=10.0)) == 100

    def test_step_function(self):
        """Test step function."""
        expr = ["step", ["get", "height"], "small", 10, "medium", 50, "large"]
        
        ctx = EvalContext(properties={"height": 5}, zoom=10.0)
        assert evaluate(expr, ctx) == "small"
        
        ctx = EvalContext(properties={"height": 25}, zoom=10.0)
        assert evaluate(expr, ctx) == "medium"
        
        ctx = EvalContext(properties={"height": 100}, zoom=10.0)
        assert evaluate(expr, ctx) == "large"

    def test_match_expression(self):
        """Test match expression."""
        expr = ["match", ["get", "type"],
            "highway", "#ff0000",
            "street", "#00ff00",
            "#888888"
        ]
        
        ctx = EvalContext(properties={"type": "highway"}, zoom=10.0)
        assert evaluate(expr, ctx) == "#ff0000"
        
        ctx = EvalContext(properties={"type": "street"}, zoom=10.0)
        assert evaluate(expr, ctx) == "#00ff00"
        
        ctx = EvalContext(properties={"type": "path"}, zoom=10.0)
        assert evaluate(expr, ctx) == "#888888"

    def test_match_with_array_labels(self):
        """Test match with array of labels."""
        expr = ["match", ["get", "class"],
            ["motorway", "trunk"], "major",
            ["primary", "secondary"], "medium",
            "minor"
        ]
        
        ctx = EvalContext(properties={"class": "motorway"}, zoom=10.0)
        assert evaluate(expr, ctx) == "major"
        
        ctx = EvalContext(properties={"class": "trunk"}, zoom=10.0)
        assert evaluate(expr, ctx) == "major"
        
        ctx = EvalContext(properties={"class": "primary"}, zoom=10.0)
        assert evaluate(expr, ctx) == "medium"

    def test_case_expression(self):
        """Test case expression."""
        expr = ["case",
            [">", ["get", "population"], 1000000], "large",
            [">", ["get", "population"], 100000], "medium",
            "small"
        ]
        
        ctx = EvalContext(properties={"population": 5000000}, zoom=10.0)
        assert evaluate(expr, ctx) == "large"
        
        ctx = EvalContext(properties={"population": 500000}, zoom=10.0)
        assert evaluate(expr, ctx) == "medium"
        
        ctx = EvalContext(properties={"population": 10000}, zoom=10.0)
        assert evaluate(expr, ctx) == "small"

    def test_coalesce(self):
        """Test coalesce expression."""
        expr = ["coalesce", ["get", "name_en"], ["get", "name"], "Unknown"]
        
        ctx = EvalContext(properties={"name": "Test"}, zoom=10.0)
        assert evaluate(expr, ctx) == "Test"
        
        ctx = EvalContext(properties={"name_en": "English", "name": "Native"}, zoom=10.0)
        assert evaluate(expr, ctx) == "English"
        
        ctx = EvalContext(properties={}, zoom=10.0)
        assert evaluate(expr, ctx) == "Unknown"

    def test_math_expressions(self):
        """Test math expressions."""
        ctx = EvalContext(properties={}, zoom=10.0)
        
        assert evaluate(["+", 1, 2, 3], ctx) == 6
        assert evaluate(["*", 2, 3, 4], ctx) == 24
        assert evaluate(["-", 10, 3], ctx) == 7
        assert evaluate(["/", 20, 4], ctx) == 5
        assert evaluate(["^", 2, 3], ctx) == 8
        assert evaluate(["sqrt", 16], ctx) == 4

    def test_comparison_expressions(self):
        """Test comparison expressions."""
        ctx = EvalContext(properties={"value": 50}, zoom=10.0)
        
        assert evaluate(["==", ["get", "value"], 50], ctx) is True
        assert evaluate(["!=", ["get", "value"], 100], ctx) is True
        assert evaluate([">", ["get", "value"], 25], ctx) is True
        assert evaluate(["<", ["get", "value"], 75], ctx) is True
        assert evaluate([">=", ["get", "value"], 50], ctx) is True
        assert evaluate(["<=", ["get", "value"], 50], ctx) is True

    def test_logic_expressions(self):
        """Test logic expressions."""
        ctx = EvalContext(properties={"a": 1, "b": 2}, zoom=10.0)
        
        assert evaluate(["all", [">", ["get", "a"], 0], [">", ["get", "b"], 0]], ctx) is True
        assert evaluate(["any", [">", ["get", "a"], 10], [">", ["get", "b"], 0]], ctx) is True
        assert evaluate(["!", [">", ["get", "a"], 10]], ctx) is True

    def test_string_expressions(self):
        """Test string expressions."""
        ctx = EvalContext(properties={"name": "Test"}, zoom=10.0)
        
        assert evaluate(["concat", "Hello ", ["get", "name"]], ctx) == "Hello Test"
        assert evaluate(["upcase", ["get", "name"]], ctx) == "TEST"
        assert evaluate(["downcase", "HELLO"], ctx) == "hello"

    def test_color_rgb_rgba(self):
        """Test rgb/rgba color constructors."""
        ctx = EvalContext(properties={}, zoom=10.0)
        
        result = evaluate(["rgb", 255, 0, 0], ctx)
        assert result is not None
        assert abs(result[0] - 1.0) < 0.01
        assert abs(result[1] - 0.0) < 0.01
        
        result = evaluate(["rgba", 0, 255, 0, 0.5], ctx)
        assert result is not None
        assert abs(result[1] - 1.0) < 0.01
        assert abs(result[3] - 0.5) < 0.01


class TestDataDrivenStyling:
    """Test data-driven styling with expressions."""

    @pytest.mark.parametrize(("road_class", "rgb"), [
        ("motorway", (255, 0, 0)),
        ("primary", (255, 165, 0)),
        ("secondary", (255, 255, 0)),
        ("unknown", (136, 136, 136)),
    ])
    def test_road_color_by_class(self, road_class, rgb):
        roads = parse_style(EXPRESSION_STYLE).layer_by_id("roads-width")
        style = paint_to_vector_style(roads.paint, properties={"class": road_class})
        assert style.stroke_color == pytest.approx((*[c / 255 for c in rgb], 1.0))

    @pytest.mark.parametrize(("zoom", "width"), [(5, 1), (10, 2), (15, 4), (20, 8)])
    def test_road_width_by_zoom(self, zoom, width):
        roads = parse_style(EXPRESSION_STYLE).layer_by_id("roads-width")
        style = paint_to_vector_style(roads.paint, zoom=zoom)
        assert style.stroke_width == width

    def test_building_color_by_height(self):
        """Building color varies by height property."""
        spec = parse_style(EXPRESSION_STYLE)
        buildings = spec.layer_by_id("buildings")
        
        color_expr = buildings.paint.fill_color
        
        # Short building should be light gray
        rgba = evaluate_color_expr(color_expr, {"height": 5})
        assert rgba is not None
        # #e0e0e0 = 224/255 ≈ 0.878
        assert rgba[0] > 0.8

        # Tall building should be darker
        rgba = evaluate_color_expr(color_expr, {"height": 150})
        assert rgba is not None
        # #808080 = 128/255 ≈ 0.502
        assert rgba[0] < 0.6
