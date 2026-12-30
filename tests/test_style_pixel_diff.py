# tests/test_style_pixel_diff.py
"""Tests for style integration with color-diff verification."""

from __future__ import annotations

from forge3d.style import (
    parse_style,
    apply_style,
    layer_to_vector_style,
    VectorStyle,
)

import pytest

pytestmark = pytest.mark.usefixtures("pro_license")


# Test fixture: Mapbox-like style spec
WATER_STYLE = {
    "version": 8,
    "name": "Water Test Style",
    "sources": {},
    "layers": [
        {
            "id": "water-fill",
            "type": "fill",
            "source": "test",
            "source-layer": "water",
            "paint": {
                "fill-color": "#0077be",  # Distinct blue
                "fill-opacity": 1.0,
            },
        },
        {
            "id": "land-fill",
            "type": "fill", 
            "source": "test",
            "source-layer": "land",
            "paint": {
                "fill-color": "#228b22",  # Forest green
                "fill-opacity": 0.9,
            },
        },
    ],
}


def test_apply_style_changes_feature_colors():
    spec = parse_style(WATER_STYLE)
    waters = [
        {"type": "Feature", "properties": {"name": name}, "geometry": {}}
        for name in ("Lake", "River")
    ]
    land = {"type": "Feature", "properties": {}, "geometry": {}}

    water_result = apply_style(spec, waters, source_layer="water")
    assert [feature for feature, _ in water_result] == waters
    for _, style in water_result:
        assert style.fill_color == pytest.approx((0, 119 / 255, 190 / 255, 1))

    (_, land_style), = apply_style(spec, [land], source_layer="land")
    assert land_style.fill_color != water_result[0][1].fill_color


def test_multiple_layers_produce_distinct_styles():
    """Multiple layers each produce distinct, non-default styles."""
    spec = parse_style(WATER_STYLE)
    
    styles = []
    default = VectorStyle()
    
    for layer in spec.fill_layers():
        style = layer_to_vector_style(layer)
        styles.append(style)
        assert style.fill_color != default.fill_color, f"Layer {layer.id} should differ from default"
    
    # All layers should have distinct colors
    colors = [s.fill_color for s in styles]
    unique_colors = set(colors)
    assert len(unique_colors) == len(colors), "All layers should have unique colors"


def test_style_integration_workflow():
    """End-to-end workflow: load style → apply to features → get styled colors."""
    # This tests the documented workflow for style integration:
    # 1. Load style spec
    # 2. Call apply_style() to match features to layers
    # 3. Use resulting VectorStyle colors in the viewer/vector overlay pipeline
    
    style_data = {
        "version": 8,
        "name": "Integration Test",
        "sources": {},
        "layers": [
            {
                "id": "parks",
                "type": "fill",
                "source": "test",
                "source-layer": "landuse",
                "filter": ["==", "class", "park"],
                "paint": {"fill-color": "#90ee90"},  # Light green
            },
            {
                "id": "water",
                "type": "fill",
                "source": "test", 
                "source-layer": "landuse",
                "filter": ["==", "class", "water"],
                "paint": {"fill-color": "#4169e1"},  # Royal blue
            },
        ],
    }
    
    spec = parse_style(style_data)
    
    features = [
        {"type": "Feature", "properties": {"class": "park"}, "geometry": {}},
        {"type": "Feature", "properties": {"class": "water"}, "geometry": {}},
    ]
    
    results = apply_style(spec, features, source_layer="landuse")
    
    assert len(results) == 2
    
    # Extract styled colors
    park_style = results[0][1]
    water_style = results[1][1]
    
    # Park should be greenish (high G channel)
    assert park_style.fill_color[1] > 0.8, "Park should be green"
    
    # Water should be bluish (high B channel)
    assert water_style.fill_color[2] > 0.5, "Water should be blue"
