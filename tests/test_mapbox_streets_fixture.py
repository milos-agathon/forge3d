# tests/test_mapbox_streets_fixture.py
"""Tests for Mapbox Streets v8 fixture parsing and application."""

from __future__ import annotations

from pathlib import Path

import pytest

from forge3d.style import (
    load_style,
    layer_to_vector_style,
    layer_to_label_style,
)

pytestmark = pytest.mark.usefixtures("pro_license")


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mapbox_streets_v8.json"


@pytest.fixture
def mapbox_streets():
    """Load Mapbox Streets v8 fixture."""
    return load_style(FIXTURE_PATH)


def test_mapbox_streets_water_style(mapbox_streets):
    """Water layer produces blue-ish style."""
    water_layer = mapbox_streets.layer_by_id("water")
    assert water_layer is not None, "Should have 'water' layer"
    assert water_layer in mapbox_streets.fill_layers()
    
    style = layer_to_vector_style(water_layer)
    
    # Water should be blue (B channel > R and G)
    r, g, b, a = style.fill_color
    assert b > r, "Water should have more blue than red"
    assert b > 0.4, "Water should have significant blue component"


def test_mapbox_streets_road_style(mapbox_streets):
    road = mapbox_streets.layer_by_id("road-primary")
    assert road in mapbox_streets.line_layers()
    assert road.matches_filter({"class": "primary"})
    assert not road.matches_filter({"class": "secondary"})
    assert layer_to_vector_style(road).stroke_width == 4


def test_mapbox_streets_label_style(mapbox_streets):
    road_labels = mapbox_streets.layer_by_id("road-labels")
    assert road_labels in mapbox_streets.symbol_layers()
    assert road_labels.minzoom == 12
    style = layer_to_label_style(road_labels)
    assert style.size == 12
    assert style.halo_width == 1.5


def test_mapbox_streets_all_layers_valid(mapbox_streets):
    assert mapbox_streets.version == 8
    assert mapbox_streets.name == "Mapbox Streets v8 (Simplified)"
    assert mapbox_streets.sources["mapbox-streets-v8"]["type"] == "vector"
    assert mapbox_streets.sprite == "mapbox://sprites/mapbox/streets-v12"
    assert mapbox_streets.glyphs == "mapbox://fonts/mapbox/{fontstack}/{range}.pbf"
    assert [(layer.id, layer.layer_type) for layer in mapbox_streets.layers] == [
        ("background", "background"),
        ("water", "fill"),
        ("landuse-park", "fill"),
        ("landuse-residential", "fill"),
        ("landuse-industrial", "fill"),
        ("building", "fill"),
        ("road-secondary", "line"),
        ("road-primary", "line"),
        ("road-motorway", "line"),
        ("place-labels", "symbol"),
        ("road-labels", "symbol"),
    ]
