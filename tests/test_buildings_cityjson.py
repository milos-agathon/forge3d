"""
P4.3: Tests for CityJSON parsing.

Tests CityJSON 1.1 format parsing and building extraction.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("pro_license")


def test_cityjson_simple_cube():
    """Test parsing a simple CityJSON cube building."""
    from forge3d.buildings import add_buildings_cityjson

    cityjson = {
        "type": "CityJSON",
        "version": "1.1",
        "transform": {
            "scale": [0.001, 0.001, 0.001],
            "translate": [0.0, 0.0, 0.0]
        },
        "vertices": [
            [0, 0, 0],
            [10000, 0, 0],
            [10000, 10000, 0],
            [0, 10000, 0],
            [0, 0, 5000],
            [10000, 0, 5000],
            [10000, 10000, 5000],
            [0, 10000, 5000]
        ],
        "CityObjects": {
            "building1": {
                "type": "Building",
                "attributes": {
                    "measuredHeight": 5.0
                },
                "geometry": [{
                    "type": "Solid",
                    "lod": "1",
                    "boundaries": [
                        [
                            [[0, 1, 2, 3]],
                            [[4, 5, 6, 7]],
                            [[0, 1, 5, 4]],
                            [[1, 2, 6, 5]],
                            [[2, 3, 7, 6]],
                            [[3, 0, 4, 7]]
                        ]
                    ]
                }]
            }
        }
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(cityjson, f)
        cityjson_path = Path(f.name)

    try:
        layer = add_buildings_cityjson(cityjson_path)

        assert layer.source_format == "cityjson"
        assert layer.building_count >= 1

        # Check that at least one building was parsed
        if layer.buildings:
            b = layer.buildings[0]
            assert b.id == "building1"
            # Native parser extracts height, fallback may not
            if b.height is not None:
                assert b.height == 5.0
    finally:
        cityjson_path.unlink()


def test_public_cityjson_helper_keeps_earth_scale_submillimetre_vertices_f64(tmp_path):
    """World vertices narrow only after an anchor-relative render packing step."""
    from forge3d.buildings import add_buildings_cityjson

    cityjson = {
        "type": "CityJSON",
        "version": "1.1",
        "transform": {
            "scale": [0.00025, 1.0, 1.0],
            "translate": [6_378_137.0, 0.0, 0.0],
        },
        "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "CityObjects": {
            "precision": {
                "type": "Building",
                "geometry": [
                    {
                        "type": "Solid",
                        "lod": "1",
                        "boundaries": [
                            [
                                [[0, 1, 2]],
                                [[0, 3, 1]],
                                [[0, 2, 3]],
                                [[1, 3, 2]],
                            ]
                        ],
                    }
                ],
            }
        },
    }
    path = tmp_path / "precision.city.json"
    path.write_text(json.dumps(cityjson), encoding="utf-8")

    layer = add_buildings_cityjson(path)
    positions = layer.buildings[0].positions.reshape((-1, 3))
    assert positions.dtype == np.float64
    xs = np.unique(positions[:, 0])
    assert np.any(xs == 6_378_137.0)
    assert np.any(xs == 6_378_137.000_25)
    assert layer.bounds() == (6_378_137.0, 0.0, 0.0, 6_378_137.000_25, 1.0, 1.0)


def test_cityjson_with_crs():
    """Test CityJSON CRS extraction."""
    from forge3d.buildings import add_buildings_cityjson

    cityjson = {
        "type": "CityJSON",
        "version": "1.1",
        "metadata": {
            "referenceSystem": "urn:ogc:def:crs:EPSG::28992"
        },
        "transform": {
            "scale": [0.001, 0.001, 0.001],
            "translate": [155000.0, 463000.0, 0.0]
        },
        "vertices": [[0, 0, 0], [1000, 0, 0], [1000, 1000, 0], [0, 1000, 0]],
        "CityObjects": {
            "b1": {
                "type": "Building",
                "geometry": [{
                    "type": "MultiSurface",
                    "lod": "1",
                    "boundaries": [[[0, 1, 2, 3]]]
                }]
            }
        }
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(cityjson, f)
        cityjson_path = Path(f.name)

    try:
        layer = add_buildings_cityjson(cityjson_path)
        assert layer.crs_epsg == 28992
    finally:
        cityjson_path.unlink()


def test_cityjson_multiple_buildings():
    """Test CityJSON with multiple buildings."""
    from forge3d.buildings import add_buildings_cityjson

    cityjson = {
        "type": "CityJSON",
        "version": "1.1",
        "transform": {"scale": [1, 1, 1], "translate": [0, 0, 0]},
        "vertices": [
            [0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
            [20, 0, 0], [30, 0, 0], [30, 10, 0], [20, 10, 0],
        ],
        "CityObjects": {
            "building_a": {
                "type": "Building",
                "attributes": {"name": "Building A"},
                "geometry": [{"type": "MultiSurface", "lod": "1", "boundaries": [[[0, 1, 2, 3]]]}]
            },
            "building_b": {
                "type": "Building",
                "attributes": {"name": "Building B"},
                "geometry": [{"type": "MultiSurface", "lod": "1", "boundaries": [[[4, 5, 6, 7]]]}]
            }
        }
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(cityjson, f)
        cityjson_path = Path(f.name)

    try:
        layer = add_buildings_cityjson(cityjson_path)
        assert layer.building_count >= 2
    finally:
        cityjson_path.unlink()


def test_cityjson_lod_selection(tmp_path):
    """The public parser selects the geometry of the highest available LOD."""
    from forge3d.buildings import add_buildings_cityjson

    cityjson = {
        "type": "CityJSON",
        "version": "1.1",
        "vertices": [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
                     [0, 0, 5], [10, 0, 5], [10, 10, 5], [0, 10, 5]],
        "CityObjects": {
            "building_lod": {
                "type": "Building",
                "geometry": [
                    {"type": "MultiSurface", "lod": "1", "boundaries": [[[0, 1, 2, 3]]]},
                    {"type": "MultiSurface", "lod": "2", "boundaries": [[[4, 5, 6, 7]]]},
                ],
            },
        },
    }
    path = tmp_path / "building-lod.city.json"
    path.write_text(json.dumps(cityjson), encoding="utf-8")

    layer = add_buildings_cityjson(path)
    building, = layer.buildings
    assert building.lod == 2
    assert building.triangle_count > 0
    assert building.bounds() == pytest.approx((0.0, 0.0, 5.0, 10.0, 10.0, 5.0))


def test_cityjson_building_part():
    """Test that BuildingPart objects are also parsed."""
    from forge3d.buildings import add_buildings_cityjson

    cityjson = {
        "type": "CityJSON",
        "version": "1.1",
        "transform": {"scale": [1, 1, 1], "translate": [0, 0, 0]},
        "vertices": [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]],
        "CityObjects": {
            "building_main": {
                "type": "Building",
                "geometry": [{"type": "MultiSurface", "lod": "1", "boundaries": [[[0, 1, 2, 3]]]}]
            },
            "building_part_1": {
                "type": "BuildingPart",
                "parents": ["building_main"],
                "geometry": [{"type": "MultiSurface", "lod": "1", "boundaries": [[[0, 1, 2, 3]]]}]
            }
        }
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(cityjson, f)
        cityjson_path = Path(f.name)

    try:
        layer = add_buildings_cityjson(cityjson_path)
        assert {building.id for building in layer.buildings} == {"building_main", "building_part_1"}
    finally:
        cityjson_path.unlink()


def test_cityjson_file_not_found():
    """Test error handling for missing file."""
    from forge3d.buildings import add_buildings_cityjson

    with pytest.raises(FileNotFoundError):
        add_buildings_cityjson("nonexistent_cityjson.json")


def test_cityjson_invalid_format():
    """Test error handling for invalid CityJSON."""
    from forge3d.buildings import add_buildings_cityjson

    # Create invalid CityJSON (wrong type)
    invalid = {"type": "NotCityJSON", "version": "1.0"}

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(invalid, f)
        path = Path(f.name)

    try:
        with pytest.raises(ValueError):
            add_buildings_cityjson(path)
    finally:
        path.unlink()


def test_sample_cityjson_dataset_contains_renderable_geometry():
    """The bundled sample CityJSON asset should parse into real building meshes."""
    import forge3d as f3d

    layer = f3d.add_buildings_cityjson(f3d.fetch_cityjson("sample-buildings"))

    assert layer.source_format == "cityjson"
    assert layer.building_count == 5
    assert layer.total_vertices > 0
    assert layer.total_triangles > 0
    assert all(building.positions.size > 0 for building in layer.buildings)
    assert all(building.indices.size > 0 for building in layer.buildings)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_native_cityjson_skips_unsupported_building_with_diagnostic(tmp_path):
    from forge3d import _forge3d
    from forge3d.buildings import add_buildings_cityjson
    source = {"type":"CityJSON", "version":"1.1",
        "vertices":[[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]],
        "CityObjects": {
            "cube":{"type":"Building", "geometry":[{"type":"Solid", "lod":"1", "boundaries":[[
                [[0,1,2,3]],[[4,5,6,7]],[[0,1,5,4]],[[1,2,6,5]],[[2,3,7,6]],[[3,0,4,7]]]]}]},
            "unsupported":{"type":"Building", "geometry":[{"type":"Unknown", "lod":"3", "boundaries":[]}]}}}
    data = json.dumps(source).encode()
    result = _forge3d.parse_cityjson_py(data)
    assert result["building_count"] == 1
    assert result["buildings"][0]["id"] == "cube"
    assert result["metadata"]["skipped_buildings"] == [{"id":"unsupported", "reason":"no supported geometry"}]
    path = tmp_path / "mixed.json"
    path.write_bytes(data)
    layer = add_buildings_cityjson(path)
    assert layer.building_count == 1
    assert layer.skipped_buildings == result["metadata"]["skipped_buildings"]
