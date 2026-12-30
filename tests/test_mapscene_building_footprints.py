"""Footprints keep their courtyards and their stated height units."""
import numpy as np
import pytest

from forge3d.map_scene import BuildingLayer, _native_building_mesh_batches_for_layers

TERRAIN_M = 100.0
SCENE_UNITS_PER_M = 1.7 / TERRAIN_M


def _square(low, high):
    return [[low, low], [high, low], [high, high], [low, high], [low, low]]


def _batch(coordinates, kind="Polygon", **properties):
    feature = {
        "type": "Feature",
        "properties": {"height": 30, **properties},
        "geometry": {"type": kind, "coordinates": coordinates},
    }
    layer = BuildingLayer(
        "blocks", source={"path": "blocks.geojson", "source_format": "geojson"}, features=[feature]
    )
    (batch,) = _native_building_mesh_batches_for_layers(
        [layer], (0.0, 0.0, TERRAIN_M, TERRAIN_M), TERRAIN_M, "EPSG:4326"
    )
    return batch


def _roof_area_m2(batch):
    triangles = batch["positions"][batch["indices"].reshape(-1, 3)]
    on_roof = np.isclose(triangles[:, :, 1], batch["wall_height"]).all(axis=1)
    edges = triangles[on_roof][:, 1:] - triangles[on_roof][:, :1]
    return np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1).sum() / 2 / SCENE_UNITS_PER_M**2


BLOCK, COURTYARD = _square(20, 60), _square(30, 50)


@pytest.mark.parametrize("coordinates, kind, area", [
    ([BLOCK], "Polygon", 1600),
    ([BLOCK, COURTYARD], "Polygon", 1200),
    ([[BLOCK, COURTYARD], [_square(70, 80)]], "MultiPolygon", 1300),
])
def test_a_courtyard_is_not_roofed_over(coordinates, kind, area):
    assert _roof_area_m2(_batch(coordinates, kind)) == pytest.approx(area, rel=1e-4)


def test_a_courtyard_keeps_its_inner_walls_and_a_pitched_roof_does_not_cover_it():
    batch = _batch([BLOCK, COURTYARD], roof_type="gabled")
    assert _roof_area_m2(batch) == pytest.approx(1200, rel=1e-4)
    assert batch["positions"][:, 1].max() == pytest.approx(batch["wall_height"])
    # Eight walls: four around the outline and four around the courtyard.
    walls = np.abs(batch["normals"][:, 1]) < 0.5
    assert walls.sum() == 8 * 4


@pytest.mark.parametrize("height, metres", [
    (45, 45.0), ("45", 45.0), ("45 m", 45.0), ("45m", 45.0), ("150 ft", 45.72), ("tall", 12.0),
])
def test_a_height_may_carry_its_unit(height, metres):
    batch = _batch([BLOCK], height=height)
    assert batch["wall_height"] == pytest.approx(metres * SCENE_UNITS_PER_M)
