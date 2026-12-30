"""Preserve per-feature coverage and depth when sharing sparse drape textures."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

import forge3d as f3d
from forge3d import _map_scene_drapes as drapes
from forge3d._map_scene_native_inputs import vector_batches
from forge3d._map_scene_projection import project_vector_recipe
from _concordia_scene import scene


def _inputs(kind, mode, overlap=False):
    model = scene(width=317, height=235, cartography=False, effects=("ssao",), height_ao=False)
    recipe = model.recipe
    recipe.output.compositing_mode = mode
    features = []
    for i in range(16):
        index = i - 1 if overlap and i % 4 == 2 else i
        x, y = float((index % 4) * 7 - 11), float((index // 4) * 7 - 11)
        coords = {
            "Point": [x, y],
            "LineString": [[x - 0.6, y], [x, y + 0.7], [x + 0.7, y]],
            "Polygon": [[[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1], [x, y]]],
        }[kind]
        features.append({"id": str(i), "type": "Feature", "properties": {"number": i},
                         "geometry": {"type": kind, "coordinates": coords}})
    paint = {"line-width": 1, "line-color": "#d62437", "line-opacity": 0.67}
    layer_type = "line"
    if kind == "Polygon":
        paint = {"fill-color": "#d62437", "fill-opacity": 0.67}
        layer_type = "fill"
    recipe.layers = [f3d.VectorOverlay(
        layer_id="sparse", crs="EPSG:32610", features=features,
        style={"version": 8, "layers": [{"id": "ink", "type": layer_type, "paint": paint}]},
    )]
    return recipe, project_vector_recipe(recipe)


def _events(batches):
    events = {}
    for batch in batches:
        assert batch["depth_test"] and batch["terrain_draped"]
        assert batch["layer"] == "sparse"
        assert batch["depth"].flags.c_contiguous and batch["rgba"].flags.c_contiguous
        for y, x in zip(*np.nonzero(batch["rgba"][..., 3])):
            events.setdefault((y, x), []).append(
                (batch["rgba"][y, x].tobytes(), batch["depth"][y, x].tobytes()))
    return events


@pytest.mark.parametrize("kind", ["Point", "LineString", "Polygon"])
@pytest.mark.parametrize("mode", ["legacy", "linear_light"])
@pytest.mark.parametrize("overlap", [False, True])
def test_shared_drapes_keep_each_pixels_ordered_depth_and_color(monkeypatch, kind, mode, overlap):
    recipe, projected = _inputs(kind, mode, overlap)
    before = deepcopy(projected.layers[0].features)
    shared = vector_batches(recipe, projected)
    monkeypatch.setattr(drapes, "DrapeCanvas", lambda canvas: None)
    separate = vector_batches(recipe, projected)
    assert projected.layers[0].features == before
    assert _events(shared) == _events(separate) != {}
    if kind == "Point":
        assert len(shared) < len(separate) == 16
        assert (len(shared) > 1) == overlap


def test_elevated_feature_keeps_original_batches():
    recipe, projected = _inputs("Point", "linear_light")
    projected.layers[0].features[6]["_terrain_draped"] = False
    batches = vector_batches(recipe, projected)
    assert len(batches) == 16
    assert not batches[6]["terrain_draped"]


def test_neighbouring_coverage_preserves_the_texture_filter_border():
    scratch = drapes.DrapeCanvas(np.zeros((8, 24, 4), dtype=np.uint8))
    depth = np.ones(scratch.shape[:2], dtype=np.float32)
    groups = []
    for col in (3, 5, 15, 16):
        scratch[2:4, col:col+1][...] = 255
        scratch.prepare(groups, "test", depth)
        scratch.publish()
        assert not scratch.pixels.any()
    assert len(groups) == 3
    assert np.flatnonzero(groups[1]["rgba"][2, :, 3]).tolist() == [5, 15]
    assert np.all(depth == 1)
