"""Dense point streams must keep the original per-anchor camera and color rules."""
from types import SimpleNamespace

import numpy as np
import pytest

import forge3d as f3d
from forge3d import _map_scene_native_inputs as inputs
from forge3d._map_scene_projection import TerrainProjector
from _concordia_scene import scene


def _recipe(count, colors=True, size=(117, 83)):
    recipe = scene(width=size[0], height=size[1], cartography=False, effects=("ssao",)).recipe
    rng = np.random.default_rng(126)
    positions = rng.uniform((-17, -17, -1), (17, 17, 5), (count, 3))
    positions[::13, 2] = 100000.0
    positions[1::17, 2] = -100000.0
    positions[2:6, :2] = [[-16, 16], [16, -16], [0, 0], [16, 16]]
    metadata = dict(coordinate_space="world", positions=positions.tolist(), point_size=2.75,
                    color=[231, 82, 29, 173], edl=True)
    if colors:
        metadata["colors"] = rng.integers(0, 256, (count, 3)).tolist()
    recipe.layers = [f3d.PointCloudLayer(layer_id="dense", crs=recipe.terrain.crs,
                                        point_count=count, metadata=metadata)]
    return recipe


@pytest.mark.parametrize("shared", [False, True])
def test_native_array_has_the_same_precision_and_rejections_as_lists(shared):
    params = TerrainProjector(_recipe(64)).params
    points = np.array([[0.5, 0.5, 1.0, 0.0], [0.5000000001, 0.5, 1.0, 0.0],
                       [0.5, 0.5, 1.0, 1e6], [0.5, 0.5, 1.0, -1e6],
                       [1.01, 0.5, 1.1, 0.4]], dtype=np.float64)[::-1]
    expected = params.project_terrain_points(points.tolist(), shared_frame=shared)
    actual = params._project_terrain_point_array(points, shared_frame=shared)
    assert actual.shape == (5, 3) and actual.dtype == np.float64
    for value, row in zip(expected, actual):
        if value is None:
            assert np.isnan(row).all()
        else:
            np.testing.assert_array_equal(row, value)
    assert params._project_terrain_point_array(points[:0]).shape == (0, 3)
    with pytest.raises(ValueError, match="Nx4"):
        params._project_terrain_point_array(points[:, :3])
    with pytest.raises(ValueError, match="finite"):
        params._project_terrain_point_array(np.full((1, 4), np.nan))


@pytest.mark.parametrize("count,colors,size", [(64, False, (33, 17)), (8209, True, (117, 83))])
def test_dense_cloud_matches_each_scalar_vertex_and_preserves_color_order(monkeypatch, count, colors, size):
    recipe = _recipe(count, colors, size)
    with monkeypatch.context() as patch:
        patch.setattr(inputs, "_cloud_vertices", lambda *args: None)
        expected, = inputs.point_batches(recipe)

    def unexpected(*args, **kwargs):
        pytest.fail("a dense cloud projected an individual anchor")

    monkeypatch.setattr(TerrainProjector, "project", unexpected)
    actual, = inputs.point_batches(recipe)
    assert 0 < len(actual["points"]) < count
    assert actual["points"].flags.c_contiguous
    assert actual["points"].tobytes() == expected["points"].tobytes()
    for key in ("edl", "edl_strength", "edl_radius_px"):
        assert expected[key] == actual[key]


@pytest.mark.parametrize("mode", ["no_bounds", "affine", "pixel_area", "all_clipped"])
def test_dense_projection_uses_the_same_terrain_grid_and_clip_planes(mode):
    recipe = _recipe(250)
    projector = TerrainProjector(recipe)
    if mode == "affine":
        affine = pytest.importorskip("affine")
        projector._inverse = ~affine.Affine(1, 0.1, -16, -0.1, -1, 16)
    if mode == "pixel_area":
        projector._pixel_area_grid = True
        projector._three_dimensional = True
    if mode == "no_bounds":
        projector.bounds = None
    positions = np.asarray(recipe.layers[0].metadata["positions"])
    if mode == "all_clipped":
        positions[:, 2] = 1e7
    base = (1.0, 0.1, 0.3, 0.7)
    actual = inputs._cloud_vertices(projector, positions, None, base, 3.0)
    expected = []
    for point in positions:
        try:
            x, y, depth = projector.project(point, allow_outside=True)
        except ValueError as exc:
            assert "behind" in str(exc) or "clip planes" in str(exc)
            continue
        expected.append([2 * x / 117 - 1, 1 - 2 * y / 83, 3.0, *base, depth])
    if mode == "all_clipped":
        assert actual.shape == (0, 8)
    np.testing.assert_array_equal(actual, np.array(expected, dtype=np.float32).reshape(-1, 8))


def test_nodata_and_older_projectors_retain_scalar_validation():
    recipe = _recipe(64)
    projector = TerrainProjector(recipe)
    positions = np.asarray(recipe.layers[0].metadata["positions"])
    args = (positions, None, (1, 1, 1, 1), 3.0)
    projector.nodata_height_below = 0.0
    assert inputs._cloud_vertices(projector, *args) is None
    projector.nodata_height_below = None
    projector.params = SimpleNamespace(project_terrain_points=projector.params.project_terrain_points)
    assert inputs._cloud_vertices(projector, *args) is None
