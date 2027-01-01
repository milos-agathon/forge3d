"""A cloud layer is drawn, and its shadow comes from the same volume."""
from __future__ import annotations

import math

import numpy as np
import pytest

import forge3d as f3d
import forge3d.map_scene as ms
from _concordia_scene import capture

SPAN = 1000.0
LAYER = {"enabled": True, "shadows_enabled": True, "coverage": 0.5, "density": 1.0,
         "shadow_strength": 1.0, "base_height": 200.0, "thickness": 40.0}


def _scene(clouds, *, dem=None, sun=(0.0, 90.0), camera_mode="mesh:zup", span=SPAN, **camera):
    dem = np.zeros((64, 64), dtype=np.float32) if dem is None else dem
    azimuth, elevation = (math.radians(value) for value in sun)
    settings = {"camera": {"camera_mode": camera_mode}, "screen_space": {"ssao": {"enabled": True}}}
    if clouds:
        settings["clouds"] = clouds
    half = span / 2
    return f3d.MapScene(
        terrain=f3d.TerrainSource(
            data=dem, crs="EPSG:32610", elevation_sampling_available=True,
            metadata={"source_id": "cloud-layer", "width": 64, "height": 64, "asset_status": "fixture",
                      "terrain_span": span, "bounds": [500000 - half, 5000000 - half, 500000 + half, 5000000 + half]}),
        camera=f3d.OrbitCamera(**{"target": (0.0, 0.0, 0.0), "distance": 1400.0, "azimuth_deg": 40.0,
                                  "elevation_deg": 40.0, **camera}),
        # MapScene directions are (east, up, north).
        lighting=f3d.LightingPreset(name="cloud-layer", settings=settings, sun_direction=(
            math.cos(elevation) * math.sin(azimuth), math.sin(elevation), math.cos(elevation) * math.cos(azimuth))),
        output=f3d.OutputSpec(width=256, height=192, format="png"),
        reproducibility_profile=f3d.ReproducibilityProfile(seed=7))


def _render(clouds, **options):
    result, data = capture(_scene(clouds, **options))
    return result, data["cloud_field"][..., 0].astype(np.float32) / 255.0


def test_a_layer_needs_both_elevations():
    with pytest.raises(ValueError, match="both base_height and thickness"):
        f3d.CloudSettings(enabled=True, base_height=100.0)
    with pytest.raises(ValueError, match="thickness must be > 0"):
        f3d.CloudSettings(enabled=True, base_height=100.0, thickness=0.0)
    with pytest.raises(ValueError, match="base_height must be finite"):
        f3d.CloudSettings(enabled=True, base_height=math.nan, thickness=10.0)


def test_only_a_layer_requests_the_cloud_pass():
    flat = {key: value for key, value in LAYER.items() if key not in ("base_height", "thickness")}
    assert ms._mapscene_native_effects(_scene(flat).recipe) == ("ssao", "cloud_shadows")
    assert ms._mapscene_native_effects(_scene(LAYER).recipe) == ("ssao", "cloud_shadows", "clouds")
    assert ms._mapscene_native_effects(_scene({**LAYER, "enabled": False}).recipe) == ("ssao",)


def test_clouds_are_drawn_without_shadows():
    clear, _ = _render(None)
    empty, _ = _render({**LAYER, "shadows_enabled": False, "coverage": 0.0})
    cloudy, _ = _render({**LAYER, "shadows_enabled": False})
    assert np.array_equal(clear.rgba, empty.rgba)
    changed = np.any(clear.rgba != cloudy.rgba, axis=-1).mean()
    assert changed > 0.05
    pipeline = cloudy.metadata["native_pipeline"]
    assert "concordia.clouds" in pipeline["stage_sizes"]
    assert not pipeline["effects"]["cloud_shadows"]
    assert pipeline["cloud_parameters"]["base_height"] == LAYER["base_height"]


def test_terrain_hides_the_clouds_behind_it():
    clear, _ = _render(None)
    result, data = capture(_scene({**LAYER, "shadows_enabled": False, "coverage": 1.0, "base_height": -100.0}))
    ground = data["surface_kind"] == 1
    assert ground.mean() > 0.2
    assert np.array_equal(clear.rgba[ground], result.rgba[ground])


def test_coverage_is_the_shaded_share_of_the_ground():
    # Away from the edges, where the layer thins out.
    for coverage in (0.0, 0.25, 0.5, 0.75, 1.0):
        _, field = _render({**LAYER, "coverage": coverage})
        margin = field.shape[0] // 6
        shaded = float((field[margin:-margin, margin:-margin] < 0.9).mean())
        assert shaded == pytest.approx(coverage, abs=0.1)


def test_the_shadow_falls_where_the_sun_puts_it():
    _, overhead = _render(LAYER)
    _, slanted = _render(LAYER, sun=(90.0, 45.0))
    # Sun in the east at 45 degrees: a cloud H above the ground shades a point
    # H to its west. The field spans the terrain, and +x is east.
    size = overhead.shape[0]
    spectrum = np.fft.fft2(slanted - slanted.mean()) * np.conj(np.fft.fft2(overhead - overhead.mean()))
    row, column = np.unravel_index(np.argmax(np.fft.ifft2(spectrum).real), overhead.shape)
    shift = np.array([(value + size // 2) % size - size // 2 for value in (column, row)]) * SPAN / size
    low, high = LAYER["base_height"], LAYER["base_height"] + LAYER["thickness"]
    assert -high <= shift[0] <= -low
    assert abs(shift[1]) <= 0.02 * SPAN


def test_a_cloud_meets_a_slope_the_same_way_at_any_scale():
    # Depth is far coarser in a scene 100 times larger, which must not show
    # as stripes where the layer cuts the hill.
    def picture(scale):
        y, x = np.mgrid[-1:1:64j, -1:1:64j]
        hill = (60 * scale * np.exp(-3 * (x * x + y * y))).astype(np.float32)
        layer = {**LAYER, "shadows_enabled": False, "coverage": 1.0, "quality": "ultra",
                 "base_height": 20.0 * scale, "thickness": 15.0 * scale}
        return _render(layer, dem=hill, span=200.0 * scale, distance=230.0 * scale, elevation_deg=70.0,
                       sun=(135.0, 45.0))[0].rgba[..., :3].astype(int)

    difference = np.abs(picture(1) - picture(100)).max(axis=-1)
    assert difference.max() <= 24


def test_ground_above_the_layer_stays_lit():
    dem = np.zeros((64, 64), dtype=np.float32)
    dem[16:48, 16:48] = LAYER["base_height"] + LAYER["thickness"] + 50.0
    _, field = _render({**LAYER, "coverage": 1.0}, dem=dem)
    size = field.shape[0]
    plateau = field[size * 3 // 8:size * 5 // 8, size * 3 // 8:size * 5 // 8]
    assert np.all(plateau == 1.0)
    assert field[size // 6:size // 5, size // 3:size * 2 // 3].mean() < 0.5


def test_time_drifts_the_layer_as_it_drifts_the_flat_clouds(tmp_path):
    from forge3d.determinism import _canonical_params_config, write_canonical_hdr
    from _concordia_scene import require_gpu

    require_gpu()
    write_canonical_hdr(str(tmp_path / "sky.hdr"))
    renderer = f3d.TerrainRenderer(f3d.Session(window=False))
    inputs = dict(
        material_set=f3d.MaterialSet.terrain_default(),
        env_maps=f3d.IBL.from_hdr(str(tmp_path / "sky.hdr"), intensity=1.0, quality="low"),
        params=f3d.TerrainRenderParams(_canonical_params_config()(64, 64)),
        heightmap=np.zeros((64, 64), dtype=np.float32))

    def field(time_seconds, **offset):
        clouds = f3d.CloudSettings(enabled=True, shadows_enabled=True, base_height=0.1, thickness=0.1, **offset)
        renderer.render_interactive(**inputs, clouds=clouds, time_seconds=time_seconds).to_numpy()
        return renderer._interactive_validation_data()["cloud_field"][..., 0].astype(int)

    still, later = field(0.0), field(2.0)
    # Two seconds of the default speed (0.02, 0.01) and a wind of 0.1 along +x.
    by_hand = field(0.0, shadow_offset_x=0.24, shadow_offset_y=0.02)
    assert np.mean(still != later) > 0.1
    assert np.abs(later - by_hand).max() <= 2


def test_the_layer_refuses_a_y_up_camera():
    with pytest.raises(ms.MapSceneNativeUnavailable, match="z-up camera"):
        capture(_scene(LAYER, camera_mode="mesh:yup"))
