"""C04: `SkySettings(model="hdri")` draws the scene's HDR as the background.

The HDRI reaches the pixels through settings validation, MapScene recipe
lowering and the native sky pass, in the same world orientation as the IBL
that lights the terrain, scaled only by ``sky_exposure``.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from _engine_contract_scenes import (
    cardinal_hdr,
    classify_hue,
    distance_to_quadrant_edge,
    flat_recipe,
    quadrant_of_u,
    ramp_hdr,
    render,
    zup_pixel_rays,
    zup_to_env,
)
from _terrain_runtime import terrain_rendering_available
from forge3d.terrain_params import SkySettings

gpu = pytest.mark.skipif(not terrain_rendering_available(), reason="HDRI sky needs a hardware-backed terrain runtime")

HDRI_SKY = {"enabled": True, "model": "hdri", "aerial_perspective": False}
ANALYTIC_MODELS = ("preetham", "hosek-wilkie", "approximate", "aether")


# ---------------------------------------------------------------- settings


def test_hdri_is_a_valid_sky_model():
    sky = SkySettings(enabled=True, model="hdri", aerial_perspective=False, sky_exposure=0.7)
    assert sky.model == "hdri" and sky.sky_exposure == pytest.approx(0.7)
    # The analytic fields keep their normalized defaults.
    assert sky.turbidity == pytest.approx(2.0)


def test_hdri_refuses_aerial_perspective():
    with pytest.raises(ValueError, match="aerial_perspective=False"):
        SkySettings(enabled=True, model="hdri")


@pytest.mark.parametrize("model", ANALYTIC_MODELS)
def test_analytic_models_still_validate(model):
    assert SkySettings(enabled=True, model=model).model == model


def test_unknown_models_are_still_rejected():
    with pytest.raises(ValueError, match="model must be one of"):
        SkySettings(enabled=True, model="hdr")


def test_hdri_without_an_environment_is_an_actionable_error(tmp_path):
    from forge3d import map_scene

    recipe = flat_recipe(hdr_path=None, sky=HDRI_SKY)
    with pytest.raises(ValueError, match=r"settings\['ibl'\]\['path'\]"):
        map_scene._terrain_resources_for_recipe(recipe)


def test_a_missing_hdri_file_is_an_actionable_error(tmp_path):
    from forge3d import map_scene

    recipe = flat_recipe(hdr_path=tmp_path / "absent.hdr", sky=HDRI_SKY)
    with pytest.raises(ValueError, match="absent.hdr"):
        map_scene._terrain_resources_for_recipe(recipe)


# ---------------------------------------------------------------- GPU


def _sky_mask(frame):
    return frame.depth == 0.0


def _erode(mask, iterations):
    for _ in range(iterations):
        padded = np.pad(mask, 1, constant_values=False)
        mask = (padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1]
                & padded[1:-1, :-2] & padded[1:-1, 2:])
    return mask


@gpu
@pytest.mark.parametrize("azimuth", [0.0, 90.0, 180.0, 270.0])
def test_cardinal_directions_follow_the_ibl_frame(tmp_path, azimuth):
    hdr = cardinal_hdr(tmp_path / "cardinal.hdr")
    recipe = flat_recipe(hdr_path=hdr, sky=HDRI_SKY, aovs=("depth",), size=(160, 120),
                         azimuth_deg=azimuth, elevation_deg=82.0, distance=120.0, fov_deg=70.0)
    scene = render(recipe, tmp_path / "cardinal.png")
    frame = scene.last_frame
    params = frame.projection.params
    env = zup_to_env(zup_pixel_rays(params, frame.width, frame.height))
    u = np.arctan2(env[..., 2], env[..., 0]) / (2 * math.pi) + 0.5
    elevation = np.degrees(np.arcsin(np.clip(env[..., 1], -1, 1)))
    margin = np.vectorize(distance_to_quadrant_edge)(u)
    eligible = _sky_mask(frame) & (elevation > 6.0) & (margin > 0.03)
    assert eligible.sum() > 400, f"too few clear sky pixels ({int(eligible.sum())})"
    expected = np.vectorize(quadrant_of_u)(u)
    observed = classify_hue(frame.beauty[..., :3])
    agreement = float(np.mean(observed[eligible] == expected[eligible]))
    assert agreement > 0.97, {
        "azimuth": azimuth, "agreement": agreement,
        "expected": dict(zip(*np.unique(expected[eligible], return_counts=True))),
        "observed": dict(zip(*np.unique(observed[eligible].astype(str), return_counts=True))),
    }


@gpu
def test_four_yaw_steps_see_four_different_skies(tmp_path):
    hdr = cardinal_hdr(tmp_path / "cardinal.hdr")
    centres = []
    for azimuth in (0.0, 90.0, 180.0, 270.0):
        recipe = flat_recipe(hdr_path=hdr, sky=HDRI_SKY, size=(96, 96), azimuth_deg=azimuth,
                             elevation_deg=95.0, distance=120.0, fov_deg=30.0)
        beauty = render(recipe, tmp_path / f"yaw{int(azimuth)}.png").last_frame.beauty
        # Upper middle: looking slightly up at the horizon ahead of the camera.
        centres.append(classify_hue(beauty[20:36, 40:56, :3]))
    names = [max(set(c.ravel()) - {""}, key=lambda n: int(np.sum(c == n))) for c in centres]
    assert sorted(names) == ["east", "north", "south", "west"], names


@gpu
def test_exposure_moves_the_sky_only(tmp_path):
    hdr = ramp_hdr(tmp_path / "ramp.hdr")
    frames = []
    for exposure in (1.0, 0.4):
        recipe = flat_recipe(hdr_path=hdr, sky={**HDRI_SKY, "sky_exposure": exposure}, aovs=("depth",))
        frames.append(render(recipe, tmp_path / f"exposure{exposure}.png").last_frame)
    bright, dim = frames
    sky = _sky_mask(bright) & _sky_mask(dim)
    terrain = (bright.depth > 0) & (dim.depth > 0)
    # Interior terrain only: edge pixels may filter a little sky.
    terrain = _erode(terrain, 2)
    assert sky.sum() > 500 and terrain.sum() > 500
    np.testing.assert_array_equal(bright.beauty[terrain], dim.beauty[terrain])
    assert bright.beauty[sky][:, :3].astype(int).mean() > dim.beauty[sky][:, :3].astype(int).mean() + 20


@gpu
def test_analytic_only_values_do_not_change_the_hdri(tmp_path):
    hdr = ramp_hdr(tmp_path / "ramp.hdr")
    base = render(flat_recipe(hdr_path=hdr, sky=HDRI_SKY), tmp_path / "base.png").last_frame.beauty
    varied = render(flat_recipe(hdr_path=hdr, sky={
        **HDRI_SKY, "turbidity": 7.5, "ground_albedo": 0.8, "sun_size": 3.0, "sun_intensity": 4.0,
        "ozone_du": 450.0, "mie_g": 0.5, "aerial_density": 4.0,
    }), tmp_path / "varied.png").last_frame.beauty
    np.testing.assert_array_equal(base, varied)


@gpu
def test_the_background_ignores_ibl_intensity(tmp_path):
    hdr = ramp_hdr(tmp_path / "ramp.hdr")
    frames = [
        render(flat_recipe(hdr_path=hdr, sky=HDRI_SKY, ibl_intensity=value, aovs=("depth",)),
               tmp_path / f"ibl{value}.png").last_frame
        for value in (1.0, 0.0)
    ]
    sky = _sky_mask(frames[0]) & _sky_mask(frames[1])
    assert sky.sum() > 500
    np.testing.assert_array_equal(frames[0].beauty[sky], frames[1].beauty[sky])
    terrain = (frames[0].depth > 0) & (frames[1].depth > 0)
    assert np.any(frames[0].beauty[terrain] != frames[1].beauty[terrain]), "IBL intensity must still light the terrain"


@gpu
def test_disabled_sky_draws_no_environment(tmp_path):
    hdr = cardinal_hdr(tmp_path / "cardinal.hdr")
    on = render(flat_recipe(hdr_path=hdr, sky=HDRI_SKY, aovs=("depth",)), tmp_path / "on.png").last_frame
    off = render(flat_recipe(hdr_path=hdr, sky={**HDRI_SKY, "enabled": False}, aovs=("depth",)),
                 tmp_path / "off.png").last_frame
    sky = _sky_mask(on) & _sky_mask(off)
    assert sky.sum() > 500
    assert np.any(on.beauty[sky] != off.beauty[sky])
    assert not np.any(np.isin(classify_hue(off.beauty[..., :3])[sky], ["north", "east", "south", "west"]))


@gpu
@pytest.mark.parametrize("model", ANALYTIC_MODELS)
def test_analytic_models_are_not_the_hdri(tmp_path, model):
    hdr = cardinal_hdr(tmp_path / "cardinal.hdr")
    sky = {"enabled": True, "model": model, "aerial_perspective": False}
    analytic = render(flat_recipe(hdr_path=hdr, sky=sky, aovs=("depth",)), tmp_path / "a.png").last_frame
    again = render(flat_recipe(hdr_path=hdr, sky=sky, aovs=("depth",)), tmp_path / "b.png").last_frame
    np.testing.assert_array_equal(analytic.beauty, again.beauty)
    hdri = render(flat_recipe(hdr_path=hdr, sky=HDRI_SKY, aovs=("depth",)), tmp_path / "h.png").last_frame
    sky_pixels = _sky_mask(analytic) & _sky_mask(hdri)
    assert np.any(analytic.beauty[sky_pixels] != hdri.beauty[sky_pixels])
