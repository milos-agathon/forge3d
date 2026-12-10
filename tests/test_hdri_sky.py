"""C04: `SkySettings(model="hdri")` draws the scene's HDR as the background.

The HDRI reaches the pixels through settings validation, MapScene recipe
lowering and the native sky pass, in the same world orientation as the IBL
that lights the terrain, scaled only by ``sky_exposure``.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from _engine_contract_scenes import (
    LANDMARK_HDR,
    LANDMARK_HDR_SHA256,
    LANDMARK_RADIUS_DEG,
    LANDMARKS,
    cardinal_hdr,
    classify_hue,
    classify_landmark_hue,
    distance_to_quadrant_edge,
    env_direction,
    equirect_directions,
    flat_recipe,
    landmark_hdr,
    quadrant_of_u,
    ramp_hdr,
    record_evidence,
    render,
    zup_pixel_rays,
    zup_to_env,
)
from _terrain_runtime import terrain_rendering_available
from forge3d.terrain_params import SkySettings

gpu = pytest.mark.skipif(not terrain_rendering_available(), reason="HDRI sky needs a hardware-backed terrain runtime")

HDRI_SKY = {"enabled": True, "model": "hdri", "aerial_perspective": False}
ANALYTIC_MODELS = ("preetham", "hosek-wilkie", "approximate", "aether")

#: Frozen before qualification: the largest allowed distance, in pixels,
#: between a landmark's observed centroid and the centroid the independent
#: projection predicts. Development runs measured at most 0.21 px.
LANDMARK_TOLERANCE_PX = 0.5
#: Four views 90 degrees apart, each looking just above the horizon.
YAWS = (0.0, 90.0, 180.0, 270.0)
LANDMARK_VIEW = {"size": (192, 112), "elevation_deg": 100.0, "distance": 120.0, "fov_deg": 64.0}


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


def test_the_landmark_environment_is_pinned(tmp_path):
    data = LANDMARK_HDR.read_bytes()
    assert hashlib.sha256(data).hexdigest() == LANDMARK_HDR_SHA256
    # The committed bytes are exactly what the documented generator writes.
    assert landmark_hdr(tmp_path / "regenerated.hdr").read_bytes() == data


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


# ---------------------------------------------------------------- landmarks


def _fixture_landmark_weights(env, bearing, elevation, width=256, height=128):
    """The fixture's own (texel-quantized) disc, bilinearly sampled at each pixel ray.

    Built from the fixture definition and the documented equirect lookup, not
    from the renderer, so it is the independent expectation of what each
    pixel shows.
    """
    texels = (equirect_directions(width, height) @ env_direction(bearing, elevation)
              >= math.cos(math.radians(LANDMARK_RADIUS_DEG))).astype(np.float64)
    u = (np.arctan2(env[..., 2], env[..., 0]) / (2 * math.pi) + 0.5) * width - 0.5
    v = np.arccos(np.clip(env[..., 1], -1.0, 1.0)) / math.pi * height - 0.5
    u0 = np.floor(u).astype(int)
    v0 = np.clip(np.floor(v).astype(int), 0, height - 1)
    v1 = np.clip(v0 + 1, 0, height - 1)
    fu, fv = u - u0, np.clip(v - v0, 0.0, 1.0)
    left, right = u0 % width, (u0 + 1) % width
    top = texels[v0, left] * (1 - fu) + texels[v0, right] * fu
    bottom = texels[v1, left] * (1 - fu) + texels[v1, right] * fu
    return top * (1 - fv) + bottom * fv


def _landmark_measurements(frame):
    """Expected and observed centroid of every landmark fully inside the frame's sky."""
    env = zup_to_env(zup_pixel_rays(frame.projection.params, frame.width, frame.height))
    sky = frame.depth == 0.0
    hues = classify_landmark_hue(frame.beauty[..., :3])
    ys, xs = np.mgrid[:frame.height, :frame.width] + 0.5
    found = []
    for name, bearing, elevation, hue in LANDMARKS:
        member = _fixture_landmark_weights(env, bearing, elevation) >= 0.5
        if member.sum() < 50:
            continue  # not in this view
        rows, cols = ys[member] - 0.5, xs[member] - 0.5
        touches_edge = rows.min() < 1 or cols.min() < 1 or rows.max() > frame.height - 2 or cols.max() > frame.width - 2
        if touches_edge or not np.all(sky[member]):
            continue  # clipped by the frame or occluded by terrain: no clean centroid
        window = np.zeros_like(member)
        window[max(0, int(rows.min()) - 5):int(rows.max()) + 6, max(0, int(cols.min()) - 5):int(cols.max()) + 6] = True
        observed = window & (hues == hue)
        found.append({
            "name": name, "hue": hue,
            "expected": (float(xs[member].mean()), float(ys[member].mean())),
            "observed": (float(xs[observed].mean()), float(ys[observed].mean())) if observed.any() else None,
            "expected_pixels": int(member.sum()), "observed_pixels": int(observed.sum()),
        })
    return found


def _landmark_view(tmp_path, azimuth, *, hdr=LANDMARK_HDR, sky=HDRI_SKY, **kwargs):
    recipe = flat_recipe(hdr_path=hdr, sky=sky, aovs=("depth",), azimuth_deg=azimuth, **{**LANDMARK_VIEW, **kwargs})
    return render(recipe, tmp_path / f"landmarks-{int(azimuth)}.png").last_frame


@gpu
@pytest.mark.parametrize("azimuth", YAWS)
def test_landmarks_sit_where_the_independent_projection_puts_them(tmp_path, azimuth):
    frame = _landmark_view(tmp_path, azimuth)
    found = _landmark_measurements(frame)
    assert len(found) >= 2, f"view {azimuth} must show at least two clear landmarks: {found}"
    rows = []
    for item in found:
        assert item["observed"] is not None, f"landmark {item['name']} is missing at yaw {azimuth}"
        dx = item["observed"][0] - item["expected"][0]
        dy = item["observed"][1] - item["expected"][1]
        rows.append([azimuth, item["name"], *item["expected"], *item["observed"], dx, dy,
                     item["expected_pixels"], item["observed_pixels"]])
        assert math.hypot(dx, dy) <= LANDMARK_TOLERANCE_PX, (azimuth, item)
        # The disc has the size the projection predicts (field of view and scale).
        assert 0.8 <= item["observed_pixels"] / item["expected_pixels"] <= 1.35, (azimuth, item)
    record_evidence("c04_landmarks", ["yaw_deg", "landmark", "expected_x", "expected_y", "observed_x",
                                      "observed_y", "dx_px", "dy_px", "expected_px", "observed_px"], rows)
    # Left-to-right order on screen is the predicted order.
    by_expected = [item["name"] for item in sorted(found, key=lambda item: item["expected"][0])]
    by_observed = [item["name"] for item in sorted(found, key=lambda item: item["observed"][0])]
    assert by_observed == by_expected


@gpu
def test_four_yaw_steps_see_every_landmark_in_compass_order(tmp_path):
    names = [name for name, *_ in LANDMARKS]
    seen = []
    for azimuth in YAWS:
        found = _landmark_measurements(_landmark_view(tmp_path, azimuth))
        ordered = [item["name"] for item in sorted(found, key=lambda item: item["observed"][0])]
        seen.append(ordered)
        # Neighbours on screen are neighbours on the compass.
        for left, right in zip(ordered, ordered[1:]):
            assert abs(names.index(left) - names.index(right)) in (1, len(names) - 1), ordered
    assert sorted(name for view in seen for name in view) == sorted(names), seen


@gpu
def test_a_mirrored_environment_fails_the_landmark_check(tmp_path):
    """Negative control: the same check rejects an east-west mirrored environment."""
    data = LANDMARK_HDR.read_bytes()
    header_end = data.index(b"\n-Y ") + 1
    header_end = data.index(b"\n", header_end) + 1
    quads = np.frombuffer(data[header_end:], dtype=np.uint8).reshape(128, 256, 4)
    mirrored = tmp_path / "mirrored.hdr"
    mirrored.write_bytes(data[:header_end] + np.ascontiguousarray(quads[:, ::-1]).tobytes())
    errors = []
    for azimuth in (90.0, 270.0):
        for item in _landmark_measurements(_landmark_view(tmp_path, azimuth, hdr=mirrored)):
            if item["observed"] is None:
                errors.append(float("inf"))
            else:
                errors.append(math.hypot(item["observed"][0] - item["expected"][0],
                                         item["observed"][1] - item["expected"][1]))
    assert errors and max(errors) > 10 * LANDMARK_TOLERANCE_PX, errors


@gpu
@pytest.mark.parametrize("azimuth", YAWS)
def test_sky_disabled_and_no_environment_draw_no_landmarks(tmp_path, azimuth):
    on = _landmark_view(tmp_path, azimuth)
    off = _landmark_view(tmp_path, azimuth, sky={**HDRI_SKY, "enabled": False})
    bare = _landmark_view(tmp_path, azimuth, hdr=None, sky={"enabled": False}, gi_modes=())
    sky = _sky_mask(on) & _sky_mask(off) & _sky_mask(bare)
    assert sky.sum() > 1000
    for frame in (off, bare):
        assert not np.any(classify_landmark_hue(frame.beauty[..., :3])[sky] != ""), "a landmark leaked into the sky"
        # The background is one clear colour, with or without an environment.
        assert len(np.unique(frame.beauty[sky].reshape(-1, 4), axis=0)) == 1
    np.testing.assert_array_equal(off.beauty[sky], bare.beauty[sky])
    assert np.any(on.beauty[sky] != off.beauty[sky])
    assert (classify_landmark_hue(on.beauty[..., :3])[sky] != "").sum() > 200
