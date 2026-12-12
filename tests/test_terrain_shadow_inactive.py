"""GPU regressions for reusing a terrain renderer across shadow changes."""

import json
from dataclasses import replace

import numpy as np
import pytest

import forge3d as f3d
from _terrain_runtime import shadow_transition_scene, terrain_rendering_available
from forge3d.media import Medium

pytestmark = [
    pytest.mark.offscreen,
    pytest.mark.skipif(
        not terrain_rendering_available(), reason="no terrain-safe GPU for rendering"
    ),
]


@pytest.fixture
def render(tmp_path):
    config, renderer, material, ibl = shadow_transition_scene(tmp_path)
    off = replace(
        config.shadows, enabled=False, technique="PCF", resolution=512, cascades=2
    )
    on = replace(off, enabled=True, resolution=1024, cascades=1)

    def draw(heightmap, technique=None, medium=None, **settings):
        shadows = off if technique is None else replace(on, technique=technique)
        params = f3d.TerrainRenderParams(
            replace(config, shadows=shadows, media=medium, **settings)
        )
        if medium is None:
            frame = renderer.render_terrain_pbr_pom(material, ibl, params, heightmap)
            aov = None
        else:
            frame, aov = renderer.render_with_aov(material, ibl, params, heightmap)
        report = json.loads(f3d.render_execution_report())
        shaders = report["engine"]["wgsl_module_hashes"]
        assert ("terrain.shadow_depth.shader" in shaders) == (technique is not None)
        if medium is not None:
            assert "nephele.media.froxel.shader" in shaders
        return frame, aov, report["allocations"]["by_label"]

    return draw


def test_disabled_shadows_release_depth_and_moment_atlases(render):
    flat = np.ones((64, 64), dtype=np.float32)

    def check_inactive(*, after_active=False):
        # The transition frame can account for both old and new allocations.
        if after_active:
            render(flat)
        for _ in range(3):
            _, _, usage = render(flat)
            assert usage["terrain.noop_shadow.maps"] == 4
            assert usage.get("csm_shadow_maps", 0) == 0
            assert usage.get("csm_evsm_maps", 0) == 0
            assert usage.get("shadow_blur_intermediate", 0) == 0

    check_inactive()
    _, _, active = render(flat, "VSM")
    assert active["csm_shadow_maps"] >= 1024 * 1024 * 4
    assert active["csm_evsm_maps"] >= 1024 * 1024 * 8
    assert active["shadow_blur_intermediate"] >= 1024 * 1024 * 8
    check_inactive(after_active=True)
    _, _, reactivated = render(flat, "HARD")
    assert reactivated["csm_shadow_maps"] >= 1024 * 1024 * 4
    assert reactivated.get("csm_evsm_maps", 0) == 0


@pytest.fixture
def capture(render):
    # Bounded non-grid media sample terrain sunlight in the froxel shader.
    medium = Medium.perlin_worley(
        (0.0002,) * 3,
        (0.016,) * 3,
        ((-45.0, -8.0, -45.0), (45.0, 44.0, 45.0)),
        frequency=0.012,
        octaves=1,
        seed=6,
        worley_weight=0.1,
    )

    def draw(terrain, technique=None, history="rejected", **settings):
        frame, aov, _ = render(terrain, technique, medium, **settings)
        diagnostics = aov.media_diagnostics
        assert diagnostics["temporal_history_decision"] == history, diagnostics
        return {
            "beauty": frame.to_numpy().copy(),
            "in_scatter": aov.in_scatter().copy(),
            "transmittance": aov.transmittance().copy(),
        }

    return draw


def assert_same(actual, expected):
    for channel in expected:
        np.testing.assert_array_equal(
            actual[channel], expected[channel], err_msg=channel
        )


def test_disabled_shadows_clear_media_bindings_and_history(render, capture):
    flat = np.ones((64, 64), dtype=np.float32)
    ridges = flat.copy()
    ridges[:, ::8] = 18.0
    ridges[::8, :] = 18.0

    # The previous frame can leave a shadow map even with no medium attached.
    fresh = capture(flat)
    assert np.any(fresh["in_scatter"] > 0)
    render(ridges, "HARD")
    assert_same(capture(flat), fresh)

    # Keep terrain and medium fixed so only the change in shadow state can
    # invalidate the cached bindings and the previously reusable lighting.
    disabled = capture(ridges)
    capture(ridges, history="accepted")
    enabled = capture(ridges, "HARD")
    assert np.any(enabled["in_scatter"] != disabled["in_scatter"])
    assert_same(capture(ridges), disabled)
    assert_same(capture(ridges, "HARD"), enabled)

    # HARD and PCF share the same atlas. A new filter changes the lighting
    # even when the texture and uniform buffer identities stay the same.
    capture(ridges, "HARD", history="accepted")
    capture(ridges, "PCF")
    capture(ridges, "PCF", history="accepted")


def test_media_history_tracks_shadow_caster_grid_curve_and_lut(render, capture):
    # Keep the raw DEM, light, camera matrices and atlas fixed. Only the
    # surface drawn into the shadow map changes between the two captures.
    dem = np.zeros((64, 64), dtype=np.float32)
    dem[:, ::8] = 11.0
    dem[::8, :] = 11.0

    def check_round_trip(source, target):
        render(dem)  # Detach the medium and release the atlas to clear history.
        initial = capture(dem, "HARD", **source)
        switched = capture(dem, "HARD", **target)
        render(dem)
        reference = capture(dem, "HARD", **target)
        assert np.any(initial["in_scatter"] != reference["in_scatter"])
        assert_same(switched, reference)
        assert_same(capture(dem, "HARD", history="accepted", **target), reference)
        assert_same(capture(dem, "HARD", **source), initial)

    linear = dict(height_curve_power=4.0)
    power = dict(linear, height_curve_mode="pow", height_curve_strength=1.0)
    check_round_trip(linear, power)
    check_round_trip(linear, dict(linear, camera_mode="mesh:yup:dem"))

    # Same mode, strength and LUT length. Only the sampled values differ.
    ramp = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = dict(height_curve_mode="lut", height_curve_strength=1.0)
    check_round_trip(
        dict(lut, height_curve_lut=ramp),
        dict(lut, height_curve_lut=ramp**4),
    )
