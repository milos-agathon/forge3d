"""Regression coverage for light feature enablement on a live Scene.

These tests mirror the Windows notebook failure mode from March 19, 2026:
construct a Scene, upload a DEM, then call the enable methods that previously
panicked during shader/pipeline validation.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import forge3d as f3d
from forge3d._native import NATIVE_AVAILABLE, get_native_module

if not NATIVE_AVAILABLE:
    pytest.skip(
        "Light enablement tests require the compiled _forge3d extension",
        allow_module_level=True,
    )

_native = get_native_module()


def _radius_shader_ran():
    report = json.loads(_native.render_execution_report())
    return "soft_light_radius_shader" in report["engine"]["wgsl_module_hashes"]


@pytest.mark.skipif(not f3d.has_gpu(), reason="Scene requires a GPU adapter")
class TestLightFeatureEnablement:
    def test_radius_survives_msaa_and_an_empty_text_layer(self, scene):
        scene.set_height_from_r32f(np.zeros((8, 8), dtype=np.float32))
        scene.set_camera_look_at((0, 2, 0), (0, 0, 0), (0, 0, -1), 60, 0.1, 10)
        scene.enable_soft_light_radius()
        scene.set_soft_light_position(0, 0.1, 0)
        scene.set_soft_light_color(1, 0, 0)
        scene.set_light_inner_radius(0.25)
        scene.set_light_outer_radius(0.50)
        scene.set_light_edge_softness(0.08)
        scene.set_msaa_samples(4)
        lit = np.asarray(scene.render_rgba(certificate=False))
        assert lit[32, 32, 0] > lit[32, 0, 0]
        scene.enable_text_meshes()
        np.testing.assert_array_equal(scene.render_rgba(certificate=False), lit)
        scene.set_msaa_samples(1)
        np.testing.assert_array_equal(scene.render_rgba(certificate=False)[32, 32], lit[32, 32])

    def test_outer_radius_bounds_the_actual_influence(self, scene):
        scene.enable_soft_light_radius()
        scene.set_soft_light_position(0, 0, 0)
        scene.set_light_inner_radius(1)
        scene.set_light_outer_radius(2)
        scene.set_light_edge_softness(0.5)
        assert scene.get_light_effective_range() == 2
        assert scene.light_affects_point(1.5, 0, 0)
        assert not scene.light_affects_point(2.0, 0, 0)
        assert not scene.light_affects_point(2.1, 0, 0)

    def test_radius_light_follows_terrain_position_and_turns_off(self, tmp_path):
        from forge3d._png import load_png_rgba

        scene = _native.Scene(128, 128)
        scene.set_height_from_r32f(np.zeros((8, 8), dtype=np.float32))
        scene.set_camera_look_at((0, 2, 0), (0, 0, 0), (0, 0, -1), 60, 0.1, 10)
        bare = np.asarray(scene.render_rgba(certificate=False))
        scene.enable_soft_light_radius()
        scene.set_soft_light_color(1.0, 0.0, 0.0)
        scene.set_soft_light_intensity(0.5)
        scene.set_light_edge_softness(0.0)
        scene.set_light_inner_radius(0.2)
        scene.set_light_outer_radius(0.3)

        # The plane is two units from the camera. Project pixel centres
        # independently, then measure the 3D distance to the light.
        xy = (np.arange(128) + 0.5 - 64) * (2 * np.tan(np.pi / 6) / 64)
        for x, z in ((-0.25, -0.15), (0.25, 0.15)):
            scene.set_soft_light_position(x, 0.1, z)
            lit = np.asarray(scene.render_rgba(certificate=False))
            assert _radius_shader_ran()
            distance = np.sqrt((xy - x)**2 + (xy[:, None] - z)**2 + 0.1**2)
            np.testing.assert_array_equal(lit[distance > 0.31], bare[distance > 0.31])
            assert np.all(lit[..., 0][distance < 0.19] > bare[..., 0][distance < 0.19])
            np.testing.assert_array_equal(lit[..., 1:], bare[..., 1:])
        path = tmp_path / "radius.png"
        scene.render_png(str(path), certificate=False)
        assert _radius_shader_ran()
        np.testing.assert_array_equal(load_png_rgba(path), lit)
        scene.disable_soft_light_radius()
        np.testing.assert_array_equal(scene.render_rgba(certificate=False), bare)
        assert not _radius_shader_ran()

    @pytest.mark.parametrize("width, height", [(127, 71), (1920, 1080)])
    def test_soft_light_preserves_the_overlay_in_memory_and_on_disk(self, width, height, tmp_path):
        from forge3d._png import load_png_rgba

        scene = _native.Scene(width, height)
        scene.disable_terrain()
        scene.enable_soft_light_radius()
        red = np.array([255, 0, 0, 255], dtype=np.uint8)
        scene.set_raster_overlay(np.tile(red, (8, 8, 1)), 1.0, None, None)
        pixels = np.asarray(scene.render_rgba(certificate=False))
        assert not _radius_shader_ran()
        np.testing.assert_array_equal(pixels, np.broadcast_to(red, (height, width, 4)))
        path = tmp_path / "overlay.png"
        scene.render_png(str(path), certificate=False)
        assert not _radius_shader_ran()
        np.testing.assert_array_equal(load_png_rgba(path), pixels)

    @pytest.fixture
    def scene(self):
        scene = _native.Scene(64, 64)
        scene.set_height_from_r32f(f3d.mini_dem().astype("float32"))
        return scene

    def test_enable_soft_light_radius_matches_notebook_repro(self, scene):
        scene.enable_soft_light_radius()
        assert scene.is_soft_light_radius_enabled() is True

        frame = np.asarray(scene.render_rgba())
        assert frame.shape == (64, 64, 4)
        assert frame.dtype == np.uint8

    def test_enable_point_spot_lights_matches_notebook_repro(self, scene):
        scene.enable_point_spot_lights()
        assert scene.is_point_spot_lights_enabled() is True

        light_id = scene.add_point_light(0.0, 10.0, 0.0, 1.0, 0.9, 0.8, 2.0, 25.0)
        assert isinstance(light_id, int)
        assert scene.get_light_count() == 1

        frame = np.asarray(scene.render_rgba())
        assert frame.shape == (64, 64, 4)
        assert frame.dtype == np.uint8

    def test_clear_all_lights_no_longer_hits_enablement_catch_22(self, scene):
        scene.enable_point_spot_lights()
        scene.add_point_light(0.0, 8.0, 0.0, 1.0, 1.0, 1.0, 1.5, 20.0)
        assert scene.get_light_count() == 1

        scene.clear_all_lights()
        assert scene.get_light_count() == 0
