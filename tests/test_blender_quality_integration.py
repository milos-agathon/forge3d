# tests/test_blender_quality_integration.py
# M7: Integration test suite for Blender-quality rendering features
# Verifies that all M1-M6 features work together without regressions
#
# RELEVANT FILES: python/forge3d/terrain_params.py, examples/blender_quality_demo.py

import pytest

from forge3d.terrain_params import (
    BloomSettings,
    MaterialLayerSettings,
    TonemapSettings,
    VectorOverlaySettings,
    make_terrain_params_config,
)


class TestFeatureDefaults:
    """Test that all features default to OFF for backward compatibility."""

    def test_terrain_params_all_defaults(self):
        """Test that TerrainRenderParams has all features disabled by default."""
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0.0, 1000.0),
        )
        assert params.aa_samples == 1
        assert params.bloom.enabled is False
        assert params.materials.snow_enabled is False
        assert params.materials.rock_enabled is False
        assert params.materials.wetness_enabled is False
        assert params.vector_overlay.depth_test is False
        assert params.vector_overlay.halo_enabled is False
        assert params.tonemap.operator == "aces"


class TestFeatureCombinations:
    """Test that features can be combined without errors."""

    def test_all_features_enabled(self):
        """Test enabling all features at once."""
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0.0, 1000.0),
            aa_samples=16,
            bloom=BloomSettings(enabled=True, intensity=0.3),
            materials=MaterialLayerSettings(
                snow_enabled=True,
                rock_enabled=True,
                wetness_enabled=True,
            ),
            vector_overlay=VectorOverlaySettings(
                depth_test=True,
                halo_enabled=True,
            ),
            tonemap=TonemapSettings(
                operator="aces",
                white_balance_enabled=True,
                temperature=5500.0,
            ),
        )
        assert params.aa_samples == 16
        assert params.bloom.enabled is True
        assert params.materials.snow_enabled is True
        assert params.materials.rock_enabled is True
        assert params.vector_overlay.depth_test is True
        assert params.tonemap.white_balance_enabled is True

    def test_bloom_and_tonemap(self):
        """Test bloom with different tonemap operators."""
        for op in ["reinhard", "aces", "uncharted2"]:
            params = make_terrain_params_config(
                size_px=(256, 256),
                render_scale=1.0,
                terrain_span=1000.0,
                msaa_samples=1,
                z_scale=1.0,
                exposure=1.0,
                domain=(0.0, 1000.0),
                bloom=BloomSettings(enabled=True),
                tonemap=TonemapSettings(operator=op),
            )
            assert params.bloom.enabled is True
            assert params.tonemap.operator == op

    def test_materials_and_overlay(self):
        """Test materials with vector overlay."""
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0.0, 1000.0),
            materials=MaterialLayerSettings(snow_enabled=True),
            vector_overlay=VectorOverlaySettings(halo_enabled=True),
        )
        assert params.materials.snow_enabled is True
        assert params.vector_overlay.halo_enabled is True

    def test_aa_with_all_features(self):
        """Test accumulation AA with all other features."""
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0.0, 1000.0),
            aa_samples=64,
            bloom=BloomSettings(enabled=True),
            materials=MaterialLayerSettings(snow_enabled=True),
            tonemap=TonemapSettings(operator="aces"),
        )
        assert params.aa_samples == 64


class TestPresetConfigurations:
    """Test preset-like configurations from blender_quality_demo.py."""

    def test_alpine_preset(self):
        """Test alpine mountain scene configuration."""
        params = make_terrain_params_config(
            size_px=(1920, 1080),
            render_scale=1.0,
            terrain_span=10000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0.0, 4000.0),
            aa_samples=16,
            bloom=BloomSettings(enabled=True, intensity=0.3, threshold=0.8),
            materials=MaterialLayerSettings(
                snow_enabled=True,
                snow_altitude_min=2500.0,
                snow_altitude_blend=300.0,
                snow_subsurface_strength=0.35,
                snow_subsurface_tint=(0.78, 0.88, 0.98),
                rock_enabled=True,
                rock_slope_min=40.0,
            ),
            vector_overlay=VectorOverlaySettings(
                depth_test=True,
                halo_enabled=True,
            ),
            tonemap=TonemapSettings(
                operator="aces",
                white_balance_enabled=True,
                temperature=7000.0,
            ),
        )
        assert params.materials.snow_enabled is True
        assert params.materials.snow_altitude_min == 2500.0
        assert params.materials.snow_subsurface_strength > 0.0
        assert params.tonemap.temperature == 7000.0

    def test_cinematic_preset(self):
        """Test cinematic warm-toned configuration."""
        params = make_terrain_params_config(
            size_px=(1920, 1080),
            render_scale=1.0,
            terrain_span=10000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0.0, 4000.0),
            aa_samples=64,
            bloom=BloomSettings(enabled=True, intensity=0.5),
            materials=MaterialLayerSettings(
                wetness_enabled=True,
                wetness_strength=0.4,
            ),
            tonemap=TonemapSettings(
                operator="uncharted2",
                white_point=6.0,
                white_balance_enabled=True,
                temperature=5500.0,
                tint=0.1,
            ),
        )
        assert params.tonemap.operator == "uncharted2"
        assert params.tonemap.temperature == 5500.0
        assert params.materials.wetness_enabled is True

    def test_high_quality_preset(self):
        """Test maximum quality configuration."""
        params = make_terrain_params_config(
            size_px=(3840, 2160),
            render_scale=1.0,
            terrain_span=10000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0.0, 4000.0),
            aa_samples=256,
            bloom=BloomSettings(enabled=True),
            materials=MaterialLayerSettings(
                snow_enabled=True,
                rock_enabled=True,
                wetness_enabled=True,
            ),
            vector_overlay=VectorOverlaySettings(
                depth_test=True,
                halo_enabled=True,
            ),
            tonemap=TonemapSettings(operator="aces"),
        )
        assert params.aa_samples == 256
        assert params.materials.snow_enabled is True
        assert params.materials.rock_enabled is True
        assert params.materials.wetness_enabled is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
