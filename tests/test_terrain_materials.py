# tests/test_terrain_materials.py
# M4: Test suite for Terrain Material Layering (snow, rock, wetness)
# Verifies that material layer settings work correctly and produce expected results
#
# RELEVANT FILES: src/terrain/renderer.rs, src/shaders/terrain_pbr_pom.wgsl,
#                 python/forge3d/terrain_params.py

import pytest

import forge3d
from forge3d.terrain_params import (
    MaterialLayerSettings,
    MaterialNoiseSettings,
    make_terrain_params_config,
)


class TestMaterialLayerConfig:
    """Tests for MaterialLayerSettings configuration and validation."""

    def test_material_default_disabled(self):
        """Test that all material layers are disabled by default."""
        materials = MaterialLayerSettings()
        assert materials.snow_enabled is False
        assert materials.rock_enabled is False
        assert materials.wetness_enabled is False

    def test_snow_defaults(self):
        """Test snow layer default values."""
        materials = MaterialLayerSettings()
        assert materials.snow_altitude_min == 2000.0
        assert materials.snow_altitude_blend == 500.0
        assert materials.snow_slope_max == 45.0
        assert materials.snow_slope_blend == 15.0
        assert materials.snow_aspect_influence == 0.3
        assert materials.snow_color == (0.95, 0.95, 0.98)
        assert materials.snow_roughness == 0.4
        assert materials.snow_subsurface_strength == 0.0
        assert materials.snow_subsurface_tint == (1.0, 1.0, 1.0)

    def test_rock_defaults(self):
        """Test rock layer default values."""
        materials = MaterialLayerSettings()
        assert materials.rock_slope_min == 45.0
        assert materials.rock_slope_blend == 10.0
        assert materials.rock_color == (0.35, 0.32, 0.28)
        assert materials.rock_roughness == 0.8
        assert materials.rock_subsurface_strength == 0.0
        assert materials.rock_subsurface_tint == (1.0, 1.0, 1.0)

    def test_wetness_defaults(self):
        """Test wetness layer default values."""
        materials = MaterialLayerSettings()
        assert materials.wetness_strength == 0.3
        assert materials.wetness_slope_influence == 0.5
        assert materials.wetness_subsurface_strength == 0.0
        assert materials.wetness_subsurface_tint == (1.0, 1.0, 1.0)

    def test_variation_defaults(self):
        """TV4: material variation defaults should be zero-regression."""
        variation = MaterialNoiseSettings()
        assert variation.macro_scale == 3.5
        assert variation.detail_scale == 18.0
        assert variation.octaves == 4
        assert variation.snow_macro_amplitude == 0.0
        assert variation.rock_macro_amplitude == 0.0
        assert variation.wetness_detail_amplitude == 0.0

    def test_materials_embed_variation_defaults(self):
        """TV4: MaterialLayerSettings should always carry a variation block."""
        materials = MaterialLayerSettings()
        assert isinstance(materials.variation, MaterialNoiseSettings)
        assert materials.variation.snow_macro_amplitude == 0.0
        assert materials.variation.rock_detail_amplitude == 0.0

    def test_top_level_reexports(self):
        """TV4: material config types should be re-exported like other terrain settings."""
        assert getattr(forge3d, "MaterialNoiseSettings", None) is MaterialNoiseSettings
        assert getattr(forge3d, "MaterialLayerSettings", None) is MaterialLayerSettings

    def test_snow_enabled(self):
        """Test enabling snow layer with custom settings."""
        materials = MaterialLayerSettings(
            snow_enabled=True,
            snow_altitude_min=1500.0,
            snow_altitude_blend=300.0,
            snow_slope_max=40.0,
            snow_aspect_influence=0.5,
            snow_subsurface_strength=0.65,
            snow_subsurface_tint=(0.82, 0.90, 1.0),
        )
        assert materials.snow_enabled is True
        assert materials.snow_altitude_min == 1500.0
        assert materials.snow_altitude_blend == 300.0
        assert materials.snow_slope_max == 40.0
        assert materials.snow_aspect_influence == 0.5
        assert materials.snow_subsurface_strength == 0.65
        assert materials.snow_subsurface_tint == (0.82, 0.90, 1.0)

    def test_rock_enabled(self):
        """Test enabling rock layer with custom settings."""
        materials = MaterialLayerSettings(
            rock_enabled=True,
            rock_slope_min=50.0,
            rock_slope_blend=15.0,
            rock_color=(0.4, 0.35, 0.3),
            rock_subsurface_strength=0.2,
            rock_subsurface_tint=(0.92, 0.78, 0.64),
        )
        assert materials.rock_enabled is True
        assert materials.rock_slope_min == 50.0
        assert materials.rock_slope_blend == 15.0
        assert materials.rock_color == (0.4, 0.35, 0.3)
        assert materials.rock_subsurface_strength == 0.2
        assert materials.rock_subsurface_tint == (0.92, 0.78, 0.64)

    def test_wetness_enabled(self):
        """Test enabling wetness layer with custom settings."""
        materials = MaterialLayerSettings(
            wetness_enabled=True,
            wetness_strength=0.5,
            wetness_slope_influence=0.7,
            wetness_subsurface_strength=0.35,
            wetness_subsurface_tint=(0.72, 0.80, 0.88),
        )
        assert materials.wetness_enabled is True
        assert materials.wetness_strength == 0.5
        assert materials.wetness_slope_influence == 0.7
        assert materials.wetness_subsurface_strength == 0.35
        assert materials.wetness_subsurface_tint == (0.72, 0.80, 0.88)

    def test_snow_slope_max_validation(self):
        """Test that snow_slope_max outside [0, 90] raises error."""
        with pytest.raises(ValueError, match="snow_slope_max must be in"):
            MaterialLayerSettings(snow_slope_max=100.0)
        with pytest.raises(ValueError, match="snow_slope_max must be in"):
            MaterialLayerSettings(snow_slope_max=-10.0)

    def test_snow_altitude_blend_validation(self):
        """Test that non-positive snow_altitude_blend raises error."""
        with pytest.raises(ValueError, match="snow_altitude_blend must be > 0"):
            MaterialLayerSettings(snow_altitude_blend=0.0)
        with pytest.raises(ValueError, match="snow_altitude_blend must be > 0"):
            MaterialLayerSettings(snow_altitude_blend=-100.0)

    def test_snow_aspect_influence_validation(self):
        """Test that snow_aspect_influence outside [0, 1] raises error."""
        with pytest.raises(ValueError, match="snow_aspect_influence must be in"):
            MaterialLayerSettings(snow_aspect_influence=1.5)
        with pytest.raises(ValueError, match="snow_aspect_influence must be in"):
            MaterialLayerSettings(snow_aspect_influence=-0.1)

    def test_rock_slope_min_validation(self):
        """Test that rock_slope_min outside [0, 90] raises error."""
        with pytest.raises(ValueError, match="rock_slope_min must be in"):
            MaterialLayerSettings(rock_slope_min=95.0)

    def test_wetness_strength_validation(self):
        """Test that wetness_strength outside [0, 1] raises error."""
        with pytest.raises(ValueError, match="wetness_strength must be in"):
            MaterialLayerSettings(wetness_strength=-0.1)
        with pytest.raises(ValueError, match="wetness_strength must be in"):
            MaterialLayerSettings(wetness_strength=1.5)

    def test_subsurface_strength_validation(self):
        """TV10: per-layer subsurface strengths stay bounded."""
        with pytest.raises(ValueError, match="snow_subsurface_strength must be in"):
            MaterialLayerSettings(snow_subsurface_strength=1.1)
        with pytest.raises(ValueError, match="rock_subsurface_strength must be in"):
            MaterialLayerSettings(rock_subsurface_strength=-0.1)
        with pytest.raises(ValueError, match="wetness_subsurface_strength must be in"):
            MaterialLayerSettings(wetness_subsurface_strength=1.5)

    def test_subsurface_tint_validation(self):
        """TV10: subsurface tints must be normalized RGB triples."""
        with pytest.raises(ValueError, match="snow_subsurface_tint must be"):
            MaterialLayerSettings(snow_subsurface_tint=(1.0, 1.0))
        with pytest.raises(ValueError, match="rock_subsurface_tint components must be in"):
            MaterialLayerSettings(rock_subsurface_tint=(1.1, 0.9, 0.8))
        with pytest.raises(ValueError, match="wetness_subsurface_tint components must be in"):
            MaterialLayerSettings(wetness_subsurface_tint=(0.4, -0.1, 0.6))

    def test_material_noise_octaves_validation(self):
        """TV4: octave count is intentionally bounded."""
        with pytest.raises(ValueError, match="octaves must be in"):
            MaterialNoiseSettings(octaves=0)
        with pytest.raises(ValueError, match="octaves must be in"):
            MaterialNoiseSettings(octaves=9)

    def test_material_noise_amplitude_validation(self):
        """TV4: per-layer noise amplitudes stay within [0, 1]."""
        with pytest.raises(ValueError, match="snow_macro_amplitude must be in"):
            MaterialNoiseSettings(snow_macro_amplitude=-0.1)
        with pytest.raises(ValueError, match="wetness_detail_amplitude must be in"):
            MaterialNoiseSettings(wetness_detail_amplitude=1.1)

    def test_snow_color_validation(self):
        """Test that invalid snow_color raises error."""
        with pytest.raises(ValueError, match="snow_color must be"):
            MaterialLayerSettings(snow_color=(1.0, 1.0))  # Missing component


class TestMaterialLayerInTerrainParams:
    """Tests for material layer integration in TerrainRenderParams."""

    def test_terrain_params_default_materials(self):
        """Test that TerrainRenderParams defaults to disabled materials."""
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
        )
        assert params.materials is not None
        assert params.materials.snow_enabled is False
        assert params.materials.rock_enabled is False
        assert params.materials.wetness_enabled is False

    def test_terrain_params_with_snow(self):
        """Test TerrainRenderParams with snow enabled."""
        materials = MaterialLayerSettings(
            snow_enabled=True,
            snow_altitude_min=1800.0,
        )
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
            materials=materials,
        )
        assert params.materials is not None
        assert params.materials.snow_enabled is True
        assert params.materials.snow_altitude_min == 1800.0

    def test_terrain_params_with_rock(self):
        """Test TerrainRenderParams with rock enabled."""
        materials = MaterialLayerSettings(
            rock_enabled=True,
            rock_slope_min=50.0,
        )
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
            materials=materials,
        )
        assert params.materials is not None
        assert params.materials.rock_enabled is True
        assert params.materials.rock_slope_min == 50.0

    def test_terrain_params_all_layers(self):
        """Test TerrainRenderParams with all material layers enabled."""
        materials = MaterialLayerSettings(
            snow_enabled=True,
            rock_enabled=True,
            wetness_enabled=True,
            snow_subsurface_strength=0.55,
            snow_subsurface_tint=(0.84, 0.92, 1.0),
            rock_subsurface_strength=0.15,
            rock_subsurface_tint=(0.90, 0.78, 0.64),
            wetness_subsurface_strength=0.25,
            wetness_subsurface_tint=(0.70, 0.78, 0.88),
        )
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
            materials=materials,
        )
        assert params.materials.snow_enabled is True
        assert params.materials.rock_enabled is True
        assert params.materials.wetness_enabled is True
        assert params.materials.snow_subsurface_strength == 0.55
        assert params.materials.snow_subsurface_tint == (0.84, 0.92, 1.0)
        assert params.materials.rock_subsurface_strength == 0.15
        assert params.materials.rock_subsurface_tint == (0.90, 0.78, 0.64)
        assert params.materials.wetness_subsurface_strength == 0.25
        assert params.materials.wetness_subsurface_tint == (0.70, 0.78, 0.88)

    def test_terrain_params_with_variation_controls(self):
        """TV4: Terrain params should preserve nested variation settings."""
        materials = MaterialLayerSettings(
            snow_enabled=True,
            rock_enabled=True,
            wetness_enabled=True,
            variation=MaterialNoiseSettings(
                macro_scale=4.5,
                detail_scale=24.0,
                octaves=5,
                snow_macro_amplitude=0.2,
                rock_detail_amplitude=0.3,
                wetness_macro_amplitude=0.1,
            ),
        )
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 3000.0),
            materials=materials,
        )
        assert params.materials.variation.macro_scale == 4.5
        assert params.materials.variation.detail_scale == 24.0
        assert params.materials.variation.octaves == 5
        assert params.materials.variation.snow_macro_amplitude == 0.2
        assert params.materials.variation.rock_detail_amplitude == 0.3
        assert params.materials.variation.wetness_macro_amplitude == 0.1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
