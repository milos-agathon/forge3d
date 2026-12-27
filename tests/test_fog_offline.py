# tests/test_fog_offline.py
# M3: Test suite for Atmospheric Fog in offline terrain rendering
# Verifies that fog settings work correctly and produce expected results
#
# RELEVANT FILES: src/terrain/renderer.rs, src/shaders/terrain_pbr_pom.wgsl,
#                 python/forge3d/terrain_params.py

import pytest

from forge3d.terrain_params import FogSettings, make_terrain_params_config


class TestFogConfig:
    """Tests for FogSettings configuration and validation."""

    def test_fog_default_disabled(self):
        """Test that fog is disabled by default (density=0)."""
        fog = FogSettings()
        assert fog.density == 0.0
        assert fog.height_falloff == 0.0
        assert fog.base_height is None
        assert fog.inscatter == (1.0, 1.0, 1.0)

    def test_fog_enabled_with_density(self):
        """Test enabling fog with custom density."""
        fog = FogSettings(
            density=0.1,
            height_falloff=0.01,
            base_height=1000.0,
            inscatter=(0.8, 0.85, 0.9),
        )
        assert fog.density == 0.1
        assert fog.height_falloff == 0.01
        assert fog.base_height == 1000.0
        assert fog.inscatter == (0.8, 0.85, 0.9)

    def test_fog_density_validation(self):
        """Test that negative density raises error."""
        with pytest.raises(ValueError, match="density must be >= 0"):
            FogSettings(density=-0.1)

    def test_fog_height_falloff_validation(self):
        """Test that negative height_falloff raises error."""
        with pytest.raises(ValueError, match="height_falloff must be >= 0"):
            FogSettings(height_falloff=-0.1)

    def test_fog_inscatter_validation(self):
        """Test that invalid inscatter raises error."""
        with pytest.raises(ValueError, match="inscatter must be"):
            FogSettings(inscatter=(1.0, 1.0))  # Missing component
        with pytest.raises(ValueError, match="inscatter components must be in"):
            FogSettings(inscatter=(1.5, 0.5, 0.5))  # Out of range

class TestFogInTerrainParams:
    """Tests for fog integration in TerrainRenderParams."""

    def test_terrain_params_default_fog(self):
        """Test that TerrainRenderParams defaults to disabled fog."""
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
        )
        assert params.fog is not None
        assert params.fog.density == 0.0

    def test_terrain_params_with_fog(self):
        """Test TerrainRenderParams with custom fog settings."""
        fog = FogSettings(
            density=0.1,
            height_falloff=0.01,
            inscatter=(0.7, 0.8, 0.9),
        )
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
            fog=fog,
        )
        assert params.fog is not None
        assert params.fog.density == 0.1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
