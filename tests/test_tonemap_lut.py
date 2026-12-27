# tests/test_tonemap_lut.py
# M6: Test suite for Tonemap Enhancements (LUT + White Balance)
# Verifies tonemap operator selection, 3D LUT support, and white balance
#
# RELEVANT FILES: src/core/tonemap.rs, src/shaders/postprocess_tonemap.wgsl,
#                 python/forge3d/terrain_params.py

import pytest

from forge3d.terrain_params import TonemapSettings, make_terrain_params_config


class TestTonemapConfig:
    """Tests for TonemapSettings configuration and validation."""

    def test_default_operator_aces(self):
        """Test that default operator is ACES."""
        settings = TonemapSettings()
        assert settings.operator == "aces"

    def test_default_lut_disabled(self):
        """Test that LUT is disabled by default."""
        settings = TonemapSettings()
        assert settings.lut_enabled is False
        assert settings.lut_path is None

    def test_default_white_balance_disabled(self):
        """Test that white balance is disabled by default."""
        settings = TonemapSettings()
        assert settings.white_balance_enabled is False

    def test_default_temperature(self):
        """Test default color temperature (D65)."""
        settings = TonemapSettings()
        assert settings.temperature == 6500.0

    def test_default_tint(self):
        """Test default tint (neutral)."""
        settings = TonemapSettings()
        assert settings.tint == 0.0

    def test_operator_reinhard(self):
        """Test Reinhard operator selection."""
        settings = TonemapSettings(operator="reinhard")
        assert settings.operator == "reinhard"

    def test_operator_reinhard_extended(self):
        """Test ReinhardExtended operator selection."""
        settings = TonemapSettings(operator="reinhard_extended")
        assert settings.operator == "reinhard_extended"

    def test_operator_uncharted2(self):
        """Test Uncharted2 operator selection."""
        settings = TonemapSettings(operator="uncharted2")
        assert settings.operator == "uncharted2"

    def test_operator_exposure(self):
        """Test Exposure operator selection."""
        settings = TonemapSettings(operator="exposure")
        assert settings.operator == "exposure"

    def test_invalid_operator(self):
        """Test that invalid operator raises error."""
        with pytest.raises(ValueError, match="operator must be one of"):
            TonemapSettings(operator="invalid")

    def test_lut_enabled_with_path(self):
        """Test enabling LUT with path."""
        settings = TonemapSettings(
            lut_enabled=True,
            lut_path="/path/to/lut.cube",
            lut_strength=0.8,
        )
        assert settings.lut_enabled is True
        assert settings.lut_path == "/path/to/lut.cube"
        assert settings.lut_strength == 0.8

    def test_lut_strength_validation(self):
        """Test LUT strength validation (0-1 range)."""
        with pytest.raises(ValueError, match="lut_strength must be in range"):
            TonemapSettings(lut_strength=1.5)
        with pytest.raises(ValueError, match="lut_strength must be in range"):
            TonemapSettings(lut_strength=-0.1)

    def test_white_balance_enabled(self):
        """Test enabling white balance."""
        settings = TonemapSettings(
            white_balance_enabled=True,
            temperature=5000.0,
            tint=0.3,
        )
        assert settings.white_balance_enabled is True
        assert settings.temperature == 5000.0
        assert settings.tint == 0.3

    def test_temperature_validation(self):
        """Test temperature validation (2000-12000K range)."""
        with pytest.raises(ValueError, match="temperature must be in range"):
            TonemapSettings(temperature=1500.0)
        with pytest.raises(ValueError, match="temperature must be in range"):
            TonemapSettings(temperature=15000.0)

    def test_tint_validation(self):
        """Test tint validation (-1 to 1 range)."""
        with pytest.raises(ValueError, match="tint must be in range"):
            TonemapSettings(tint=-1.5)
        with pytest.raises(ValueError, match="tint must be in range"):
            TonemapSettings(tint=1.5)

    def test_white_point_validation(self):
        """Test white point must be positive."""
        with pytest.raises(ValueError, match="white_point must be > 0"):
            TonemapSettings(white_point=0.0)
        with pytest.raises(ValueError, match="white_point must be > 0"):
            TonemapSettings(white_point=-1.0)


class TestTonemapInTerrainParams:
    """Tests for tonemap integration in TerrainRenderParams."""

    def test_terrain_params_default_tonemap(self):
        """Test that TerrainRenderParams defaults to ACES tonemap."""
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
        )
        assert params.tonemap is not None
        assert params.tonemap.operator == "aces"

    def test_terrain_params_with_reinhard(self):
        """Test TerrainRenderParams with Reinhard tonemap."""
        tm = TonemapSettings(operator="reinhard")
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
            tonemap=tm,
        )
        assert params.tonemap.operator == "reinhard"

    def test_terrain_params_with_white_balance(self):
        """Test TerrainRenderParams with white balance."""
        tm = TonemapSettings(
            white_balance_enabled=True,
            temperature=5500.0,
            tint=-0.2,
        )
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
            tonemap=tm,
        )
        assert params.tonemap.white_balance_enabled is True
        assert params.tonemap.temperature == 5500.0
        assert params.tonemap.tint == -0.2

    def test_terrain_params_all_features(self):
        """Test TerrainRenderParams with all tonemap features."""
        tm = TonemapSettings(
            operator="uncharted2",
            white_point=6.0,
            lut_enabled=True,
            lut_path="/path/to/lut.cube",
            lut_strength=0.9,
            white_balance_enabled=True,
            temperature=7000.0,
            tint=0.1,
        )
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
            tonemap=tm,
        )
        assert params.tonemap.operator == "uncharted2"
        assert params.tonemap.white_point == 6.0
        assert params.tonemap.lut_enabled is True
        assert params.tonemap.lut_strength == 0.9
        assert params.tonemap.white_balance_enabled is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
