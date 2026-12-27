# tests/test_vector_drape.py
# M5: Test suite for Depth-Correct Vector Overlays
# Verifies that vector overlay depth testing and halo rendering work correctly
#
# RELEVANT FILES: src/core/overlays.rs, src/shaders/overlays.wgsl,
#                 python/forge3d/terrain_params.py

import pytest

from forge3d.terrain_params import VectorOverlaySettings, make_terrain_params_config


class TestVectorOverlayConfig:
    """Tests for VectorOverlaySettings configuration and validation."""

    def test_default_depth_test_disabled(self):
        """Test that depth testing is disabled by default."""
        settings = VectorOverlaySettings()
        assert settings.depth_test is False

    def test_default_halo_disabled(self):
        """Test that halo rendering is disabled by default."""
        settings = VectorOverlaySettings()
        assert settings.halo_enabled is False

    def test_default_contour_disabled(self):
        """Test that contour rendering is disabled by default."""
        settings = VectorOverlaySettings()
        assert settings.contour_enabled is False

    def test_depth_test_defaults(self):
        """Test depth testing default values."""
        settings = VectorOverlaySettings()
        assert settings.depth_bias == 0.001
        assert settings.depth_bias_slope == 1.0

    def test_halo_defaults(self):
        """Test halo rendering default values."""
        settings = VectorOverlaySettings()
        assert settings.halo_width == 2.0
        assert settings.halo_color == (0.0, 0.0, 0.0, 0.5)
        assert settings.halo_blur == 1.0

    def test_contour_defaults(self):
        """Test contour rendering default values."""
        settings = VectorOverlaySettings()
        assert settings.contour_width == 1.0
        assert settings.contour_color == (0.0, 0.0, 0.0, 0.8)

    def test_depth_test_enabled(self):
        """Test enabling depth testing with custom settings."""
        settings = VectorOverlaySettings(
            depth_test=True,
            depth_bias=0.002,
            depth_bias_slope=2.0,
        )
        assert settings.depth_test is True
        assert settings.depth_bias == 0.002
        assert settings.depth_bias_slope == 2.0

    def test_halo_enabled(self):
        """Test enabling halo with custom settings."""
        settings = VectorOverlaySettings(
            halo_enabled=True,
            halo_width=3.0,
            halo_color=(1.0, 1.0, 1.0, 0.8),
            halo_blur=2.0,
        )
        assert settings.halo_enabled is True
        assert settings.halo_width == 3.0
        assert settings.halo_color == (1.0, 1.0, 1.0, 0.8)
        assert settings.halo_blur == 2.0

    def test_contour_enabled(self):
        """Test enabling contour with custom settings."""
        settings = VectorOverlaySettings(
            contour_enabled=True,
            contour_width=2.0,
            contour_color=(0.5, 0.5, 0.5, 1.0),
        )
        assert settings.contour_enabled is True
        assert settings.contour_width == 2.0
        assert settings.contour_color == (0.5, 0.5, 0.5, 1.0)

    def test_depth_bias_validation(self):
        """Test that negative depth_bias raises error."""
        with pytest.raises(ValueError, match="depth_bias must be >= 0"):
            VectorOverlaySettings(depth_bias=-0.001)

    def test_depth_bias_slope_validation(self):
        """Test that negative depth_bias_slope raises error."""
        with pytest.raises(ValueError, match="depth_bias_slope must be >= 0"):
            VectorOverlaySettings(depth_bias_slope=-1.0)

    def test_halo_width_validation(self):
        """Test that negative halo_width raises error."""
        with pytest.raises(ValueError, match="halo_width must be >= 0"):
            VectorOverlaySettings(halo_width=-1.0)

    def test_halo_blur_validation(self):
        """Test that negative halo_blur raises error."""
        with pytest.raises(ValueError, match="halo_blur must be >= 0"):
            VectorOverlaySettings(halo_blur=-0.5)

    def test_halo_color_validation(self):
        """Test that invalid halo_color raises error."""
        with pytest.raises(ValueError, match="halo_color must be"):
            VectorOverlaySettings(halo_color=(1.0, 1.0, 1.0))  # Missing alpha

    def test_contour_width_validation(self):
        """Test that negative contour_width raises error."""
        with pytest.raises(ValueError, match="contour_width must be >= 0"):
            VectorOverlaySettings(contour_width=-1.0)

    def test_contour_color_validation(self):
        """Test that invalid contour_color raises error."""
        with pytest.raises(ValueError, match="contour_color must be"):
            VectorOverlaySettings(contour_color=(0.0, 0.0, 0.0))  # Missing alpha


class TestVectorOverlayInTerrainParams:
    """Tests for vector overlay integration in TerrainRenderParams."""

    def test_terrain_params_default_vector_overlay(self):
        """Test that TerrainRenderParams defaults to disabled vector overlay."""
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
        )
        assert params.vector_overlay is not None
        assert params.vector_overlay.depth_test is False
        assert params.vector_overlay.halo_enabled is False

    def test_terrain_params_with_depth_test(self):
        """Test TerrainRenderParams with depth testing enabled."""
        vo = VectorOverlaySettings(
            depth_test=True,
            depth_bias=0.002,
        )
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
            vector_overlay=vo,
        )
        assert params.vector_overlay is not None
        assert params.vector_overlay.depth_test is True
        assert params.vector_overlay.depth_bias == 0.002

    def test_terrain_params_with_halo(self):
        """Test TerrainRenderParams with halo enabled."""
        vo = VectorOverlaySettings(
            halo_enabled=True,
            halo_width=4.0,
            halo_color=(0.0, 0.0, 0.0, 0.7),
        )
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
            vector_overlay=vo,
        )
        assert params.vector_overlay is not None
        assert params.vector_overlay.halo_enabled is True
        assert params.vector_overlay.halo_width == 4.0

    def test_terrain_params_all_features(self):
        """Test TerrainRenderParams with all vector overlay features enabled."""
        vo = VectorOverlaySettings(
            depth_test=True,
            depth_bias=0.003,
            halo_enabled=True,
            halo_width=3.0,
            contour_enabled=True,
            contour_width=1.5,
        )
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
            vector_overlay=vo,
        )
        assert params.vector_overlay.depth_test is True
        assert params.vector_overlay.halo_enabled is True
        assert params.vector_overlay.contour_enabled is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
