"""M5: Tests for Lens Effects post-processing.

Tests the lens effects settings configuration and validates effect properties.
"""
import pytest

from forge3d.terrain_params import (
    LensEffectsSettings,
    make_terrain_params_config,
)


class TestLensEffectsSettings:
    """Tests for LensEffectsSettings dataclass."""

    def test_lens_effects_settings_default(self):
        """LensEffectsSettings should be disabled by default."""
        settings = LensEffectsSettings()
        assert settings.enabled is False
        assert settings.distortion == 0.0
        assert settings.chromatic_aberration == 0.0
        assert settings.vignette_strength == 0.0
        assert settings.vignette_radius == 0.7
        assert settings.vignette_softness == 0.3

    def test_lens_effects_has_distortion_property(self):
        """has_distortion property returns correct values."""
        # No distortion
        settings = LensEffectsSettings(distortion=0.0)
        assert settings.has_distortion is False

        # Small distortion (below threshold)
        settings = LensEffectsSettings(distortion=0.0005)
        assert settings.has_distortion is False

        # Barrel distortion
        settings = LensEffectsSettings(distortion=0.1)
        assert settings.has_distortion is True

        # Pincushion distortion (negative)
        settings = LensEffectsSettings(distortion=-0.05)
        assert settings.has_distortion is True

    def test_lens_effects_has_chromatic_aberration_property(self):
        """has_chromatic_aberration property returns correct values."""
        # No CA
        settings = LensEffectsSettings(chromatic_aberration=0.0)
        assert settings.has_chromatic_aberration is False

        # Small CA (below threshold)
        settings = LensEffectsSettings(chromatic_aberration=0.0005)
        assert settings.has_chromatic_aberration is False

        # Visible CA
        settings = LensEffectsSettings(chromatic_aberration=0.02)
        assert settings.has_chromatic_aberration is True

    def test_lens_effects_has_vignette_property(self):
        """has_vignette property returns correct values."""
        # No vignette
        settings = LensEffectsSettings(vignette_strength=0.0)
        assert settings.has_vignette is False

        # Small vignette (below threshold)
        settings = LensEffectsSettings(vignette_strength=0.0005)
        assert settings.has_vignette is False

        # Visible vignette
        settings = LensEffectsSettings(vignette_strength=0.5)
        assert settings.has_vignette is True

    def test_lens_effects_has_any_effect_property(self):
        """has_any_effect property returns correct values."""
        # No effects
        settings = LensEffectsSettings()
        assert settings.has_any_effect is False

        # Only distortion
        settings = LensEffectsSettings(distortion=0.1)
        assert settings.has_any_effect is True

        # Only CA
        settings = LensEffectsSettings(chromatic_aberration=0.02)
        assert settings.has_any_effect is True

        # Only vignette
        settings = LensEffectsSettings(vignette_strength=0.5)
        assert settings.has_any_effect is True

        # All effects
        settings = LensEffectsSettings(
            distortion=0.1,
            chromatic_aberration=0.02,
            vignette_strength=0.5,
        )
        assert settings.has_any_effect is True

    def test_lens_effects_vignette_validation(self):
        """LensEffectsSettings validates vignette parameters."""
        # Valid parameters
        LensEffectsSettings(vignette_strength=0.0)
        LensEffectsSettings(vignette_strength=1.0)
        LensEffectsSettings(vignette_radius=0.0)
        LensEffectsSettings(vignette_radius=1.0)
        LensEffectsSettings(vignette_softness=0.0)
        LensEffectsSettings(vignette_softness=1.0)

        # Invalid vignette_strength
        with pytest.raises(ValueError, match="vignette_strength must be >= 0"):
            LensEffectsSettings(vignette_strength=-0.1)

        # Invalid vignette_radius
        with pytest.raises(ValueError, match="vignette_radius must be in"):
            LensEffectsSettings(vignette_radius=-0.1)
        with pytest.raises(ValueError, match="vignette_radius must be in"):
            LensEffectsSettings(vignette_radius=1.1)

        # Invalid vignette_softness
        with pytest.raises(ValueError, match="vignette_softness must be >= 0"):
            LensEffectsSettings(vignette_softness=-0.1)


class TestTerrainRenderParamsWithLensEffects:
    """Tests for TerrainRenderParams with lens effects settings."""

    def test_terrain_params_default_lens_effects(self):
        """TerrainRenderParams should have disabled lens effects by default."""
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0.0, 100.0),
        )
        assert params.lens_effects is not None
        assert params.lens_effects.enabled is False

    def test_terrain_params_with_lens_effects_enabled(self):
        """TerrainRenderParams can have lens effects enabled."""
        le = LensEffectsSettings(
            enabled=True,
            distortion=0.1,
            chromatic_aberration=0.02,
            vignette_strength=0.5,
        )
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0.0, 100.0),
            lens_effects=le,
        )
        assert params.lens_effects is not None
        assert params.lens_effects.enabled is True
        assert params.lens_effects.distortion == 0.1
        assert params.lens_effects.chromatic_aberration == 0.02
        assert params.lens_effects.vignette_strength == 0.5
