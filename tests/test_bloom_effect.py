# tests/test_bloom_effect.py
# M2: Test suite for Bloom post-processing feature
# Verifies that bloom settings work correctly and produce expected results
#
# RELEVANT FILES: src/terrain/bloom_processor.rs, python/forge3d/terrain_params.py

import pytest

from forge3d.terrain_params import BloomSettings, make_terrain_params_config


class TestBloomConfig:
    """Tests for BloomSettings configuration and validation."""

    def test_bloom_default_disabled(self):
        """Test that bloom is disabled by default."""
        bloom = BloomSettings()
        assert bloom.enabled is False
        assert bloom.threshold == 1.5
        assert bloom.softness == 0.5
        assert bloom.intensity == 0.3
        assert bloom.radius == 1.0

    def test_bloom_enabled(self):
        """Test enabling bloom with custom values."""
        bloom = BloomSettings(
            enabled=True,
            threshold=2.0,
            softness=0.8,
            intensity=0.5,
            radius=1.5,
        )
        assert bloom.enabled is True
        assert bloom.threshold == 2.0
        assert bloom.softness == 0.8
        assert bloom.intensity == 0.5
        assert bloom.radius == 1.5

    def test_bloom_threshold_validation(self):
        """Test that negative threshold raises error."""
        with pytest.raises(ValueError, match="threshold must be >= 0"):
            BloomSettings(threshold=-1.0)

    def test_bloom_softness_validation(self):
        """Test that softness outside [0, 1] raises error."""
        with pytest.raises(ValueError, match="softness must be in"):
            BloomSettings(softness=1.5)
        with pytest.raises(ValueError, match="softness must be in"):
            BloomSettings(softness=-0.1)

    def test_bloom_intensity_validation(self):
        """Test that negative intensity raises error."""
        with pytest.raises(ValueError, match="intensity must be >= 0"):
            BloomSettings(intensity=-0.5)

    def test_bloom_radius_validation(self):
        """Test that non-positive radius raises error."""
        with pytest.raises(ValueError, match="radius must be > 0"):
            BloomSettings(radius=0.0)
        with pytest.raises(ValueError, match="radius must be > 0"):
            BloomSettings(radius=-1.0)


class TestBloomInTerrainParams:
    """Tests for bloom integration in TerrainRenderParams."""

    def test_terrain_params_default_bloom(self):
        """Test that TerrainRenderParams defaults to disabled bloom."""
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
        )
        assert params.bloom is not None
        assert params.bloom.enabled is False

    def test_terrain_params_with_bloom(self):
        """Test TerrainRenderParams with custom bloom settings."""
        bloom = BloomSettings(
            enabled=True,
            threshold=1.0,
            softness=0.3,
            intensity=0.5,
            radius=2.0,
        )
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
            bloom=bloom,
        )
        assert params.bloom is not None
        assert params.bloom.enabled is True
        assert params.bloom.threshold == 1.0
        assert params.bloom.softness == 0.3
        assert params.bloom.intensity == 0.5
        assert params.bloom.radius == 2.0

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
