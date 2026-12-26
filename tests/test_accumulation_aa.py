# tests/test_accumulation_aa.py
# M1: Test suite for Accumulation AA feature
# Verifies that aa_samples parameter works correctly and produces expected results
#
# RELEVANT FILES: src/terrain/accumulation.rs, python/forge3d/terrain_params.py

import pytest

from forge3d.terrain_params import make_terrain_params_config


class TestAccumulationAAConfig:
    """Tests for accumulation AA configuration and validation."""

    def test_aa_samples_default(self):
        """Test that aa_samples defaults to 1 (no AA)."""
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
        )
        assert params.aa_samples == 1

    def test_aa_samples_custom_values(self):
        """Test that aa_samples accepts various valid values."""
        for samples in [1, 4, 16, 64, 256, 1024]:
            params = make_terrain_params_config(
                size_px=(256, 256),
                render_scale=1.0,
                terrain_span=1000.0,
                msaa_samples=1,
                z_scale=1.0,
                exposure=1.0,
                domain=(1000.0, 2000.0),
                aa_samples=samples,
            )
            assert params.aa_samples == samples

    def test_aa_samples_invalid_zero(self):
        """Test that aa_samples=0 raises ValueError."""
        with pytest.raises(ValueError, match="aa_samples must be >= 1"):
            make_terrain_params_config(
                size_px=(256, 256),
                render_scale=1.0,
                terrain_span=1000.0,
                msaa_samples=1,
                z_scale=1.0,
                exposure=1.0,
                domain=(1000.0, 2000.0),
                aa_samples=0,
            )

    def test_aa_samples_invalid_too_large(self):
        """Test that aa_samples > 4096 raises ValueError."""
        with pytest.raises(ValueError, match="aa_samples must be <= 4096"):
            make_terrain_params_config(
                size_px=(256, 256),
                render_scale=1.0,
                terrain_span=1000.0,
                msaa_samples=1,
                z_scale=1.0,
                exposure=1.0,
                domain=(1000.0, 2000.0),
                aa_samples=5000,
            )

    def test_aa_seed_none_default(self):
        """Test that aa_seed defaults to None."""
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
        )
        assert params.aa_seed is None

    def test_aa_seed_custom_value(self):
        """Test that aa_seed accepts custom values."""
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(1000.0, 2000.0),
            aa_seed=42,
        )
        assert params.aa_seed == 42


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
