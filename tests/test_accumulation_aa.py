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
        assert params.aa_seed is None

    def test_aa_samples_custom_values(self):
        """Test that aa_samples accepts various valid values."""
        for samples in [1, 4, 16, 64, 256, 1024, 4096]:
            params = make_terrain_params_config(
                size_px=(256, 256),
                render_scale=1.0,
                terrain_span=1000.0,
                msaa_samples=1,
                z_scale=1.0,
                exposure=1.0,
                domain=(1000.0, 2000.0),
                aa_samples=samples,
                aa_seed=42,
            )
            assert params.aa_samples == samples
            assert params.aa_seed == 42

    @pytest.mark.parametrize(
        ("samples", "message"),
        [(0, "aa_samples must be >= 1"), (4097, "aa_samples must be <= 4096")],
        ids=["zero", "above-limit"],
    )
    def test_aa_samples_invalid_zero(self, samples, message):
        with pytest.raises(ValueError, match=message):
            make_terrain_params_config(
                size_px=(256, 256),
                render_scale=1.0,
                terrain_span=1000.0,
                msaa_samples=1,
                z_scale=1.0,
                exposure=1.0,
                domain=(1000.0, 2000.0),
                aa_samples=samples,
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
