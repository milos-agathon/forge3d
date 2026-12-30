"""Tests for CRS helpers and terrain CRS state."""

import pytest

from forge3d.terrain_params import make_terrain_params_config


class TestTerrainCrsField:
    """Tests for TerrainRenderParams.terrain_crs field."""

    def test_terrain_crs_default_none(self):
        params = make_terrain_params_config(
            size_px=(800, 600),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0, 1000),
        )
        assert params.terrain_crs is None

    @pytest.mark.parametrize("crs", ["EPSG:32654", "EPSG:4326"])
    def test_terrain_crs_can_be_set(self, crs):
        params = make_terrain_params_config(
            size_px=(800, 600),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0, 1000),
            terrain_crs=crs,
        )
        assert params.terrain_crs == crs


class TestCrsIntegration:
    """Integration tests for CRS utility exposure."""

    def test_crs_module_importable(self):
        from forge3d import crs_to_epsg as top_level_crs_to_epsg
        from forge3d import proj_available as top_level_proj_available
        from forge3d import transform_coords

        assert callable(top_level_proj_available)
        assert callable(transform_coords)
        assert callable(top_level_crs_to_epsg)
