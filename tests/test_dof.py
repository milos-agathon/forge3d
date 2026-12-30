"""M3: Tests for Depth of Field (DoF) with tilt-shift support.

Tests the DoF settings configuration and validates blur effect behavior.
"""
import math
import pytest

from forge3d.terrain_params import (
    DofSettings,
    make_terrain_params_config,
)


class TestDofSettings:
    """Tests for DofSettings dataclass."""

    def test_dof_settings_default(self):
        """DofSettings should be disabled by default."""
        settings = DofSettings()
        assert settings.enabled is False
        assert settings.f_stop == 5.6
        assert settings.focus_distance == 100.0
        assert settings.focal_length == 50.0
        assert settings.tilt_pitch == 0.0
        assert settings.tilt_yaw == 0.0
        assert settings.method == "gather"
        assert settings.quality == "medium"
        assert settings.show_coc is False
        assert settings.debug_mode == 0

    def test_dof_aperture_property(self):
        """aperture property converts f-stop to aperture value."""
        settings = DofSettings(f_stop=2.8)
        expected_aperture = 1.0 / 2.8
        assert abs(settings.aperture - expected_aperture) < 0.001

        settings = DofSettings(f_stop=5.6)
        expected_aperture = 1.0 / 5.6
        assert abs(settings.aperture - expected_aperture) < 0.001

    @pytest.mark.parametrize("enabled,pitch,yaw,active", [
        (False, 0.0, 0.0, False),
        (False, 0.005, 0.005, False),
        (False, 5.0, 0.0, True),
        (False, 0.0, 5.0, True),
        (True, 15.0, -10.0, True),
    ])
    def test_dof_tilt_shift_parameters(self, enabled, pitch, yaw, active):
        settings = DofSettings(enabled=enabled, tilt_pitch=pitch, tilt_yaw=yaw)
        assert settings.has_tilt is active
        assert settings.tilt_pitch_rad == pytest.approx(pitch * math.pi / 180)
        assert settings.tilt_yaw_rad == pytest.approx(yaw * math.pi / 180)

    def test_dof_method_validation(self):
        """DofSettings validates method field."""
        # Valid methods
        DofSettings(method="gather")
        DofSettings(method="separable")

        # Invalid method
        with pytest.raises(ValueError, match="method must be one of"):
            DofSettings(method="invalid")

    def test_dof_quality_validation(self):
        """DofSettings validates quality field."""
        # Valid qualities
        DofSettings(quality="low")
        DofSettings(quality="medium")
        DofSettings(quality="high")
        DofSettings(quality="ultra")

        # Invalid quality
        with pytest.raises(ValueError, match="quality must be one of"):
            DofSettings(quality="super")

    def test_dof_f_stop_validation(self):
        """DofSettings validates f_stop > 0."""
        with pytest.raises(ValueError, match="f_stop must be > 0"):
            DofSettings(f_stop=0)
        with pytest.raises(ValueError, match="f_stop must be > 0"):
            DofSettings(f_stop=-1.0)

    def test_dof_focus_distance_validation(self):
        """DofSettings validates focus_distance > 0."""
        with pytest.raises(ValueError, match="focus_distance must be > 0"):
            DofSettings(focus_distance=0)
        with pytest.raises(ValueError, match="focus_distance must be > 0"):
            DofSettings(focus_distance=-10.0)

    def test_dof_focal_length_validation(self):
        """DofSettings validates focal_length > 0."""
        with pytest.raises(ValueError, match="focal_length must be > 0"):
            DofSettings(focal_length=0)
        with pytest.raises(ValueError, match="focal_length must be > 0"):
            DofSettings(focal_length=-50.0)


class TestTerrainRenderParamsWithDof:
    """Tests for TerrainRenderParams with DoF settings."""

    def test_terrain_params_default_dof(self):
        """TerrainRenderParams should have disabled DoF by default."""
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0.0, 100.0),
        )
        assert params.dof is not None
        assert params.dof.enabled is False

    def test_terrain_params_with_dof_enabled(self):
        """TerrainRenderParams can have DoF enabled."""
        dof = DofSettings(
            enabled=True,
            f_stop=2.8,
            focus_distance=50.0,
            focal_length=85.0,
            tilt_pitch=20.0,
            tilt_yaw=-15.0,
        )
        params = make_terrain_params_config(
            size_px=(256, 256),
            render_scale=1.0,
            terrain_span=1000.0,
            msaa_samples=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0.0, 100.0),
            dof=dof,
        )
        assert params.dof is not None
        assert params.dof.enabled is True
        assert params.dof.f_stop == 2.8
        assert params.dof.focus_distance == 50.0
        assert params.dof.focal_length == 85.0
        assert params.dof.has_tilt is True
        assert params.dof.tilt_pitch == 20.0
        assert params.dof.tilt_yaw == -15.0
