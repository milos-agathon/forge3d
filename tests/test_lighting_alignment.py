"""Camera and sun angles and the Rainier lighting preset."""

import pytest

from forge3d import presets
from forge3d.terrain_demo import check_camera_sun_alignment


@pytest.mark.parametrize(
    "phi, elevation, azimuth, expected_dot",
    [
        pytest.param(0, 35, 90, 1.0, id="aligned"),
        pytest.param(0, 35, 180, 0.3289899283, id="cross-lighting"),
        pytest.param(0, 30, 270, -0.5, id="opposed-azimuths"),
        pytest.param(30, 35, 30, 0.9101016966, id="30-degrees-apart"),
        pytest.param(30, 35, 120, 0.6644949642, id="60-degrees-apart"),
        pytest.param(30, 35, 135, 0.5026601143, id="reported-rainier-case"),
    ],
)
def test_camera_sun_alignment(phi, elevation, azimuth, expected_dot):
    # Camera phi starts at +X and sun azimuth at +Z. At the same elevation
    # the horizontal separation is abs(90 - phi - azimuth) for these cases.
    dot = check_camera_sun_alignment(phi, elevation, azimuth, elevation)
    assert dot == pytest.approx(expected_dot, abs=1e-6)


class TestRainierShowcasePreset:
    """Test the rainier_showcase preset."""

    def test_preset_loads(self):
        assert "rainiershowcase" in presets.available()
        cfg = presets.get("rainier_showcase")
        assert "lighting" in cfg
        assert cfg["shadows"]["technique"] == "pcss"
        assert cfg["shadows"]["cascades"] == 4
        assert cfg["shadows"]["map_size"] == 4096
        assert "ibl" in cfg["gi"]["modes"]

    def test_preset_aliases(self):
        """Verify preset aliases work."""
        for alias in ["rainier", "showcase", "terrain"]:
            cfg = presets.get(alias)
            assert cfg["shadows"]["technique"] == "pcss"
            assert cfg["shadows"]["cascades"] == 4
