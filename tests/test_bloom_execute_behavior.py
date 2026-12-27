"""Test bloom settings and rendered output on a live Scene."""

from __future__ import annotations

import pytest
import forge3d as f3d
from forge3d._native import NATIVE_AVAILABLE, get_native_module

if not NATIVE_AVAILABLE:
    pytest.skip(
        "Bloom behavior tests require the compiled _forge3d extension",
        allow_module_level=True,
    )

_native = get_native_module()

# ---------------------------------------------------------------------------
# Scene integration (GPU-gated)
# ---------------------------------------------------------------------------
_HAS_GPU = f3d.has_gpu()


def _try_create_scene():
    """Attempt to create a Scene; return None if GPU/shader init fails."""
    try:
        return _native.Scene(64, 64)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return None


_SCENE_AVAILABLE = _HAS_GPU and _try_create_scene() is not None


@pytest.mark.skipif(not _SCENE_AVAILABLE, reason="Scene requires GPU + valid shaders")
class TestBloomSceneRoundTrip:
    """Prove bloom enable/disable and set/get round-trip on a live Scene."""

    @pytest.fixture
    def scene(self):
        return _native.Scene(64, 64)

    def test_bloom_default_disabled(self, scene):
        """Scene starts with bloom disabled."""
        assert scene.is_bloom_enabled() is False

    def test_bloom_enable_disable_cycle(self, scene):
        scene.enable_bloom()
        assert scene.is_bloom_enabled() is True
        scene.disable_bloom()
        assert scene.is_bloom_enabled() is False

    def test_bloom_settings_round_trip(self, scene):
        """set_bloom_settings → get_bloom_settings preserves custom values."""
        scene.set_bloom_settings(threshold=2.0, softness=0.7,
                                  strength=0.8, radius=1.5)
        got = scene.get_bloom_settings()
        assert isinstance(got, dict)
        assert got["threshold"] == pytest.approx(2.0)
        assert got["softness"] == pytest.approx(0.7)
        assert got["strength"] == pytest.approx(0.8)
        assert got["radius"] == pytest.approx(1.5)

    def test_bloom_disabled_is_render_passthrough(self, scene):
        """Changing bloom params while disabled leaves rendered output unchanged."""
        import numpy as np

        scene.disable_bloom()
        baseline = np.asarray(scene.render_rgba()).copy()

        scene.set_bloom_settings(threshold=0.2, softness=1.0, strength=3.0, radius=4.0)
        still_disabled = np.asarray(scene.render_rgba())

        diff = np.abs(still_disabled.astype(np.int16) - baseline.astype(np.int16)).mean()
        assert diff <= 0.01, f"Disabled bloom should be passthrough, got mean diff={diff}"

    def test_bloom_enabled_changes_render_output(self, scene):
        """Enabled bloom with aggressive params changes rendered output."""
        import numpy as np

        scene.disable_bloom()
        scene.set_ssgi_settings(
            _native.SSGISettings(ray_steps=96, ray_radius=12.0, intensity=6.0)
        )
        scene.enable_ssgi()
        baseline = np.asarray(scene.render_rgba()).copy()

        # The default Scene can render only the low-luminance clear color on
        # hosted/software adapters. A zero threshold still proves enabled bloom
        # mutates rendered pixels without depending on terrain brightness.
        scene.set_bloom_settings(threshold=0.0, softness=1.0, strength=2.5, radius=4.0)
        scene.enable_bloom()
        bloomed = np.asarray(scene.render_rgba())

        diff = np.abs(bloomed.astype(np.int16) - baseline.astype(np.int16)).mean()
        assert diff > 0.05, f"Expected bloom output change, got mean diff={diff}"
