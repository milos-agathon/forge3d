"""CLI-level perspective projection checks using terrain_demo."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

DEMO_DEM = Path(__file__).parent.parent / "python" / "forge3d" / "data" / "mini_dem.npy"
DEMO_HDR = Path(__file__).parent.parent / "assets" / "hdri" / "snow_field_4k.hdr"

pytestmark = pytest.mark.offscreen


def _render_with_probe(
    camera_mode: str,
    fov: float,
    theta: float,
    output_path: Path,
    *,
    phi: float = 135.0,
    debug_mode: int = 41,
) -> bytes:
    """Render terrain with the projection probe and return the PNG bytes."""

    cmd = [
        sys.executable,
        str(Path(__file__).parent.parent / "examples" / "terrain_demo.py"),
        "--dem",
        str(DEMO_DEM),
        "--size",
        "128",
        "128",
        "--hdr",
        str(DEMO_HDR),
        "--camera-mode",
        camera_mode,
        "--cam-fov",
        str(fov),
        "--cam-theta",
        str(theta),
        "--cam-phi",
        str(phi),
        "--debug-mode",
        str(debug_mode),
        "--shadows",
        "none",
        "--msaa",
        "1",
        "--output",
        str(output_path),
        "--overwrite",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if result.returncode != 0:
        pytest.fail(f"Render failed: {result.stderr[:500]}")

    return output_path.read_bytes()


class TestPerspectiveProjectionCli:
    """Ensure CLI plumbing preserves perspective controls."""

    @pytest.mark.skipif(not DEMO_HDR.exists(), reason="HDR asset not available")
    def test_mesh_mode_fov_changes_probe(self, tmp_path):
        baseline = _render_with_probe("mesh", fov=55, theta=45, output_path=tmp_path / "baseline.png")
        for name, fov, theta, phi in (
            ("fov", 90, 45, 135),
            ("theta", 55, 75, 135),
            ("phi", 55, 45, 90),
        ):
            changed = _render_with_probe(
                "mesh", fov=fov, theta=theta, phi=phi, output_path=tmp_path / f"{name}.png"
            )
            assert changed != baseline, name

    @pytest.mark.skipif(not DEMO_HDR.exists(), reason="HDR asset not available")
    def test_screen_vs_mesh_differ(self, tmp_path):
        """Legacy screen mode should differ from mesh mode for same angles."""
        h_screen = _render_with_probe("screen", fov=55, theta=45, output_path=tmp_path / "screen.png", debug_mode=41)
        h_mesh = _render_with_probe("mesh", fov=55, theta=45, output_path=tmp_path / "mesh.png", debug_mode=41)
        assert h_screen != h_mesh
