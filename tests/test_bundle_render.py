"""Tests for bundle save/load flows tied to viewer-driven rendering presets."""

import tempfile
from pathlib import Path

import pytest

from forge3d.bundle import CameraBookmark, load_bundle, save_bundle

pytestmark = pytest.mark.usefixtures("pro_license")


def test_bundle_roundtrip_preserves_preset():
    """save_bundle -> load_bundle preserves a viewer-oriented preset payload."""
    with tempfile.TemporaryDirectory() as tmpdir:
        bundle_path = Path(tmpdir) / "render_test.forge3d"

        preset = {
            "terrain_path": "terrain/dem.tif",
            "snapshot": {"width": 1920, "height": 1080},
            "camera": {"phi": 225.0, "theta": 35.0, "distance": 1.0},
            "sun": {"azimuth": 315.0, "elevation": 35.0},
        }
        bookmarks = [
            CameraBookmark(
                name="main",
                eye=(100.0, 200.0, 300.0),
                target=(0.0, 0.0, 0.0),
                fov_deg=45.0,
            )
        ]

        save_bundle(
            bundle_path,
            name="render_test",
            preset=preset,
            camera_bookmarks=bookmarks,
        )
        loaded = load_bundle(bundle_path)

        assert loaded.preset == preset
        assert len(loaded.manifest.camera_bookmarks) == 1
        assert loaded.manifest.camera_bookmarks[0].name == "main"
