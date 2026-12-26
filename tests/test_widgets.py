"""Headless tests for the optional Phase 2 notebook widget surface."""

import os

import pytest

import numpy as np

if (
    os.environ.get("GITHUB_ACTIONS") == "true"
    and os.environ.get("FORGE3D_RUN_WIDGET_TESTS") != "1"
):
    pytest.skip(
        "optional ipywidgets lane is not installed in default CI",
        allow_module_level=True,
    )

ipywidgets = pytest.importorskip("ipywidgets")

from forge3d import widgets as widgets_module
from forge3d.datasets import mini_dem
from forge3d.widgets import ViewerWidget, widgets_available


class _DummyHandle:
    def __init__(self) -> None:
        self.commands = []
        self.closed = False
        self.port = 4242

    def send_ipc(self, cmd):
        self.commands.append(("send_ipc", cmd))
        return {"ok": True, "cmd": cmd.get("cmd")}

    def set_orbit_camera(self, phi_deg, theta_deg, radius, fov_deg=None, target=None):
        self.commands.append(
            ("set_orbit_camera", phi_deg, theta_deg, radius, fov_deg, target)
        )

    def set_sun(self, azimuth_deg, elevation_deg, intensity=None):
        if intensity is None:
            self.commands.append(("set_sun", azimuth_deg, elevation_deg))
        else:
            self.commands.append(("set_sun", azimuth_deg, elevation_deg, intensity))

    def snapshot(self, path, width=None, height=None):
        self.commands.append(("snapshot", path, width, height))
        try:
            from PIL import Image
            Image.new("RGBA", (max(int(width or 64), 1), max(int(height or 64), 1)), (32, 64, 96, 255)).save(path)
        except ImportError:
            # Fallback: write a minimal valid PNG without Pillow
            import struct, zlib
            w, h = max(int(width or 64), 1), max(int(height or 64), 1)
            raw = b"".join(b"\x00" + b"\x20\x40\x60\xff" * w for _ in range(h))
            with open(str(path), "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\n")
                def _chunk(ctype, data):
                    f.write(struct.pack(">I", len(data)))
                    f.write(ctype)
                    f.write(data)
                    f.write(struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF))
                _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                _chunk(b"IDAT", zlib.compress(raw))
                _chunk(b"IEND", b"")

    def close(self):
        self.closed = True
        self.commands.append(("close",))


def test_widgets_available_reflects_optional_dependency():
    """The widgets module should detect the installed ipywidgets dependency."""
    assert widgets_available() is True


def test_inline_preview_can_render_png_bytes():
    """The internal inline fallback should generate PNG bytes from the bundled DEM."""
    view = widgets_module._InlinePreview(src=mini_dem(), width=320, height=220, auto_render=False)

    png_bytes = view.render_png_bytes()

    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert view.wait_for_idle() is True
    assert view._last_image is not None
    assert view._last_image.shape == (220, 320, 4)


def test_inline_preview_update_params_triggers_fresh_render():
    """The inline fallback should re-render when persistent parameters are updated."""
    view = widgets_module._InlinePreview(src=mini_dem(), width=240, height=180, auto_render=False)
    first = view.render_png_bytes()

    view.update_params(camera_phi=120.0, lighting_azimuth=180.0)
    second = view.render_png_bytes()

    assert first != second


def test_inline_hillshade_uses_geographic_east_west_direction():
    east_rising_heightmap = np.tile(np.linspace(0.0, 1.0, 32, dtype=np.float32), (32, 1))

    shade_from_east = widgets_module._hillshade(east_rising_heightmap, azimuth_deg=90.0, elevation_deg=30.0)
    shade_from_west = widgets_module._hillshade(east_rising_heightmap, azimuth_deg=270.0, elevation_deg=30.0)

    assert float(shade_from_west.mean()) > float(shade_from_east.mean())


def test_preview_only_paints_newly_visible_spans(monkeypatch):
    # Keep the projection real and isolate occlusion from rotation and lighting.
    monkeypatch.setattr(widgets_module, "_rotate_heightmap", lambda terrain, phi: terrain)
    monkeypatch.setattr(widgets_module, "_hillshade", lambda grid, az, el: np.ones_like(grid))
    monkeypatch.setattr(widgets_module, "_palette_rgb", lambda name: np.array([[1, 0, 0], [0, 1, 0]]))
    terrain = np.array([
        [0, 1, np.nan, np.nan],
        [1, 0, 0, np.nan],
        [0, 1, 1, np.nan],
    ])
    with np.errstate(invalid="raise"):
        image = widgets_module._render_dem_preview(
            terrain, width=4, height=100, camera_theta=85, camera_distance=0.2
        )

    low, high = [255, 0, 0, 255], [0, 255, 0, 255]
    np.testing.assert_array_equal(image[:, 0], [high] * 20 + [low] * 80)
    np.testing.assert_array_equal(image[:, 1], [high] * 100)
    np.testing.assert_array_equal(image[:33, 2], image[:33, 3])
    np.testing.assert_array_equal(image[33:, 2], [high] * 21 + [low] * 46)
    np.testing.assert_array_equal(image[0, 3], [143, 186, 233, 255])
    np.testing.assert_array_equal(image[-1, 3], [236, 245, 255, 255])


def test_clipped_scanlines_preserve_fractional_gaps_in_one_pixel_preview(monkeypatch):
    monkeypatch.setattr(widgets_module, "_rotate_heightmap", lambda terrain, phi: terrain)
    shade = np.ones((2, 4))
    shade[0, 1] = np.nan
    monkeypatch.setattr(widgets_module, "_hillshade", lambda grid, az, el: shade)
    monkeypatch.setattr(widgets_module, "_palette_rgb", lambda name: np.array([[1, 0, 0], [0, 1, 0]]))
    terrain = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.float32)
    with np.errstate(invalid="raise"):
        image = widgets_module._render_dem_preview(terrain, width=13, height=1)
    # Both rows clip to y=0. Quarter support leaves a gap for the second
    # scanline, but exactly half support keeps the first row's colour.
    red, green = [255, 0, 0, 255], [0, 255, 0, 255]
    np.testing.assert_array_equal(image[0], [red] * 3 + [green] * 3 + [red] * 7)


def test_viewer_widget_delegates_to_handle_methods(tmp_path):
    """ViewerWidget should expose the ViewerHandle control surface in notebooks."""
    widget = ViewerWidget(auto_launch=False, fallback_to_render=False)
    dummy = _DummyHandle()
    widget._handle = dummy

    response = widget.send_ipc({"cmd": "ping"})
    widget.set_camera(phi_deg=45.0, theta_deg=35.0, radius=1500.0, fov_deg=40.0)
    widget.set_sun(azimuth_deg=135.0, elevation_deg=30.0)
    output_path = widget.snapshot(path=tmp_path / "widget.png", width=200, height=120)

    assert response == {"ok": True, "cmd": "ping"}
    assert output_path == tmp_path / "widget.png"
    assert output_path.exists()
    assert ("set_orbit_camera", 45.0, 35.0, 1500.0, 40.0, None) in dummy.commands
    assert ("set_sun", 135.0, 30.0) in dummy.commands

    widget.close()

    assert dummy.closed is True


def test_viewer_widget_snapshot_uses_inline_fallback(tmp_path):
    """ViewerWidget should be able to snapshot from the inline fallback preview."""
    widget = ViewerWidget(auto_launch=False, fallback_to_render=True)
    widget._fallback = widgets_module._InlinePreview(src=mini_dem(), width=200, height=140, auto_render=False)

    output_path = widget.snapshot(path=tmp_path / "fallback.png", width=200, height=140)

    assert output_path == tmp_path / "fallback.png"
    assert output_path.exists()


def test_widgets_module_only_exports_public_widget_surface():
    """The module-level public surface should hide the old RenderView API."""
    assert widgets_module.__all__ == ["ViewerWidget", "widgets_available"]
    assert not hasattr(widgets_module, "RenderView")
