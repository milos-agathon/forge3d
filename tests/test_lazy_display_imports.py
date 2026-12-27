"""Import the same package as the parent in a fresh interpreter."""

from pathlib import Path
import subprocess
import sys

import pytest

import forge3d


@pytest.mark.parametrize("block_optional", [False, True])
def test_display_exports_are_lazy_and_preserve_identity(block_optional):
    code = """
import sys
sys.path.insert(0, sys.argv[1])
blocked = sys.argv[2] == "True"
if blocked:
    sys.modules["ipywidgets"] = None
    sys.modules["matplotlib"] = None

import forge3d as f

names = {
    "widgets", "ViewerWidget", "widgets_available", "FrameDumper",
    "dump_frame_sequence", "rgba_to_png_bytes", "save_png_deterministic",
    "render_offscreen_rgba",
}
assert names <= set(f.__all__)
assert names | {"helpers"} <= set(dir(f))
assert "forge3d.widgets" not in sys.modules
assert "forge3d.helpers.mpl_display" not in sys.modules

from forge3d import ViewerWidget, widgets_available, FrameDumper, rgba_to_png_bytes
from forge3d.helpers import frame_dump, offscreen
from forge3d import widgets

assert f.helpers.frame_dump is frame_dump
assert FrameDumper is frame_dump.FrameDumper
assert f.dump_frame_sequence is frame_dump.dump_frame_sequence
assert f.render_offscreen_rgba is offscreen.render_offscreen_rgba
assert f.save_png_deterministic is offscreen.save_png_deterministic
assert rgba_to_png_bytes is offscreen.rgba_to_png_bytes
assert ViewerWidget is f.ViewerWidget is widgets.ViewerWidget
assert widgets_available is widgets.widgets_available
assert "forge3d.helpers.mpl_display" not in sys.modules
assert set(f.helpers.__all__) | {"mpl_display"} <= set(dir(f.helpers))

from forge3d.helpers import imshow_rgba, is_matplotlib_display_available
from forge3d.helpers import mpl_display

assert imshow_rgba is mpl_display.imshow_rgba
assert is_matplotlib_display_available is mpl_display.is_matplotlib_display_available
assert f.helpers.setup_matplotlib_backend is mpl_display.setup_matplotlib_backend
assert f.helpers.validate_rgba_array is mpl_display.validate_rgba_array
if blocked:
    assert not widgets_available()
    assert not is_matplotlib_display_available()
    try:
        f.helpers.setup_matplotlib_backend()
    except ImportError as exc:
        assert "Matplotlib" in str(exc)
    else:
        raise AssertionError("Missing Matplotlib must be reported on use")
"""
    package_root = Path(forge3d.__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-c", code, str(package_root), str(block_optional)],
        check=True,
    )
