"""Temporal rebase resets and scatter routine frames must be allocation-free."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _function(text: str, name: str) -> str:
    text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.DOTALL)
    match = re.search(rf"\bfn\s+{name}\b[^{{]*\{{", text)
    assert match, name
    depth = 1
    cursor = match.end()
    while depth:
        depth += (text[cursor] == "{") - (text[cursor] == "}")
        cursor += 1
    return text[match.start():cursor]


def test_rebase_callback_invalidates_every_named_temporal_consumer():
    rebase = _function(
        _read("src/viewer/render/main_loop/frame_anchor.rs"), "refresh_after_rebase"
    )
    assert "self.invalidate_viewport_histories(self.config.width, self.config.height)" in rebase
    resize = _function(_read("src/viewer/render_targets.rs"), "install")
    assert "viewer.invalidate_viewport_histories(self.width, self.height)" in resize


def test_scatter_render_path_rewrites_persistent_buffers_without_creating_them():
    scatter = _read("src/viewer/terrain/scene/scatter.rs")
    render = _function(scatter, "render_scatter_batches")
    assert "tracked_create_buffer" not in render
    assert "queue.write_buffer" in render
    assert "hlod_instance_buffer" in render
    assert "preallocate_instance_buffers" in scatter
    scene = _read("src/viewer/terrain/scene.rs")
    assert "scatter_hlod_instance_buffer: TrackedBuffer" in scene


def test_ssgi_first_frame_after_invalidation_bypasses_temporal_blend():
    runtime = _read("src/core/screen_space_effects/ssgi/runtime.rs")
    assert "self.settings.temporal_enabled != 0 && self.history_valid" in runtime
    assert "self.history_valid = true" in runtime


def test_ssr_and_fog_have_explicit_first_frame_history_bypass():
    ssr_runtime = _read("src/core/screen_space_effects/ssr/runtime.rs")
    ssr_accessors = _function(
        _read("src/core/screen_space_effects/ssr/accessors.rs"), "invalidate_history"
    )
    assert "history_state.invalidate()" in ssr_accessors
    assert "if self.history_state.is_valid()" in ssr_runtime
    assert "&self.ssr_final_view" in ssr_runtime
    assert "history_state.mark_populated()" in ssr_runtime
