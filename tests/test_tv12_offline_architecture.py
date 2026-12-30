from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUST_OFFLINE = ROOT / "src" / "terrain" / "renderer" / "offline.rs"
HDR_FRAME_RS = ROOT / "src" / "py_types" / "hdr_frame.rs"


def test_offline_renderer_bypasses_taa_reprojection_by_construction() -> None:
    source = RUST_OFFLINE.read_text(encoding="utf-8")
    lowered = source.lower()
    assert "offline_params.msaa_samples = 1;" in source
    assert "taa_" not in lowered
    assert "reproject" not in lowered


def test_hdr_frame_save_releases_gil_for_exr_export() -> None:
    source = HDR_FRAME_RS.read_text(encoding="utf-8")
    assert "fn save(&self, py: Python<'_>, path: &str)" in source
    assert "py.allow_threads(|| -> anyhow::Result<()> {" in source
