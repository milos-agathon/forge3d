"""P0 API truth-pass contracts."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_path_tracer_synthetic_output_is_opt_in() -> None:
    from forge3d.path_tracing import ExperimentalSyntheticOutput, PathTracer

    tracer = PathTracer(4, 3)
    with pytest.raises(ExperimentalSyntheticOutput, match="synthetic_ok=True"):
        tracer.render_rgba()

    rgba = tracer.render_rgba(synthetic_ok=True)
    assert rgba.shape == (3, 4, 4)


def test_render_aovs_synthetic_output_is_opt_in() -> None:
    from forge3d.path_tracing import ExperimentalSyntheticOutput, render_aovs

    with pytest.raises(ExperimentalSyntheticOutput, match="synthetic_ok=True"):
        render_aovs(4, 3, scene=None, camera=None)

    aovs = render_aovs(
        4,
        3,
        scene=None,
        camera=None,
        aovs=("albedo", "normal", "depth"),
        synthetic_ok=True,
    )
    assert set(aovs) == {"albedo", "normal", "depth"}


def test_restir_di_warns_that_native_rendering_is_experimental() -> None:
    from forge3d.lighting import RestirDI

    with pytest.warns(UserWarning, match="experimental"):
        restir = RestirDI()

    assert restir.num_lights == 0


def test_terrain_sky_storage_format_matches_rust_texture_contract() -> None:
    repo = Path(__file__).resolve().parents[1]
    rust = (repo / "src/terrain/renderer/atmosphere.rs").read_text(encoding="utf-8")
    shader = (repo / "src/shaders/sky.wgsl").read_text(encoding="utf-8")

    layout = rust.split('label: Some("terrain.sky.bgl0")', 1)[1].split(
        "let sky_bind_group_layout1", 1
    )[0]
    output = rust.split('label: Some("terrain.sky.output")', 1)[1].split(
        "let sky_view", 1
    )[0]
    assert "format: wgpu::TextureFormat::Rgba16Float" in layout
    assert "format: wgpu::TextureFormat::Rgba16Float" in output
    assert "texture_storage_2d<rgba16float, write>" in shader
    assert "texture_storage_2d<rgba8unorm, write>" not in shader
