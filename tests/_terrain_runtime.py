from __future__ import annotations

import os
import platform
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

import forge3d as f3d
from forge3d.terrain_params import PomSettings, make_terrain_params_config


SOFTWARE_ADAPTER_TOKENS = (
    "basic render driver",
    "lavapipe",
    "llvmpipe",
    "swiftshader",
    "warp",
)
HARDWARE_DEVICE_TYPES = {"discretegpu", "integratedgpu", "virtualgpu"}
REQUIRED_SYMBOLS = ("TerrainRenderer", "TerrainRenderParams", "OverlayLayer", "MaterialSet", "IBL")


def _adapter_is_terrain_safe(probe: dict) -> bool:
    if probe.get("status") != "ok":
        return False
    device_type = str(probe.get("device_type", "")).lower()
    if device_type not in HARDWARE_DEVICE_TYPES:
        return False
    name = str(probe.get("name", "")).lower()
    return not any(token in name for token in SOFTWARE_ADAPTER_TOKENS)


def _write_test_hdr(path: Path, width: int = 8, height: int = 4) -> None:
    with path.open("wb") as handle:
        handle.write(b"#?RADIANCE\n")
        handle.write(b"FORMAT=32-bit_rle_rgbe\n\n")
        handle.write(f"-Y {height} +X {width}\n".encode())
        for y in range(height):
            for x in range(width):
                r = int((x / max(width - 1, 1)) * 255)
                g = int((y / max(height - 1, 1)) * 255)
                handle.write(bytes([r, g, 164, 128]))


def _build_heightmap(size: int = 32) -> np.ndarray:
    x = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    y = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    hill = 0.55 * np.exp(-((xx + 0.2) ** 2 * 7.5 + (yy - 0.1) ** 2 * 9.0))
    ridge = 0.25 * np.exp(-((xx - 0.35) ** 2 * 24.0 + (yy + 0.15) ** 2 * 16.0))
    slope = 0.20 * (1.0 - yy) + 0.08 * xx
    heightmap = hill + ridge + slope
    heightmap -= heightmap.min()
    heightmap /= max(float(heightmap.max()), 1e-6)
    return heightmap.astype(np.float32)


def _build_overlay():
    cmap = f3d.Colormap1D.from_stops(
        stops=[
            (0.0, "#18391f"),
            (0.40, "#4e7c35"),
            (0.72, "#9a8552"),
            (1.0, "#f3f5f9"),
        ],
        domain=(0.0, 1.0),
    )
    return f3d.OverlayLayer.from_colormap1d(cmap, strength=1.0)


def _running_on_unsupported_hosted_macos_ci() -> bool:
    # An explicitly selected Metal support diagnostic may opt in after its
    # terrain probe succeeds. Hosted macOS is never an acceptance prerequisite.
    return (
        os.environ.get("GITHUB_ACTIONS") == "true"
        and platform.system() == "Darwin"
        and os.environ.get("FORGE3D_ALLOW_HOSTED_MACOS_TERRAIN") != "1"
    )


def _running_on_unsupported_hosted_windows_ci() -> bool:
    # Hosted Windows runners can crash inside adapter probing before tests have
    # a chance to skip terrain image cases cleanly. A labeled self-hosted GPU
    # lane opts in explicitly after its own hardware probe succeeds.
    return (
        os.environ.get("GITHUB_ACTIONS") == "true"
        and platform.system() == "Windows"
        and os.environ.get("FORGE3D_ALLOW_HOSTED_WINDOWS_TERRAIN") != "1"
    )


@lru_cache(maxsize=1)
def _terrain_rendering_unavailable_reason() -> "str | None":
    """Return None when terrain rendering is available, else why it is not.

    The reason is what makes ``FORGE3D_TESSELLA_REQUIRED_GPU`` load-bearing:
    on the required hardware lane an absent GPU must fail with a cause, not
    silently degrade into a skip.
    """
    if _running_on_unsupported_hosted_macos_ci() or _running_on_unsupported_hosted_windows_ci():
        return "hosted CI runner without a terrain-safe GPU"

    if not f3d.has_gpu():
        return "forge3d.has_gpu() reported no usable adapter"
    missing = [name for name in REQUIRED_SYMBOLS if not hasattr(f3d, name)]
    if missing:
        return f"native terrain symbols missing: {', '.join(missing)}"

    probe = f3d.device_probe(os.environ.get("WGPU_BACKEND"))
    if not _adapter_is_terrain_safe(probe):
        return f"adapter is not terrain-safe: {probe}"

    env = os.environ.copy()
    repo = Path(__file__).resolve().parents[1]
    # The golden lane validates the installed wheel.  Do not prepend the source
    # package here: it shadows that wheel but does not contain the platform
    # native extension, making the child falsely report that terrain is absent.
    path_entries = [str(repo / "tests")]
    if env.get("PYTHONPATH"):
        path_entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(path_entries)

    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from _terrain_runtime import _terrain_rendering_available_inprocess as p; "
                "raise SystemExit(0 if p() else 1)",
            ],
            cwd=str(repo),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
    except OSError as error:
        return f"terrain probe child failed to start: {error}"
    except subprocess.TimeoutExpired:
        return "terrain probe child timed out after 120s"
    if result.returncode != 0:
        return f"terrain probe child exited with status {result.returncode}"
    return None


def terrain_rendering_available() -> bool:
    reason = _terrain_rendering_unavailable_reason()
    if reason is None:
        return True
    if os.environ.get("FORGE3D_TESSELLA_REQUIRED_GPU") == "1":
        raise RuntimeError(
            "FORGE3D_TESSELLA_REQUIRED_GPU=1 requires the TESSELLA hardware lane, "
            f"but terrain rendering is unavailable: {reason}"
        )
    return False


def _terrain_rendering_available_inprocess() -> bool:
    if not f3d.has_gpu() or not all(hasattr(f3d, name) for name in REQUIRED_SYMBOLS):
        return False

    probe = f3d.device_probe(os.environ.get("WGPU_BACKEND"))
    if not _adapter_is_terrain_safe(probe):
        return False

    with tempfile.NamedTemporaryFile(suffix=".hdr", delete=False) as tmp_hdr:
        hdr_path = Path(tmp_hdr.name)

    try:
        session = f3d.Session(window=False)
        renderer = f3d.TerrainRenderer(session)
        material_set = f3d.MaterialSet.terrain_default()
        heightmap = _build_heightmap()
        params = f3d.TerrainRenderParams(
            make_terrain_params_config(
                size_px=(96, 64),
                render_scale=1.0,
                terrain_span=2.8,
                msaa_samples=1,
                z_scale=1.35,
                exposure=1.0,
                domain=(0.0, 1.0),
                albedo_mode="colormap",
                colormap_strength=1.0,
                ibl_enabled=True,
                light_azimuth_deg=138.0,
                light_elevation_deg=24.0,
                sun_intensity=2.4,
                cam_radius=4.6,
                cam_phi_deg=138.0,
                cam_theta_deg=58.0,
                fov_y_deg=54.0,
                camera_mode="screen",
                overlays=[_build_overlay()],
                pom=PomSettings(False, "Occlusion", 0.0, 1, 1, 0, False, False),
            )
        )
        _write_test_hdr(hdr_path)
        ibl = f3d.IBL.from_hdr(str(hdr_path), intensity=1.0)
        renderer.render_terrain_pbr_pom(
            material_set=material_set,
            env_maps=ibl,
            params=params,
            heightmap=heightmap,
            target=None,
            water_mask=None,
        )
        return True
    except Exception:
        return False
    finally:
        hdr_path.unlink(missing_ok=True)


def shadow_transition_scene(tmp_path: Path, shading_model="lambert_physical"):
    """Small deterministic scene shared by shadow filter and media transitions."""
    from forge3d.terrain_params import AovSettings

    config = make_terrain_params_config(
        size_px=(128, 96),
        render_scale=1.0,
        terrain_span=60.0,
        msaa_samples=1,
        z_scale=1.0,
        exposure=1.0,
        domain=(0.0, 20.0),
        camera_mode="mesh:yup",
        cam_phi_deg=90.0,
        cam_theta_deg=28.0,
        cam_radius=60.0,
        cam_target=(0.0, 4.0, 0.0),
        clip=(0.1, 150.0),
        light_azimuth_deg=45.0,
        light_elevation_deg=45.0,
        sun_intensity=4.0,
        terrain_shading_model=shading_model,
        albedo_mode="material",
        colormap_strength=0.0,
        aov=AovSettings(enabled=True, transmittance=True, in_scatter=True),
    )
    renderer = f3d.TerrainRenderer(f3d.Session(window=False))
    material = f3d.MaterialSet.custom((0.8, 0.8, 0.8), 0.0, 1.0, normal_strength=0.0)
    hdr = tmp_path / "sky.hdr"
    hdr.write_bytes(
        b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\x80\x80\x80\x81"
    )
    ibl = f3d.IBL.from_hdr(str(hdr), intensity=0.15)
    return config, renderer, material, ibl


def check_dx12_shadow_reactivation(tmp_path: Path):
    """Run in a fresh DX12 process without probing any other terrain pipeline."""
    import json
    from dataclasses import replace

    import pytest

    probe = f3d.device_probe("dx12")
    print(probe, flush=True)
    if not _adapter_is_terrain_safe(probe) or probe.get("software_fallback"):
        raise SystemExit(77)
    assert probe["backend"].lower() == "dx12"

    print("Initialize the DX12 shadow scene", flush=True)
    config, renderer, material, ibl = shadow_transition_scene(tmp_path, "stylized")
    dem = np.zeros((64, 64), dtype=np.float32)
    dem[:, ::8] = 11.0
    dem[::8, :] = 11.0

    def draw(technique, enabled=True):
        print(f"Render {technique} with shadows enabled={enabled}", flush=True)
        config.shadows = replace(
            config.shadows,
            enabled=enabled,
            technique=technique,
            resolution=1024,
            cascades=1,
        )
        frame = renderer.render_terrain_pbr_pom(
            material, ibl, f3d.TerrainRenderParams(config), dem
        )
        report = json.loads(f3d.render_execution_report())
        modules = report["engine"]["wgsl_module_hashes"]
        assert ("terrain.shadow_depth.shader" in modules) == enabled
        variant = technique.lower() if enabled else "unshadowed"
        assert {k for k in modules if k.startswith("terrain_pbr_pom.")} == {
            f"terrain_pbr_pom.local_{variant}.shader"
        }
        return frame.to_numpy().copy()

    pcf = draw("PCF")
    disabled = draw("HARD", enabled=False)
    first = draw("HARD")
    assert np.any(first != pcf)
    assert np.any(first != disabled)
    np.testing.assert_array_equal(draw("HARD"), first)
    np.testing.assert_array_equal(draw("PCF"), pcf)

    # Bypass the dataclass check to exercise native validation as well.
    for unsupported in ("CSM", "UNKNOWN"):
        config.shadows.technique = unsupported
        with pytest.raises(
            (ValueError, RuntimeError), match="Unsupported .*shadow technique"
        ):
            renderer.render_terrain_pbr_pom(
                material, ibl, f3d.TerrainRenderParams(config), dem
            )
