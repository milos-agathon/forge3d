"""Small MapScene fixtures shared by the Phase C engine-contract tests."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import forge3d as f3d

FUJI = Path(__file__).resolve().parents[1] / "assets" / "tif" / "Mount_Fuji_30m.tif"

# Equirect columns (u = atan2(z, x) / 2pi + 0.5 in the environment frame,
# +X east, +Y up, +Z south): west at u = 0 and 1, north 0.25, east 0.5,
# south 0.75. Each quadrant of the upper hemisphere gets one saturated hue.
CARDINAL_COLORS = {
    "north": (1.0, 1.0, 0.0),
    "east": (1.0, 0.0, 0.0),
    "south": (0.0, 1.0, 0.0),
    "west": (0.0, 0.0, 1.0),
}
CARDINAL_CENTRES = {"west": 0.0, "north": 0.25, "east": 0.5, "south": 0.75}
LOWER_HEMISPHERE = (0.18, 0.18, 0.18)


def write_rgbe(path: Path, rgb: np.ndarray) -> Path:
    """Minimal flat Radiance writer, independent of the engine under test.

    Fixtures must not depend on the engine's own HDR writer (itself a
    contract under test), so a control build without it still reaches the
    GPU checks.
    """
    image = np.asarray(rgb, dtype=np.float64)
    height, width = image.shape[:2]
    peak = image.max(axis=2)
    _, exponent = np.frexp(np.where(peak > 1e-32, peak, 1.0))
    scale = np.where(peak > 1e-32, np.ldexp(1.0, 8 - exponent), 0.0)
    quads = np.zeros((height, width, 4), np.uint8)
    quads[..., :3] = np.clip(np.floor(image * scale[..., None]), 0, 255)
    quads[..., 3] = np.where(peak > 1e-32, exponent + 128, 0)
    header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n" + f"-Y {height} +X {width}\n".encode()
    Path(path).write_bytes(header + quads.tobytes())
    return Path(path)


def cardinal_hdr(path: Path, width: int = 128, height: int = 64, scale: float = 0.8) -> Path:
    """An equirect whose upper hemisphere is one hue per compass quadrant."""
    image = np.empty((height, width, 3), dtype=np.float32)
    for column in range(width):
        image[: height // 2, column] = np.asarray(CARDINAL_COLORS[quadrant_of_u((column + 0.5) / width)]) * scale
    image[height // 2:] = LOWER_HEMISPHERE
    return write_rgbe(path, image)


def ramp_hdr(path: Path, width: int = 64, height: int = 32, bias: float = 0.0) -> Path:
    """A smooth, non-uniform sky; ``bias`` changes its content, not its size."""
    v = (np.arange(height, dtype=np.float32)[:, None] + 0.5) / height
    u = (np.arange(width, dtype=np.float32)[None, :] + 0.5) / width
    image = np.stack([
        0.6 + 0.4 * np.cos(2 * np.pi * u) * (1 - v) + bias,
        0.7 - 0.3 * v + np.zeros_like(u),
        0.9 - 0.5 * v + 0.1 * np.sin(2 * np.pi * u) + bias * 0.5,
    ], axis=-1)
    return write_rgbe(path, np.clip(image, 0.0, None))


def quadrant_of_u(u: float) -> str:
    u = u % 1.0
    return min(CARDINAL_CENTRES, key=lambda name: min(abs(u - CARDINAL_CENTRES[name]),
                                                    1.0 - abs(u - CARDINAL_CENTRES[name])))


def distance_to_quadrant_edge(u: float) -> float:
    """Angular distance (in turns) from ``u`` to the nearest quadrant boundary."""
    edges = np.array([0.125, 0.375, 0.625, 0.875])
    d = np.abs((u % 1.0) - edges)
    return float(np.min(np.minimum(d, 1.0 - d)))


def flat_recipe(
    *,
    hdr_path: Path | None,
    sky: Mapping[str, Any] | None = None,
    ibl_intensity: Any = None,
    aovs: Sequence[str] = (),
    size: tuple[int, int] = (128, 96),
    azimuth_deg: float = 0.0,
    elevation_deg: float = 76.0,
    distance: float = 60.0,
    fov_deg: float = 50.0,
    heights: np.ndarray | None = None,
    camera_mode: str = "mesh:zup:north",
) -> Any:
    """A 64 m flat (or given) terrain lit by an HDR, every optional effect off."""
    data = np.zeros((64, 64), np.float32) if heights is None else np.asarray(heights, np.float32)
    ibl: dict[str, Any] = {}
    if hdr_path is not None:
        ibl["path"] = str(hdr_path)
    if ibl_intensity is not None:
        ibl["intensity"] = ibl_intensity
    settings: dict[str, Any] = {
        "cli_params": {"camera_mode": camera_mode},
        "renderer_config": {"gi": {"modes": ["ibl"]}, "shadows": {"enabled": False},
                            **({"ibl": {"path": str(hdr_path)}} if hdr_path is not None else {})},
        "ibl": ibl,
        "height_ao": {"enabled": False},
        "sun_visibility": {"enabled": False},
        "fog": {"density": 0.0},
    }
    if sky is not None:
        settings["sky"] = dict(sky)
    return f3d.SceneRecipe(
        f3d.TerrainSource(data=data, crs="EPSG:32632", metadata={
            "width": int(data.shape[1]), "height": int(data.shape[0]),
            "source_id": "phase-c-fixture-" + hashlib.sha256(data.tobytes()).hexdigest()[:12],
        }),
        f3d.OrbitCamera(distance=distance, elevation_deg=elevation_deg, azimuth_deg=azimuth_deg, fov_deg=fov_deg),
        f3d.LightingPreset("custom", sun_direction=(0.3, 0.6, 0.74), settings=settings),
        output=f3d.OutputSpec(width=size[0], height=size[1], aovs=tuple(aovs)),
    )


def render(recipe: Any, path: Path) -> f3d.MapScene:
    scene = f3d.MapScene(recipe=recipe)
    scene.render(str(path))
    assert scene.last_render_backend == "gpu_terrain", scene.last_render_backend
    return scene


def zup_pixel_rays(params: Any, width: int, height: int) -> np.ndarray:
    """World rays of every pixel centre for a ``mesh:zup[:north]`` orbit camera.

    Transcribed from the documented orbit (``theta`` from +Z, ``phi`` the
    azimuth in the terrain plane, up = +Z) and a right-handed perspective with
    a vertical field of view; independent of the renderer's matrix code.
    """
    phi, theta = math.radians(params.cam_phi_deg), math.radians(params.cam_theta_deg)
    offset = np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])
    forward = -offset / np.linalg.norm(offset)
    right = np.cross(forward, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    render_w, render_h = params.size_px
    aspect = render_w / render_h
    t = math.tan(math.radians(params.fov_y_deg) / 2.0)
    xs = (np.arange(width) + 0.5) / width * 2.0 - 1.0
    ys = 1.0 - (np.arange(height) + 0.5) / height * 2.0
    gx, gy = np.meshgrid(xs * t * aspect, ys * t)
    rays = forward + gx[..., None] * right + gy[..., None] * up
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    if "north" in [part.strip().lower() for part in str(params.camera_mode).split(":")[1:]]:
        # `north` orbits in a geographic frame (+Y north) and views the mesh
        # world (rows along +Y south) through a Y reflection.
        rays = rays * np.array([1.0, -1.0, 1.0])
    return rays


def zup_to_env(rays: np.ndarray, rotation_rad: float = 0.0) -> np.ndarray:
    """The terrain shader's IBL lookup frame: swap Y/Z, then rotate about +Y."""
    env = rays[..., [0, 2, 1]]
    s, c = math.sin(rotation_rad), math.cos(rotation_rad)
    return np.stack([env[..., 0] * c + env[..., 2] * s, env[..., 1], -env[..., 0] * s + env[..., 2] * c], axis=-1)


def classify_hue(rgb: np.ndarray) -> np.ndarray:
    """Name the dominant cardinal hue of each display pixel ('' if none)."""
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    names = np.full(rgb.shape[:-1], "", dtype=object)
    names[(r > 2 * np.maximum(g, b)) & (r > 40)] = "east"
    names[(g > 2 * np.maximum(r, b)) & (g > 40)] = "south"
    names[(b > 2 * np.maximum(r, g)) & (b > 40)] = "west"
    yellow = (np.minimum(r, g) > 2 * b) & (np.abs(r - g) < 0.35 * np.maximum(r, g)) & (r > 40)
    names[yellow] = "north"
    return names


def record_evidence(name: str, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    """Append CSV rows under ``$FORGE3D_PHASE_C_EVIDENCE`` when it is set.

    Qualification runs set the variable to keep the measured numbers next to
    the test results; ordinary runs write nothing.
    """
    import csv
    import os

    root = os.environ.get("FORGE3D_PHASE_C_EVIDENCE")
    if not root:
        return
    path = Path(root) / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if new:
            writer.writerow(header)
        writer.writerows(rows)
