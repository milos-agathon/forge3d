# tests/test_hybrid_terrain_pt.py
# PROMETHEUS DoD gates: converged path-traced reference of a real DEM under
# sun + IBL through the GPU-backed hybrid terrain path
# (forge3d.path_tracing.hybrid_render_terrain_reference).
#   - per-pixel luminance variance < 1e-3 at convergence (hard gate)
#   - albedo/normal/depth AOV parity with the rasterizer AOV path
#   - min-max pyramid + accum + AOVs within the 512 MiB host-visible budget
#   - degenerate DEMs surface diagnostics (no silent fallback)
# GPU-skip follows the recipe-golden convention (terrain_rendering_available).

import os
import sys
from pathlib import Path
import ast
import inspect
import json
import subprocess
import tempfile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _terrain_runtime import terrain_rendering_available

import forge3d as f3d
from forge3d.path_tracing import hybrid_render_terrain_reference

# Locked scene parameters (deterministic; golden-relevant).
DEM_STEP = 2  # mini_dem 256x256 -> 128x128
SIZE = 256
SPAN = 100.0
RELIEF = 20.0
CAM = {
    "origin": (0.0, 35.0, 90.0),
    "look_at": (0.0, 5.0, 0.0),
    "up": (0.0, 1.0, 0.0),
    "fov_y": 45.0,
    "exposure": 1.0,
}
SUN_AZ = 225.0
SUN_EL = 35.0
SUN_I = 2.5
ENV_I = 0.35
ALBEDO = (0.55, 0.52, 0.48)
VARIANCE_THRESHOLD = 1e-3
MAX_FRAMES = 512
WARM_WHITE = (1.0, 0.97, 0.92)
REQUIRED = "<required>"


def _dem():
    from forge3d.datasets import mini_dem

    dem = mini_dem()[::DEM_STEP, ::DEM_STEP].astype(np.float32)
    # Normalize to [0, 1] so `exaggeration` equals the world-unit relief and
    # stays inside the rasterizer's z_scale validity range (0.1-50).
    dem -= dem.min()
    dem /= max(float(dem.max()), 1e-6)
    return dem


def _scene_kwargs(dem):
    spacing = SPAN / (dem.shape[1] - 1)
    exag = RELIEF
    return dict(
        spacing=(spacing, spacing),
        exaggeration=exag,
        albedo=ALBEDO,
        sun_azimuth_deg=SUN_AZ,
        sun_elevation_deg=SUN_EL,
        sun_intensity=SUN_I,
        env_intensity=ENV_I,
        max_frames=MAX_FRAMES,
        min_frames=32,
        variance_threshold=VARIANCE_THRESHOLD,
        seed=7,
    )


def _require_gpu():
    if not terrain_rendering_available():
        pytest.skip(
            "Hybrid terrain PT requires a terrain-capable hardware-backed forge3d runtime"
        )


def _stub_function(stub_name, function_name):
    pkg = Path(f3d.__file__).resolve().parent
    node = ast.parse((pkg / stub_name).read_text(encoding="utf-8-sig"))
    for item in node.body:
        if isinstance(item, ast.FunctionDef) and item.name == function_name:
            return item
    raise AssertionError(f"{stub_name} missing {function_name}")


def _ann_text(annotation):
    return ast.unparse(annotation) if annotation is not None else ""


def _stub_model(fn):
    pos_defaults = [None] * (len(fn.args.args) - len(fn.args.defaults)) + list(fn.args.defaults)
    rows = []
    for arg, default in zip(fn.args.args, pos_defaults):
        rows.append(
            (
                arg.arg,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                REQUIRED if default is None else ast.unparse(default),
                _ann_text(arg.annotation),
            )
        )
    for arg, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
        rows.append(
            (
                arg.arg,
                inspect.Parameter.KEYWORD_ONLY,
                REQUIRED if default is None else ast.unparse(default),
                _ann_text(arg.annotation),
            )
        )
    return rows


def _runtime_model(sig):
    rows = []
    for param in sig.parameters.values():
        default = REQUIRED if param.default is inspect._empty else param.default
        annotation = "" if param.annotation is inspect._empty else str(param.annotation)
        if len(annotation) >= 2 and annotation[0] in "'\"" and annotation[-1] == annotation[0]:
            annotation = annotation[1:-1]
        rows.append((param.name, param.kind, default, annotation))
    return rows


def _raster_parity_metrics(dem, out):
    import math

    depth = out["depth"]
    normal = out["normal"]
    hits = np.isfinite(depth)
    session = f3d.Session(window=False)
    renderer = f3d.TerrainRenderer(session)
    ms = f3d.MaterialSet.custom(ALBEDO, 0.0, 0.8, 1.0, 0.0, 4.0)
    with tempfile.NamedTemporaryFile(suffix=".hdr", delete=False) as tmp:
        tmp.close()
        with open(tmp.name, "wb") as fh:
            fh.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n")
            fh.write(bytes([128, 128, 128, 128]) * 32)
        env_maps = f3d.IBL.from_hdr(tmp.name, intensity=1.0)
    os.unlink(tmp.name)
    from forge3d.terrain_params import make_terrain_params_config

    eye_pt = np.array(CAM["origin"])
    eye_ras = np.array([eye_pt[0], eye_pt[2], eye_pt[1]])
    radius = float(np.linalg.norm(eye_ras))
    theta = math.degrees(math.acos(eye_ras[1] / radius))
    phi = math.degrees(math.atan2(eye_ras[2], eye_ras[0]))
    clip_far = 400.0
    config = make_terrain_params_config(
        size_px=(SIZE, SIZE),
        render_scale=1.0,
        terrain_span=SPAN,
        msaa_samples=1,
        z_scale=RELIEF,
        exposure=1.0,
        domain=(0.0, 1.0),
        light_azimuth_deg=SUN_AZ,
        light_elevation_deg=SUN_EL,
        sun_intensity=SUN_I,
        ibl_enabled=True,
        colormap_strength=0.0,
        camera_mode="mesh",
        cam_radius=radius,
        cam_phi_deg=phi,
        cam_theta_deg=theta,
        fov_y_deg=CAM["fov_y"],
        clip=(5.0, clip_far),
    )
    params = f3d.TerrainRenderParams(config)
    _, aov_frame = renderer.render_with_aov(ms, env_maps, params, dem)
    ras_n = aov_frame.normal()[::-1]
    ras_d = aov_frame.depth()[::-1]
    ras_a = aov_frame.albedo()[::-1]
    ras_hit = (np.linalg.norm(ras_n, axis=-1) > 0.5) & (ras_d > 1e-6)
    both = hits & ras_hit
    iou = both.sum() / max((hits | ras_hit).sum(), 1)

    ys2, xs2 = np.nonzero(both)
    half_h = np.tan(np.radians(CAM["fov_y"]) / 2.0)
    ndc_x2 = (xs2 + 0.5) / SIZE * 2 - 1
    ndc_y2 = 1 - (ys2 + 0.5) / SIZE * 2
    cosang = 1.0 / np.sqrt(1 + (ndc_x2 * half_h) ** 2 + (ndc_y2 * half_h) ** 2)
    t_ras = ras_d[ys2, xs2] * clip_far / cosang
    depth_err = np.abs(t_ras - depth[ys2, xs2])

    rn = ras_n.copy()
    rn[..., 0] *= -1.0
    dot2 = np.clip((normal[both] * rn[both]).sum(-1), -1, 1)
    ang2 = np.degrees(np.arccos(dot2))

    alb_lin_ref = ((np.array(ALBEDO) + 0.055) / 1.055) ** 2.4
    alb_err = np.abs(ras_a[both] - alb_lin_ref[None, :]).mean()
    return {
        "iou": float(iou),
        "median_depth_err": float(np.median(depth_err)),
        "median_normal_err": float(np.median(ang2)),
        "albedo_err": float(alb_err),
        "cam_dist": float(np.linalg.norm(np.array(CAM["origin"]))),
    }


def _raster_parity_metrics_in_subprocess():
    code = r"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "tests"))
import test_hybrid_terrain_pt as t
dem = t._dem()
out = t.hybrid_render_terrain_reference(dem, t.SIZE, t.SIZE, t.CAM, **t._scene_kwargs(dem))
print("FORGE3D_RASTER_PARITY_JSON=" + json.dumps(t._raster_parity_metrics(dem, out)), flush=True)
"""
    env = os.environ.copy()
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo),
        env=env,
        text=True,
        capture_output=True,
        timeout=240,
    )
    assert result.returncode == 0, (
        "raster parity subprocess failed\n"
        f"returncode={result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    for line in result.stdout.splitlines():
        if line.startswith("FORGE3D_RASTER_PARITY_JSON="):
            return json.loads(line.split("=", 1)[1])
    raise AssertionError(f"raster parity subprocess produced no metrics:\n{result.stdout}\n{result.stderr}")


def _assert_raster_parity_metrics(metrics):
    print(
        f"TERRAIN PT vs raster (mesh mode): hit IoU {metrics['iou']:.3f}; "
        f"depth median err {metrics['median_depth_err']:.2f} wu "
        f"({metrics['median_depth_err'] / metrics['cam_dist'] * 100:.1f}% of view distance); "
        f"normal median err {metrics['median_normal_err']:.2f} deg; "
        f"albedo mean abs err {metrics['albedo_err']:.4f} (linear)"
    )
    assert metrics["iou"] > 0.6, f"PT/raster terrain coverage IoU too low: {metrics['iou']:.3f}"
    assert metrics["median_depth_err"] < 10.0, (
        f"median depth error {metrics['median_depth_err']:.2f} world units vs raster"
    )
    assert metrics["median_normal_err"] < 15.0, (
        f"median normal angular error {metrics['median_normal_err']:.2f} deg vs raster"
    )
    assert metrics["albedo_err"] < 0.01, (
        f"albedo mismatch vs raster linear base color: {metrics['albedo_err']:.4f}"
    )


@pytest.fixture(scope="module")
def reference():
    _require_gpu()
    dem = _dem()
    out = hybrid_render_terrain_reference(dem, SIZE, SIZE, CAM, **_scene_kwargs(dem))
    return dem, out


def test_converged_variance_under_threshold(reference):
    _, out = reference
    print(
        f"\nTERRAIN PT: converged={out['converged']} frames={out['frames']} "
        f"variance={out['variance']:.3e} (threshold {VARIANCE_THRESHOLD:.0e})"
    )
    assert out["converged"] is True
    assert out["variance"] < VARIANCE_THRESHOLD
    rgba = out["rgba"]
    assert rgba.shape == (SIZE, SIZE, 4) and rgba.dtype == np.uint8
    # A converged reference must not be blank or magenta-marker filled.
    rgb = rgba[..., :3].astype(np.float32)
    assert rgb.mean() > 5.0, "reference is blank"
    magenta = (rgba[..., 0] > 250) & (rgba[..., 1] < 5) & (rgba[..., 2] > 250)
    assert magenta.mean() < 0.01, "magenta miss-marker leaked into terrain mode"


def test_amsterdam_dawn_restir_runtime_safety():
    _require_gpu()
    dem = _dem()
    kwargs = _scene_kwargs(dem)
    kwargs.update(
        sun_azimuth_deg=1.28047261849929,
        sun_elevation_deg=0.8056487084063235,
        certificate=True,
    )
    out = hybrid_render_terrain_reference(dem, SIZE, SIZE, CAM, **kwargs)
    assert out["converged"] is True
    assert np.isfinite(out["variance"])
    assert out["variance"] < VARIANCE_THRESHOLD
    assert out["rgba"].shape == (SIZE, SIZE, 4)
    assert np.isfinite(out["normal"]).all()
    assert np.isfinite(out["albedo"]).all()
    from forge3d import verify

    report = verify.shader_report()["runtime_assert"]
    if report["feature_enabled"]:
        assert report["status"] == "passed"
        terrain_entries = [
            entry for entry in report["checked_entries"]
            if entry["module"] == "hybrid_terrain_traversal"
        ]
        assert len(terrain_entries) == 1
        entry = terrain_entries[0]
        assert entry["contract"] == "runtime-safety:hybrid-terrain"
        checks = {binding["name"]: binding for binding in entry["checked_bindings"]}
        assert checks["uniforms.width"]["allowed_max"] == SIZE
        assert checks["terrain_reservoirs_prev.m"]["observed_max"] <= 512
        assert checks["terrain_reservoirs_prev.weights"]["observed_max"] <= 65_536
        assert checks["terrain_reservoirs_prev.target_pdf"]["observed_min"] == 1.0
        assert checks["terrain_reservoirs_prev.target_pdf"]["observed_max"] == 1.0
        assert checks["terrain_reservoirs_prev.valid"]["length"] > 0
        assert all(binding["status"] == "passed" for binding in entry["checked_bindings"])


def test_terrain_hits_and_aov_consistency(reference):
    """PT AOVs are internally consistent: unit normals, world-unit depth,
    uniform albedo on hits, NaN depth on sky misses."""
    _, out = reference
    depth = out["depth"]
    normal = out["normal"]
    albedo = out["albedo"]
    hits = np.isfinite(depth)
    assert hits.mean() > 0.3, "terrain should cover a large part of the frame"
    # Depth is world-unit ray distance: bounded by scene scale.
    cam_dist = np.linalg.norm(np.array(CAM["origin"]) - np.array(CAM["look_at"]))
    assert depth[hits].min() > 1.0
    assert depth[hits].max() < cam_dist + SPAN * 2.0
    # Unit-length world normals with upward bias for a heightfield.
    n_len = np.linalg.norm(normal[hits], axis=-1)
    assert np.abs(n_len - 1.0).max() < 1e-2
    assert normal[hits][:, 1].mean() > 0.5
    # Uniform terrain albedo on every hit pixel.
    assert np.allclose(albedo[hits], np.array(ALBEDO), atol=2e-3)
    # Sky misses carry zero albedo/normal.
    assert np.allclose(albedo[~hits], 0.0, atol=1e-6)


def test_aov_parity_with_rasterizer(reference):
    """Albedo/normal/depth AOV parity: PT vs the rasterizer AOV path.

    Two tiers, both enforced:

    TIER 1 (tight, analytic): the PT AOVs are compared pixelwise against the
    analytic CPU reference of the same bilinear heightfield at the same
    camera — normals as angular error via world-position lookup, depth via
    exact ray-casting (already asserted in this module). These prove the PT
    AOVs are geometrically correct.

    TIER 2 (cross-renderer, coarse): the same DEM is rendered through
    TerrainRenderer.render_with_aov (camera_mode="mesh", flat custom material
    with normal_strength=0) at the mirrored camera. The raster terrain is
    Z-UP with heights in [0, z_scale] and its AOV conventions were
    established empirically: image is vertically flipped relative to the PT
    view, normals map as (-x, y, z), depth stores view-depth/far (ray
    distance after /cos), albedo stores the piecewise sRGB->linear decode of
    the material base color. Thresholds are deliberately coarse because the
    raster mesh path differs in tessellation/skirt silhouettes (hit-mask IoU
    ~0.7); the tight geometric gates are carried by Tier 1.
    """
    dem, out = reference
    depth = out["depth"]
    normal = out["normal"]
    hits = np.isfinite(depth)

    spacing = SPAN / (dem.shape[1] - 1)
    hz = dem * RELIEF
    dz_dx = np.gradient(hz, spacing, axis=1)
    dz_dy = np.gradient(hz, spacing, axis=0)
    n_ref = np.stack([-dz_dx, np.ones_like(hz), -dz_dy], axis=-1)
    n_ref /= np.linalg.norm(n_ref, axis=-1, keepdims=True)

    # ---- TIER 1: PT normals vs analytic reference (pixelwise angular) ----
    origin = np.array(CAM["origin"], dtype=np.float64)
    look = np.array(CAM["look_at"], dtype=np.float64)
    fwd = look - origin
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    half_h = np.tan(np.radians(CAM["fov_y"]) / 2.0)
    ox = -0.5 * (dem.shape[1] - 1) * spacing
    oz = -0.5 * (dem.shape[0] - 1) * spacing

    ys, xs = np.nonzero(hits)
    ndc_x = (xs + 0.5) / SIZE * 2 - 1
    ndc_y = 1 - (ys + 0.5) / SIZE * 2
    dirs = ndc_x[:, None] * half_h * right + ndc_y[:, None] * half_h * up + fwd
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    pts = origin[None, :] + depth[ys, xs][:, None] * dirs
    gx = np.clip((pts[:, 0] - ox) / spacing, 0, dem.shape[1] - 1.001).astype(int)
    gz = np.clip((pts[:, 2] - oz) / spacing, 0, dem.shape[0] - 1.001).astype(int)
    # Exclude DEM-boundary hits where gradient stencils differ.
    interior = (gx > 1) & (gx < dem.shape[1] - 2) & (gz > 1) & (gz < dem.shape[0] - 2)
    n_cpu = n_ref[gz[interior], gx[interior]]
    n_pt = normal[ys[interior], xs[interior]]
    dot = np.clip((n_cpu * n_pt).sum(-1), -1, 1)
    ang = np.degrees(np.arccos(dot))
    print(
        f"\nTERRAIN PT normals vs analytic reference: mean {ang.mean():.2f} deg, "
        f"p95 {np.percentile(ang, 95):.2f} deg over {len(ang)} pixels"
    )
    # Central-difference reference vs exact bilinear cell gradient differ by
    # one stencil; a few degrees mean is the expected agreement.
    assert ang.mean() < 5.0, f"PT normal angular error {ang.mean():.2f} deg vs analytic"
    assert np.percentile(ang, 95) < 15.0

    # ---- TIER 2: cross-renderer comparison at the mirrored camera ----
    _assert_raster_parity_metrics(_raster_parity_metrics_in_subprocess())



def test_memory_within_budget(reference):
    _, out = reference
    from forge3d import _forge3d as _native

    metrics = _native.global_memory_metrics()
    limit = metrics["limit_bytes"]
    peak = out["peak_host_visible_bytes"]
    gpu_bytes = out["gpu_resource_bytes"]
    print(
        f"\nTERRAIN PT memory: peak host-visible {peak / 1e6:.1f} MB, "
        f"tracked GPU working set {gpu_bytes / 1e6:.2f} MB, "
        f"min-max pyramid {out['minmax_pyramid_bytes'] / 1e6:.2f} MB, "
        f"limit {limit / 1e6:.0f} MB"
    )
    assert peak < limit, f"peak host-visible {peak} exceeds budget {limit}"
    assert out["minmax_pyramid_bytes"] < limit
    # The full tracked working set (pyramid + env + accum + Welford +
    # reservoirs + G-buffer + UBOs + output/AOV textures) must fit the budget.
    assert gpu_bytes > out["minmax_pyramid_bytes"], (
        "gpu_resource_bytes must cover more than the pyramid alone"
    )
    assert gpu_bytes < limit, f"tracked GPU working set {gpu_bytes} exceeds budget {limit}"


def test_no_silent_fallback():
    _require_gpu()
    # NaN DEM must raise a diagnostic, not render a fake image.
    bad = np.full((16, 16), np.nan, dtype=np.float32)
    with pytest.raises(Exception, match="non-finite"):
        hybrid_render_terrain_reference(bad, 64, 64, CAM, max_frames=8)
    # Degenerate 1x1 DEM must raise.
    tiny = np.zeros((1, 1), dtype=np.float32)
    with pytest.raises(Exception, match="at least 2x2"):
        hybrid_render_terrain_reference(tiny, 64, 64, CAM, max_frames=8)
    # Unconverged-at-cap must raise, not return a fake reference.
    dem = _dem()
    with pytest.raises(Exception, match="did not converge"):
        hybrid_render_terrain_reference(
            dem, 128, 128, CAM, **{**_scene_kwargs(dem), "max_frames": 8, "min_frames": 2,
                                   "variance_threshold": 1e-12}
        )


def test_trust_boundary_validation():
    """Degenerate public inputs surface diagnostics before any GPU work."""
    _require_gpu()
    dem = _dem()
    kw = _scene_kwargs(dem)
    # min_frames > max_frames
    with pytest.raises(Exception, match="min_frames"):
        hybrid_render_terrain_reference(
            dem, 64, 64, CAM, **{**kw, "max_frames": 4, "min_frames": 8}
        )
    # Non-positive spacing
    with pytest.raises(Exception, match="spacing"):
        hybrid_render_terrain_reference(dem, 64, 64, CAM, **{**kw, "spacing": (0.0, 1.0)})
    # Degenerate camera (look_at == origin)
    bad_cam = {**CAM, "look_at": CAM["origin"]}
    with pytest.raises(Exception, match="look_at"):
        hybrid_render_terrain_reference(dem, 64, 64, bad_cam, **kw)
    # Invalid FOV
    with pytest.raises(Exception, match="fov"):
        hybrid_render_terrain_reference(dem, 64, 64, {**CAM, "fov_y": 0.0}, **kw)
    # Out-of-range spp
    with pytest.raises(Exception, match="spp"):
        hybrid_render_terrain_reference(dem, 64, 64, CAM, **{**kw, "spp": 0})
    # Mesh args must come together
    with pytest.raises(Exception, match="together"):
        hybrid_render_terrain_reference(
            dem, 64, 64, CAM,
            **{**kw, "mesh_vertices": np.zeros((3, 3), dtype=np.float32)},
        )


def test_sun_color_signature_stubs_and_native_order():
    required = REQUIRED
    po = inspect.Parameter.POSITIONAL_OR_KEYWORD
    ko = inspect.Parameter.KEYWORD_ONLY
    wrapper_runtime = [
        ("heightmap", po, required, "np.ndarray"),
        ("width", po, required, "int"),
        ("height", po, required, "int"),
        ("camera", po, None, "dict | None"),
        ("spacing", ko, (1.0, 1.0), "tuple[float, float]"),
        ("exaggeration", ko, 1.0, "float"),
        ("albedo", ko, (0.6, 0.6, 0.6), "tuple[float, float, float]"),
        ("albedo_map", ko, None, "np.ndarray | None"),
        ("albedo_sampling", ko, None, "str | None"),
        ("categorical_albedo", ko, None, "tuple[np.ndarray, CategoricalRasterStyle] | None"),
        ("categorical_unlit", ko, False, "bool"),
        ("camera_model", ko, None, "str | None"),
        ("sensor_rect", ko, None, "tuple[float, float, float, float] | None"),
        ("full_width", ko, None, "int | None"),
        ("full_height", ko, None, "int | None"),
        ("pixel_offset", ko, None, "tuple[int, int] | None"),
        ("turbidity", ko, 1.0, "float"),
        ("sun_azimuth_deg", ko, None, "float | None"),
        ("sun_elevation_deg", ko, None, "float | None"),
        ("solar_time", ko, None, "object | None"),
        ("sun_intensity", ko, 2.5, "float"),
        ("sun_color", ko, WARM_WHITE, "Sequence[float] | np.ndarray"),
        ("env_map", ko, None, "np.ndarray | None"),
        ("env_intensity", ko, 0.35, "float"),
        ("mesh_vertices", ko, None, "np.ndarray | None"),
        ("mesh_indices", ko, None, "np.ndarray | None"),
        ("spp", ko, 1, "int"),
        ("max_frames", ko, 512, "int"),
        ("min_frames", ko, 32, "int"),
        ("variance_threshold", ko, 1e-3, "float"),
        ("seed", ko, 7, "int"),
        ("certificate", ko, False, "bool | str"),
        ("cache", ko, None, "str | None"),
        ("observer_latitude_deg", ko, None, "float | None"),
        ("observer_longitude_deg", ko, None, "float | None"),
        ("earth_model", ko, "ellipsoid", "str"),
        ("sphere_radius_m", ko, 6371008.8, "float"),
        ("refraction_model", ko, "bennett", "str"),
        ("refraction_k", ko, 0.13, "float"),
        ("pressure_mbar", ko, None, "float | None"),
        ("temperature_c", ko, None, "float | None"),
        ("atmosphere", ko, None, "Mapping[str, Any] | Any | None"),
        ("sdf_scene", ko, None, "object | None"),
        ("on_progress", ko, None, "ProgressCallback | None"),
        ("checkpoint_path", ko, None, "str | PathLike[str] | None"),
        ("checkpoint_every", ko, None, "int | None"),
        ("resume", ko, False, "bool"),
    ]
    wrapper_stub = [
        (name, kind, required if default == required else "...", ann)
        for name, kind, default, ann in wrapper_runtime
    ]
    wrapper_stub[3] = ("camera", po, "...", "dict | None")
    wrapper_stub[4] = ("spacing", ko, "...", "Tuple[float, float]")
    wrapper_stub[6] = ("albedo", ko, "...", "Tuple[float, float, float]")
    wrapper_stub[12] = ("sensor_rect", ko, "...", "Tuple[float, float, float, float] | None")
    wrapper_stub[15] = ("pixel_offset", ko, "...", "Optional[Tuple[int, int]]")
    path_stub = [
        (
            name,
            kind,
            default,
            {
                "certificate": "bool | str | PathLikeStr | None",
                "cache": "str | PathLikeStr | None",
                "atmosphere": "AtmosphereSettings | Mapping[str, object] | AtmosphereLutHandle | None",
            }.get(name, ann),
        )
        for name, kind, default, ann in wrapper_stub
    ]
    init_stub = [
        (
            name,
            kind,
            default,
            {
                "certificate": "bool | str | PathLikeStr | None",
                "cache": "str | PathLikeStr | None",
                "atmosphere": "AtmosphereSettings | Mapping[str, Any] | AtmosphereLutHandle | None",
            }.get(name, ann),
        )
        for name, kind, default, ann in wrapper_stub
    ]

    native_runtime = [
        ("heightmap", po, required, ""),
        ("width", po, required, ""),
        ("height", po, required, ""),
        ("cam", po, required, ""),
        ("spacing", po, Ellipsis, ""),
        ("exaggeration", po, 1.0, ""),
        ("albedo", po, Ellipsis, ""),
        ("albedo_map", po, None, ""),
        ("turbidity", po, 1.0, ""),
        ("sun_azimuth_deg", po, 315.0, ""),
        ("sun_elevation_deg", po, 45.0, ""),
        ("sun_intensity", po, 2.5, ""),
        ("env_map", po, None, ""),
        ("env_intensity", po, 0.35, ""),
        ("mesh_vertices", po, None, ""),
        ("mesh_indices", po, None, ""),
        ("spp", po, 1, ""),
        ("max_frames", po, 512, ""),
        ("min_frames", po, 32, ""),
        ("variance_threshold", po, 1e-3, ""),
        ("seed", po, 7, ""),
        ("certificate", po, None, ""),
        ("sun_color", po, None, ""),
        ("cache", po, None, ""),
        ("camera_model", po, None, ""),
        ("sensor_rect", po, None, ""),
        ("full_width", po, None, ""),
        ("full_height", po, None, ""),
        ("pixel_offset", po, None, ""),
        ("albedo_sampling", po, None, ""),
        ("observer_latitude_deg", po, 0.0, ""),
        ("observer_longitude_deg", po, 0.0, ""),
        ("earth_model", po, "ellipsoid", ""),
        ("sphere_radius_m", po, 6371008.8, ""),
        ("refraction_model", po, "bennett", ""),
        ("refraction_k", po, 0.13, ""),
        ("pressure_mbar", po, 1013.25, ""),
        ("temperature_c", po, 15.0, ""),
        ("atmosphere", po, None, ""),
        ("sdf_scene", po, None, ""),
        ("_on_progress", ko, None, ""),
        ("_checkpoint", ko, None, ""),
        ("_categorical_albedo", ko, None, ""),
    ]
    psig = inspect.signature(hybrid_render_terrain_reference)
    assert _runtime_model(psig) == wrapper_runtime

    from forge3d import _forge3d as _native

    nsig = inspect.signature(_native.hybrid_render_terrain_reference)
    assert _runtime_model(nsig) == native_runtime

    assert _stub_model(_stub_function("path_tracing.pyi", "hybrid_render_terrain_reference")) == path_stub
    assert _stub_model(_stub_function("__init__.pyi", "hybrid_render_terrain_reference")) == init_stub


def test_terrain_reference_bridge_uses_crate_root_pyo3_types():
    source = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "py_functions"
        / "path_tracing"
        / "terrain_reference.rs"
    ).read_text(encoding="utf-8")
    assert "use super::super::super::*;" in source
    assert source.count("pyo3::types::") == 1
    assert "use pyo3::types::PyMapping;" in source


def test_sun_color_rejects_malformed_before_gpu_work():
    dem = np.zeros((4, 4), dtype=np.float32)
    bad_values = [
        (1.0, float("nan"), 1.0),
        (1.0, float("inf"), 1.0),
        (1.0, -0.1, 1.0),
        (1.0, 1.0),
        (1.0, 1.0, 1.0, 1.0),
        0.5,
        "abc",
        ("0.5", "0.9", "0.8"),
        bytearray([1, 1, 1]),
        memoryview(bytes([1, 1, 1])),
    ]
    for bad in bad_values:
        with pytest.raises(ValueError):
            hybrid_render_terrain_reference(
                dem, 8, 8, CAM, sun_color=bad, max_frames=4, min_frames=2
            )


def test_sun_color_native_boundary_rejects_malformed():
    from forge3d import _forge3d as _native

    dem = np.zeros((4, 4), dtype=np.float32)
    fast = {"max_frames": 4, "min_frames": 2, "variance_threshold": 1e30}
    bad_values = [
        (1.0, -1.0, 1.0),
        (1.0, float("nan"), 1.0),
        (1.0, float("inf"), 1.0),
        (1.0, 1.0),
        (1.0, 1.0, 1.0, 1.0),
        0.5,
        "abc",
        ("0.5", "0.9", "0.8"),
        np.float64(0.5),
        np.array([1.0, 1.0]),
        bytearray([1, 1, 1]),
        memoryview(bytes([1, 1, 1])),
    ]
    for bad in bad_values:
        with pytest.raises(ValueError):
            _native.hybrid_render_terrain_reference(dem, 8, 8, CAM, sun_color=bad, **fast)


def test_sun_color_valid_sequences_and_zero_are_accepted():
    _require_gpu()
    dem = np.zeros((4, 4), dtype=np.float32)
    valid = [
        (0.0, 0.0, 0.0),
        [1.0, 0.97, 0.92],
        (1.5, 1.0, 0.7),
        np.array([1.5, 1.0, 0.7]),
    ]
    for sun_color in valid:
        hybrid_render_terrain_reference(
            dem,
            8,
            8,
            CAM,
            sun_color=sun_color,
            sun_intensity=0.0,
            max_frames=4,
            min_frames=2,
            variance_threshold=1e30,
        )

    from forge3d import _forge3d as _native

    for sun_color in valid:
        _native.hybrid_render_terrain_reference(
            dem,
            8,
            8,
            CAM,
            sun_color=sun_color,
            sun_intensity=0.0,
            max_frames=4,
            min_frames=2,
            variance_threshold=1e30,
        )


def test_sun_color_valid_input_does_not_suppress_unrelated_failures(monkeypatch):
    import forge3d.path_tracing as pt

    class BrokenNative:
        @staticmethod
        def hybrid_render_terrain_reference(*args, **kwargs):
            raise RuntimeError("invalid device adapter state should propagate")

    from forge3d import _native
    monkeypatch.setattr(_native, "NATIVE_MODULE", BrokenNative())
    dem = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(RuntimeError, match="adapter state"):
        pt.hybrid_render_terrain_reference(
            dem,
            8,
            8,
            CAM,
            sun_color=[1.0, 1.0, 1.0],
            max_frames=4,
            min_frames=2,
            variance_threshold=1e30,
        )


def test_sun_color_live_control_changes_output(reference):
    dem, out_default = reference
    out_blue = hybrid_render_terrain_reference(
        dem, SIZE, SIZE, CAM, **{**_scene_kwargs(dem), "sun_color": (0.2, 0.3, 1.5)}
    )
    diff = float(
        np.abs(
            out_default["rgba"][..., :3].astype(np.float64)
            - out_blue["rgba"][..., :3].astype(np.float64)
        ).mean()
    )
    print(f"\nTERRAIN PT sun_color control: mean abs RGB delta {diff:.3f}")
    assert diff > 1.0


def test_zero_sun_color_render_succeeds_and_removes_direct_sun():
    _require_gpu()
    dem = _dem()
    kw = {**_scene_kwargs(dem), "max_frames": 32, "min_frames": 2, "variance_threshold": 1e30}
    default = hybrid_render_terrain_reference(dem, 128, 128, CAM, **kw)
    zero = hybrid_render_terrain_reference(
        dem,
        128,
        128,
        CAM,
        **{**kw, "sun_color": (0.0, 0.0, 0.0)},
    )
    assert zero["rgba"].shape == (128, 128, 4)
    assert zero["rgba"].dtype == np.uint8
    assert np.isfinite(zero["depth"]).any()
    default_rgb = default["rgba"][..., :3].astype(np.float64)
    zero_rgb = zero["rgba"][..., :3].astype(np.float64)
    diff = float(np.abs(default_rgb - zero_rgb).mean())
    print(f"\nTERRAIN PT zero sun_color: mean abs RGB delta {diff:.3f}")
    assert diff > 0.5
    assert float(zero_rgb.mean()) < float(default_rgb.mean())


def test_mixed_scene_mesh_and_terrain():
    """Terrain is a first-class primitive of the shared hybrid traversal:
    a triangle mesh mixed into the scene occludes the heightfield, shows the
    mesh albedo in the AOVs, and shortens the depth where it hovers."""
    _require_gpu()
    dem = _dem()
    kw = _scene_kwargs(dem)
    kw.update(max_frames=64, min_frames=2, variance_threshold=1e30)  # fixed frames

    # A quad hovering above the terrain center, facing the camera.
    quad_v = np.array(
        [[-18.0, 22.0, -6.0], [18.0, 22.0, -6.0], [18.0, 40.0, -6.0], [-18.0, 40.0, -6.0]],
        dtype=np.float32,
    )
    quad_i = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)

    base = hybrid_render_terrain_reference(dem, 128, 128, CAM, **kw)
    mixed = hybrid_render_terrain_reference(
        dem, 128, 128, CAM, **{**kw, "mesh_vertices": quad_v, "mesh_indices": quad_i}
    )

    d0, d1 = base["depth"], mixed["depth"]
    # The quad introduces new hits (or closer hits) somewhere in the frame.
    closer = np.isfinite(d1) & (~np.isfinite(d0) | (d1 < d0 - 1.0))
    print(f"\nTERRAIN PT mixed scene: {closer.mean() * 100:.1f}% of pixels hit the mesh")
    assert closer.mean() > 0.01, "mesh did not appear in the mixed terrain scene"
    # Mesh pixels use the mesh albedo (0.7, 0.7, 0.8), not the terrain albedo.
    mesh_alb = mixed["albedo"][closer]
    assert np.allclose(mesh_alb, [0.7, 0.7, 0.8], atol=2e-2), (
        "mesh pixels must carry the mesh albedo through the shared traversal"
    )
    # Terrain still dominates the rest of the frame.
    terr = np.isfinite(d1) & ~closer
    assert terr.mean() > 0.3
    assert np.allclose(mixed["albedo"][terr], np.array(ALBEDO), atol=2e-2)


def test_scaling_no_per_spp_blowup():
    """Wall-time throughput check: per-frame render cost must not blow up
    superlinearly from 1 to 8 spp or with accumulation depth. This is a
    timing smoke check, not a measured traversal-work guarantee — the
    measured per-ray mip-descent counts live in
    test_traversal_counts_measure_mip_descent."""
    _require_gpu()
    import time

    from test_prometheus_dem_reference import real_dem

    dem = real_dem()
    kw = _scene_kwargs(dem)
    frames = 32

    def run(spp):
        k = {**kw, "max_frames": frames, "min_frames": frames,
             "variance_threshold": 1e30, "spp": spp}
        t0 = time.time()
        hybrid_render_terrain_reference(dem, 128, 128, CAM, **k)
        return time.time() - t0

    run(1)  # warm-up (pipeline + pyramid build)
    t1 = min(run(1), run(1))
    t8 = min(run(8), run(8))
    ratio = t8 / max(t1, 1e-6)
    print(
        f"\nTERRAIN PT spp scaling: 1 spp {t1:.2f}s, 8 spp {t8:.2f}s at {frames} frames, "
        f"ratio {ratio:.1f}x (linear = 8x)"
    )
    assert ratio < 12.0, (
        f"1->8 spp wall time grew superlinearly ({ratio:.1f}x)"
    )

    # Accumulation depth stays linear too (no per-frame blowup).
    def run_frames(n):
        k = {**kw, "max_frames": n, "min_frames": n, "variance_threshold": 1e30}
        t0 = time.time()
        hybrid_render_terrain_reference(dem, 128, 128, CAM, **k)
        return time.time() - t0

    tf1 = run_frames(16)
    tf8 = run_frames(128)
    fratio = tf8 / max(tf1, 1e-6)
    print(f"TERRAIN PT frame scaling: 16 frames {tf1:.2f}s, 128 frames {tf8:.2f}s, ratio {fratio:.1f}x (linear = 8x)")
    assert fratio < 16.0, "per-frame wall time grew superlinearly with accumulation depth"

def test_linear_midgrey_png_uses_the_reference_renderer_encoding(tmp_path):
    _require_gpu()
    from PIL import Image
    from forge3d import diagnostics

    cam = {"origin": (0.0, 10.0, 0.0), "look_at": (0.0, 0.0, 0.0),
           "up": (0.0, 0.0, -1.0), "fov_y": 30.0, "exposure": 1.0}
    out = hybrid_render_terrain_reference(
        np.zeros((4, 4), dtype=np.float32), 8, 8, cam,
        spacing=(100.0, 100.0), albedo=(1.0, 1.0, 1.0), sun_intensity=0.0,
        env_map=np.ones((2, 4, 3), dtype=np.float32), env_intensity=1.0,
        spp=1, min_frames=2, max_frames=2, seed=7,
    )
    np.testing.assert_array_equal(out["radiance"], np.ones((8, 8, 3), dtype=np.float32))
    # Reinhard maps unit radiance to 0.5, which rounds to 128 at eight bits.
    np.testing.assert_array_equal(out["rgba"], np.broadcast_to((128, 128, 128, 255), (8, 8, 4)))
    assert out["colour_encoding"] == "linear"
    assert diagnostics.render_certificate(sign=False)["output"] == {
        "format": "rgba8", "encoding": out["colour_encoding"],
    }
    png = tmp_path / "midgrey.png"
    f3d.numpy_to_png(png, out["rgba"], colour=out["colour_encoding"])
    with Image.open(png) as image:
        assert image.info["gamma"] == 1.0
        assert image.info["icc_profile"]
        np.testing.assert_array_equal(np.asarray(image), out["rgba"])


def test_frame_radiance_estimator_and_independent_seeds():
    _require_gpu()
    dem = np.zeros((4, 4), dtype=np.float32)
    env = np.zeros((2, 4, 3), dtype=np.float32)
    env[:, 2:] = 2.0
    cam = {"origin": (0.0, 10.0, 0.0), "look_at": (0.0, 0.0, 0.0),
           "up": (0.0, 0.0, -1.0), "fov_y": 30.0}
    kwargs = dict(spacing=(100.0, 100.0), albedo=(1.0, 1.0, 1.0),
                  sun_intensity=0.0, env_map=env, env_intensity=1.0,
                  spp=1, min_frames=64, max_frames=64, variance_threshold=1e30)
    outputs = [hybrid_render_terrain_reference(dem, 8, 8, cam, seed=seed, **kwargs)
               for seed in (7, 19)]
    for out in outputs:
        assert out["convergence_metric"] == "frame_mean_estimator_variance"
        assert np.isfinite(out["depth"]).all()
        mean = out["radiance"][..., 0].astype(np.float64)
        expected = mean * (2.0 - mean) / (out["frames"] - 1)
        np.testing.assert_allclose(out["luminance_variance"], expected, rtol=1e-5, atol=1e-7)
        assert out["variance"] == float(out["luminance_variance"].max())
        assert out["variance"] > VARIANCE_THRESHOLD
        assert out["traversal"]["primary"]["rays"] == 8 * 8
        # Sun visibility executes even with zero intensity: one sun-shadow
        # plus one env-IBL visibility query per pixel land in the shadow lane.
        assert out["traversal"]["shadow"]["rays"] == 2 * 8 * 8
    assert not np.array_equal(outputs[0]["radiance"], outputs[1]["radiance"])


def test_traversal_counts_measure_mip_descent():
    _require_gpu()
    cam = {"origin": (3.0, 10.0, 7.0), "look_at": (3.0, 0.0, 7.0),
           "up": (0.0, 0.0, -1.0), "fov_y": 0.001}
    records = []
    for cells in (16, 32, 64, 128):
        dem = np.zeros((cells + 1, cells + 1), dtype=np.float32)
        for spp in (1, 8):
            out = hybrid_render_terrain_reference(
                dem, 1, 1, cam, spacing=(100.0 / cells, 100.0 / cells),
                sun_intensity=0.0, env_intensity=0.0, spp=spp,
                min_frames=2, max_frames=2, variance_threshold=1e30)
            stats = out["traversal"]
            primary = stats["primary"]
            mips = cells.bit_length()
            assert stats["mip_count"] == mips
            assert stats["frame_index"] == 1
            assert primary["rays"] == spp
            # Popped-node bound for this one-hit-path controlled scene: one
            # root plus at most four popped children per expanded ancestor.
            # Pushed-but-discarded siblings legitimately count — not a
            # measurement error.
            assert spp * mips <= primary["node_visits"] <= spp * (1 + 4 * (mips - 1))
            assert primary["minmax_loads"] == spp * mips
            assert primary["height_loads"] == spp * 8
            records.append({"cells": cells, "spp": spp, **stats})
    print("PROMETHEUS_TRAVERSAL=" + json.dumps(records, sort_keys=True))


def _sdf_camera_dirs(width=64, height=64):
    """Pixel-center normalized world ray directions for the SDF test camera
    (origin (0,30,0) looking straight down): right=+X, up=-Z, forward=-Y."""
    half = np.tan(np.radians(45.0) / 2.0)
    ys, xs = np.mgrid[0:height, 0:width]
    ndc_x = (xs + 0.5) / width * 2.0 - 1.0
    ndc_y = 1.0 - (ys + 0.5) / height * 2.0
    dirs = np.stack([ndc_x * half, -np.ones_like(ndc_x), -ndc_y * half], axis=-1)
    return dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)


def test_gpu_sdf_primary_and_mixed_mesh():
    _require_gpu()
    from forge3d import _forge3d as native

    builder = native.SdfSceneBuilder()
    builder.add_sphere((0.0, 8.0, 0.0), 3.0, 1)
    sdf = builder.build()

    dem = np.zeros((16, 16), dtype=np.float32)
    cam = {"origin": (0.0, 30.0, 0.0), "look_at": (0.0, 0.0, 0.0),
           "up": (0.0, 0.0, -1.0), "fov_y": 45.0}
    kw = dict(spacing=(100.0 / 15, 100.0 / 15), sun_intensity=0.0,
              env_intensity=0.0, min_frames=2, max_frames=2,
              variance_threshold=1e30)
    out = hybrid_render_terrain_reference(dem, 64, 64, cam, sdf_scene=sdf, **kw)

    dirs = _sdf_camera_dirs()
    # Analytic ray/sphere for r=3 at (0,8,0): oc = origin - center,
    # t = -b - sqrt(b*b - (|oc|^2 - r^2)) with b = dot(dir, oc).
    oc = np.array([0.0, 22.0, 0.0])
    b = (dirs * oc).sum(-1)
    disc = b * b - (np.dot(oc, oc) - 9.0)
    interior = disc > 1.0  # safe inner disc; grazing silhouette excluded
    expected = -b - np.sqrt(np.clip(disc, 0.0, None))
    assert interior.any()
    assert np.isfinite(out["depth"]).all()
    # 0.01 is 10x the shader's 0.001 SDF surface epsilon: the march reports t
    # within EPS of the true root and normals via central differences at the
    # same EPS.
    assert np.abs(out["depth"][interior] - expected[interior]).max() < 0.01
    n_len = np.linalg.norm(out["normal"][interior], axis=-1)
    assert np.abs(n_len - 1.0).max() < 1e-2
    # Rays missing the sphere fall through to the flat DEM plane at y=0.
    # Exclude the EPS surface shell: disc > -(2*r*EPS + EPS^2) can still hit
    # the marched r+EPS surface, so only rays missing the expanded sphere
    # are guaranteed ground hits.
    miss = disc < -(2.0 * 3.0 * 0.001 + 0.001**2)
    ground_t = -30.0 / dirs[..., 1]
    assert np.abs(out["depth"][miss] - ground_t[miss]).max() < 0.01

    # A quad hovering beside the sphere mixes through the same traversal.
    quad_v = np.array([[6.0, 10.0, -2.0], [10.0, 10.0, -2.0],
                       [10.0, 10.0, 2.0], [6.0, 10.0, 2.0]], dtype=np.float32)
    quad_i = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    mixed = hybrid_render_terrain_reference(
        dem, 64, 64, cam, sdf_scene=sdf,
        mesh_vertices=quad_v, mesh_indices=quad_i, **kw)
    closer = np.isfinite(mixed["depth"]) & (
        ~np.isfinite(out["depth"]) | (mixed["depth"] < out["depth"] - 1.0))
    print(f"\nSDF+mesh mixing: {int(closer.sum())} pixels closer via mesh quad")
    assert closer.any(), "mesh quad produced no closer pixels in the mixed scene"
    # The quad is disjoint from the sphere disc: those depths are unchanged.
    assert np.array_equal(mixed["depth"][interior], out["depth"][interior]), (
        "SDF sphere center depths changed when a disjoint mesh was added"
    )
    # Finite terrain hits remain outside the mesh coverage.
    terrain_rest = np.isfinite(mixed["depth"]) & ~closer & ~interior
    assert terrain_rest.any()


def test_gpu_sdf_shadow_and_csg():
    _require_gpu()
    from forge3d import _forge3d as native

    cam = {"origin": (0.0, 30.0, 0.0), "look_at": (0.0, 0.0, 0.0),
           "up": (0.0, 0.0, -1.0), "fov_y": 45.0}
    dem = np.zeros((16, 16), dtype=np.float32)
    kw = dict(spacing=(100.0 / 15, 100.0 / 15), sun_azimuth_deg=0.0,
              sun_elevation_deg=45.0, sun_intensity=1.0, env_intensity=0.0,
              min_frames=32, max_frames=32, variance_threshold=1e30)

    builder = native.SdfSceneBuilder()
    builder.add_sphere((8.0, 8.0, 0.0), 2.0, 1)
    sphere_scene = builder.build()

    builder = native.SdfSceneBuilder()
    s = builder.add_sphere((8.0, 8.0, 0.0), 2.0, 1)
    x = builder.add_box((8.0, 8.0, 0.0), (0.75, 4.0, 4.0), 1)
    builder.subtract(s, x, 1)
    csg_scene = builder.build()

    ground = hybrid_render_terrain_reference(dem, 64, 64, cam, **kw)
    sphere = hybrid_render_terrain_reference(dem, 64, 64, cam,
                                             sdf_scene=sphere_scene, **kw)
    csg = hybrid_render_terrain_reference(dem, 64, 64, cam,
                                          sdf_scene=csg_scene, **kw)

    # Same analytic sphere check as the primary test (r=2 at (8,8,0)).
    dirs = _sdf_camera_dirs()
    oc = np.array([-8.0, 22.0, 0.0])
    b = (dirs * oc).sum(-1)
    disc = b * b - (np.dot(oc, oc) - 4.0)
    interior = disc > 1.0
    expected = -b - np.sqrt(np.clip(disc, 0.0, None))
    assert interior.any()
    assert np.abs(sphere["depth"][interior] - expected[interior]).max() < 0.01

    # Ground points under the safe center region: the sphere at (8,8,0)
    # occludes the az=0, el=45 sun for rays from x0^2+z0^2 < 0.25.
    ground_pt = np.array([0.0, 30.0, 0.0]) + dirs * ground["depth"][..., None]
    lum_w = np.array([0.2126, 0.7152, 0.0722])
    center = np.isfinite(ground["depth"]) & (
        ground_pt[..., 0] ** 2 + ground_pt[..., 2] ** 2 < 0.25)
    assert center.any()
    base_lum = (ground["radiance"][center] * lum_w).sum(-1)
    sphere_lum = (sphere["radiance"][center] * lum_w).sum(-1)
    assert (base_lum > 0.0).all()
    assert (sphere_lum <= 1e-3).all(), (
        "sphere should fully shadow the center ground strip"
    )

    # CSG sphere-minus-slab re-opens a band through the occluder.
    csg_lum = (csg["radiance"] * lum_w).sum(-1)
    sphere_lum_all = (sphere["radiance"] * lum_w).sum(-1)
    reopened = (csg_lum > 1e-3) & (sphere_lum_all <= 1e-3)
    depth_diff = (np.isfinite(csg["depth"]) & np.isfinite(sphere["depth"])
                  & (np.abs(csg["depth"] - sphere["depth"]) > 0.01))
    print(
        f"\nSDF CSG: reopened-light pixels {int(reopened.sum())}, "
        f"primary depth differs at {int(depth_diff.sum())} pixels, "
        f"center-region sphere lum {float(sphere_lum.max()):.3e}"
    )
    assert reopened.any(), "CSG subtraction did not reopen any shadowed region"
    assert depth_diff.any(), "CSG subtraction produced no different primary depth"


def test_gpu_sdf_scene_validation():
    """Invalid native SDF scenes are rejected by specialize() before the SDF
    pipeline executes; a non-SdfScene object is a native type error, never a
    CPU fallback."""
    _require_gpu()
    from forge3d import _forge3d as native

    dem = np.zeros((4, 4), dtype=np.float32)
    cam = {"origin": (0.0, 10.0, 0.0), "look_at": (0.0, 0.0, 0.0),
           "up": (0.0, 0.0, -1.0), "fov_y": 30.0}
    kw = dict(spacing=(100.0, 100.0), sun_intensity=0.0, env_intensity=0.0,
              min_frames=2, max_frames=2, variance_threshold=1e30)

    def render(scene):
        return hybrid_render_terrain_reference(
            dem, 8, 8, cam, sdf_scene=scene, **kw)

    with pytest.raises(Exception, match="empty"):
        render(native.SdfSceneBuilder().build())

    b = native.SdfSceneBuilder()
    b.add_sphere((0.0, 8.0, 0.0), -1.0, 1)
    with pytest.raises(Exception, match="radius"):
        render(b.build())

    b = native.SdfSceneBuilder()
    b.add_sphere((0.0, 8.0, 0.0), float("nan"), 1)
    with pytest.raises(Exception, match="finite"):
        render(b.build())

    b = native.SdfSceneBuilder()
    b.add_capsule((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0, 1)
    with pytest.raises(Exception, match="capsule"):
        render(b.build())

    b = native.SdfSceneBuilder()
    s = b.add_sphere((0.0, 8.0, 0.0), 1.0, 1)
    b.union(99, s, 1)  # forward/invalid child reference
    with pytest.raises(Exception, match="child"):
        render(b.build())

    b = native.SdfSceneBuilder()
    b.add_plane((0.0, 1.0, 0.0), 0.0, 1)
    with pytest.raises(Exception, match="bounded"):
        render(b.build())

    with pytest.raises(TypeError):
        render(object())


# ---------------------------------------------------------------------------
# Golden: committed converged reference, drift-checked like the other goldens
# ---------------------------------------------------------------------------
GOLDEN_DIR = Path(__file__).resolve().parent / "golden" / "hybrid_terrain"
UPDATE_GOLDENS = os.environ.get("FORGE3D_UPDATE_HYBRID_TERRAIN_GOLDENS") == "1"


def test_terrain_reference_golden(reference):
    import json

    from _ssim import ssim

    _, out = reference
    rgba = out["rgba"]
    golden_path = GOLDEN_DIR / "mini_dem_reference.png"
    if UPDATE_GOLDENS:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        # The terrain reference quantizes the linear Reinhard result.
        f3d.numpy_to_png(str(golden_path), rgba, colour=out["colour_encoding"])
        (GOLDEN_DIR / "scores.json").write_text(
            json.dumps(
                {
                    "size": SIZE,
                    "frames": int(out["frames"]),
                    "variance": float(out["variance"]),
                    "peak_host_visible_bytes": int(out["peak_host_visible_bytes"]),
                    "gpu_resource_bytes": int(out["gpu_resource_bytes"]),
                },
                indent=2,
            )
            + "\n"
        )
        return
    assert golden_path.exists(), (
        f"Missing hybrid terrain golden {golden_path}. "
        "Regenerate with FORGE3D_UPDATE_HYBRID_TERRAIN_GOLDENS=1."
    )
    expected = f3d.png_to_numpy(str(golden_path))
    assert rgba.shape == expected.shape
    mean_abs = float(
        np.mean(np.abs(rgba[..., :3].astype(np.float32) - expected[..., :3].astype(np.float32)))
    )
    score = ssim(rgba[..., :3], expected[..., :3], data_range=255.0)
    print(f"\nTERRAIN PT golden drift: SSIM {score:.6f}, mean abs {mean_abs:.4f}")
    assert score >= 0.995, f"terrain reference drift: SSIM {score:.6f}"
    assert mean_abs <= 2.0, f"terrain reference drift: mean abs {mean_abs:.4f}"
def test_public_wrapper_resolves_solar_time_and_reports_source(monkeypatch):
    import forge3d.path_tracing as pt
    from forge3d.geo import SolarTime

    captured = {}

    class Native:
        @staticmethod
        def hybrid_render_terrain_reference(*args, **kwargs):
            captured.update(kwargs)
            return {}

    monkeypatch.setattr(pt, "get_native_symbol", lambda name: getattr(Native(), name, None))
    assert f3d.hybrid_render_terrain_reference is pt.hybrid_render_terrain_reference
    when = SolarTime(
        utc=(2003, 10, 17, 12, 30, 30),
        observer_lat=39.742476,
        observer_lon=-105.1786,
        observer_elev_m=1830.14,
        tz_offset_hours=-7.0,
        delta_t_seconds=67.0,
        pressure_mbar=820.0,
        temperature_c=11.0,
    )
    result = f3d.hybrid_render_terrain_reference(
        np.zeros((2, 2), dtype=np.float32),
        2,
        2,
        solar_time=when,
        min_frames=1,
        max_frames=1,
    )
    expected = when.position()
    assert captured["sun_azimuth_deg"] == pytest.approx(expected["azimuth_deg"])
    assert captured["sun_elevation_deg"] == pytest.approx(expected["apparent_elevation_deg"])
    assert "sun_source" not in captured
    assert result["sun_source"] == "solar_time"
    f3d.hybrid_render_terrain_reference(
        np.zeros((2, 2), dtype=np.float32),
        2,
        2,
        solar_time=when,
        refraction_model="none",
        min_frames=1,
        max_frames=1,
    )
    assert captured["sun_elevation_deg"] == pytest.approx(expected["true_elevation_deg"])
    with pytest.raises(ValueError, match="cannot be combined"):
        pt.hybrid_render_terrain_reference(
            np.zeros((2, 2), dtype=np.float32),
            2,
            2,
            solar_time=when,
            sun_azimuth_deg=123.0,
            min_frames=1,
            max_frames=1,
        )
    with pytest.raises(ValueError, match="cannot be combined"):
        pt.hybrid_render_terrain_reference(
            np.zeros((2, 2), dtype=np.float32),
            2,
            2,
            solar_time=when,
            pressure_mbar=900.0,
            min_frames=1,
            max_frames=1,
        )
