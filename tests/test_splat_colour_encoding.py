# tests/test_splat_colour_encoding.py
# SPLAT-FUSED splat colour encoding (CAND-UE59-SPLAT-COLOUR-ENCODING): the
# display-referred 3DGS SH colour is decoded before lighting
# (splat_color="albedo") or shown as captured through the inverse of the
# fused display transform (splat_color="captured"). "albedo" is the default
# (owner-approved 2026-12-11); "legacy" keeps the undecoded behaviour.
# CPU sections always run; GPU sections follow the recipe-golden skip
# convention (skip when no adapter, hard-fail on regression).
# RELEVANT FILES: python/forge3d/splat.py, src/splat/fusion.rs,
#                 src/shaders/fusion/unified_occlusion.wgsl, docs/splat-fused.md

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from forge3d import splat

from _splat_fusion import gpu_available

pytestmark = pytest.mark.skipif(
    not splat.splat_fusion_available(),
    reason="wheel built without the splat-fusion feature",
)

SH_C0 = 0.28209479177387814
#: sRGB bytes of the test surface (a saturated orange: three distinct levels).
SRGB_BYTES = np.array([200, 120, 40], np.uint8)


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.maximum(np.asarray(c, np.float64), 0.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def sh0_for(display: np.ndarray) -> np.ndarray:
    """DC coefficients whose 3DGS colour 0.5 + C0 * dc equals `display`."""
    return ((np.asarray(display, np.float64) - 0.5) / SH_C0).astype(np.float32)


def flat_splat(normal_axis: int, display: np.ndarray, extent: float = 40.0) -> "splat.GaussianSplatCloud":
    """One large opaque splat at the origin, thin along `normal_axis`."""
    scales = np.full((1, 3), extent, np.float32)
    scales[0, normal_axis] = 0.01
    return splat.GaussianSplatCloud.from_arrays(
        np.zeros((1, 3), np.float32),
        scales,
        np.array([[1.0, 0.0, 0.0, 0.0]], np.float32),
        np.ones(1, np.float32),
        sh0_for(display)[None, :],
    )


#: Looking straight down at the y = 0 plane (up vector along -z).
TOP_CAMERA = splat.FusedCamera(
    origin=(0.0, 6.0, 0.0), look_at=(0.0, 0.0, 0.0), up=(0.0, 0.0, -1.0), fov_y_deg=30.0
)
#: Overhead sun, analytic sky; kappa large so a camera ray never passes
#: through the opaque splat (the stochastic acceptance is 1 - T).
LIT = dict(
    sun_azimuth_deg=0.0,
    sun_elevation_deg=90.0,
    sun_intensity=2.5,
    sky_intensity=0.35,
    kappa=40.0,
    samples=16,
    width=48,
    height=48,
    seed=3,
    return_aovs=True,
)


def centre(a: np.ndarray, half: int = 8) -> np.ndarray:
    h, w = a.shape[:2]
    return a[h // 2 - half : h // 2 + half, w // 2 - half : w // 2 + half]


# ---------------------------------------------------------------------------
# CPU: argument contract and the per-cloud appearance knobs
# ---------------------------------------------------------------------------


def test_splat_color_arguments_are_validated():
    flat = np.zeros((4, 4), np.float32)
    camera = TOP_CAMERA
    with pytest.raises(ValueError, match="splat_color must be one of"):
        splat.render_fused(terrain=flat, camera=camera, splat_color="linear")
    for bad in (-0.1, 1.5, math.nan, math.inf):
        with pytest.raises(ValueError, match="splat_captured_strength must be in"):
            splat.render_fused(
                terrain=flat, camera=camera, splat_color="captured", splat_captured_strength=bad
            )
    with pytest.raises(ValueError, match="only applies to splat_color='captured'"):
        splat.render_fused(terrain=flat, camera=camera, splat_color="albedo", splat_captured_strength=0.5)
    views = [splat.FusedView(camera=camera)]
    with pytest.raises(ValueError, match="splat_color must be one of"):
        splat.render_fused_sequence(terrain=flat, views=views, splat_color="srgb")
    assert splat.SPLAT_COLOR_MODES == ("legacy", "albedo", "captured")


def test_with_appearance_scales_opacity_and_extent():
    rng = np.random.default_rng(11)
    n = 32
    cloud = splat.GaussianSplatCloud.from_arrays(
        rng.uniform(-2, 2, (n, 3)).astype(np.float32),
        rng.uniform(0.1, 0.5, (n, 3)).astype(np.float32),
        rng.normal(size=(n, 4)).astype(np.float32),
        rng.uniform(0.2, 0.9, n).astype(np.float32),
        rng.normal(size=(n, 3)).astype(np.float32),
    )
    scaled = cloud.with_appearance(opacity_scale=0.5, point_scale=1.5)
    np.testing.assert_array_equal(scaled.positions, cloud.positions)
    # from_arrays renormalises quaternions; the copy renormalises them again.
    np.testing.assert_allclose(scaled.rotations, cloud.rotations, atol=1e-6)
    np.testing.assert_array_equal(scaled.sh0, cloud.sh0)
    np.testing.assert_allclose(scaled.scales, cloud.scales * 1.5, rtol=1e-6)
    np.testing.assert_allclose(scaled.opacities, cloud.opacities * 0.5, rtol=1e-6)
    np.testing.assert_allclose(
        scaled.inverse_covariance, cloud.inverse_covariance / 1.5**2, rtol=1e-4, atol=1e-6
    )
    # Opacity saturates; the source cloud is untouched.
    assert float(cloud.with_appearance(opacity_scale=100.0).opacities.max()) == 1.0
    assert float(cloud.opacities.max()) < 1.0
    with pytest.raises(ValueError, match="opacity_scale"):
        cloud.with_appearance(opacity_scale=-1.0)
    with pytest.raises(ValueError, match="point_scale"):
        cloud.with_appearance(point_scale=0.0)


# ---------------------------------------------------------------------------
# GPU acceptance
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gpu():
    if not gpu_available():
        pytest.skip("no usable GPU adapter for the fused render")


def test_albedo_mode_lights_the_decoded_colour(gpu):
    """Acceptance 1a: a splat of known sRGB DC renders, under a fixed light,
    to the radiance of a surface lit with its decoded linear albedo."""
    display = SRGB_BYTES / 255.0
    linear = srgb_to_linear(display)
    cloud = flat_splat(1, display)
    lit = splat.render_fused(splats=cloud, camera=TOP_CAMERA, splat_color="albedo", **LIT)
    assert (centre(lit.hit_kind) == splat.HIT_SPLAT).all()
    np.testing.assert_allclose(centre(lit.albedo), np.broadcast_to(linear, (16, 16, 3)), atol=2e-3)

    # The prediction: flat terrain at the same height, lit by the same sun
    # and sky, whose (linear) albedo is the decoded splat colour.
    terrain = splat.FusedTerrain(
        heights=np.zeros((9, 9), np.float32), spacing=(10.0, 10.0), albedo=tuple(linear)
    )
    predicted = splat.render_fused(terrain=terrain, camera=TOP_CAMERA, **LIT)
    assert (centre(predicted.hit_kind) == splat.HIT_TERRAIN).all()
    got = centre(lit.radiance).reshape(-1, 3).mean(axis=0)
    want = centre(predicted.radiance).reshape(-1, 3).mean(axis=0)
    print(f"\nalbedo-mode splat radiance {got}, decoded-albedo terrain {want}")
    np.testing.assert_allclose(got, want, rtol=0.02)

    # Shading is linear in albedo, so the undecoded legacy render is brighter
    # by exactly display / linear (2.3x for 0.5, 6x for 0.2).
    legacy = splat.render_fused(splats=cloud, camera=TOP_CAMERA, splat_color="legacy", **LIT)
    np.testing.assert_allclose(centre(legacy.albedo), np.broadcast_to(display, (16, 16, 3)), atol=2e-3)
    ratio = centre(legacy.radiance).reshape(-1, 3).mean(axis=0) / got
    np.testing.assert_allclose(ratio, display / linear, rtol=0.01)


def test_splat_and_lidar_agree_for_the_same_srgb_colour(gpu):
    """Acceptance 1b: the LiDAR path (host sRGB decode) and the splat path
    (kernel sRGB decode) give the same albedo for the same sRGB input."""
    display = SRGB_BYTES / 255.0
    splat_render = splat.render_fused(
        splats=flat_splat(1, display), camera=TOP_CAMERA, splat_color="albedo", **LIT
    )
    xs = np.arange(-3.0, 3.0001, 0.1, dtype=np.float32)
    gx, gz = np.meshgrid(xs, xs)
    positions = np.stack([gx, np.zeros_like(gx), gz], axis=-1).reshape(-1, 3)
    colors = np.tile(SRGB_BYTES[None, :], (positions.shape[0], 1))
    lidar_render = splat.render_fused(
        point_positions=positions,
        point_colors=colors,
        lidar_radius=0.15,
        camera=TOP_CAMERA,
        **LIT,
    )
    assert (centre(lidar_render.hit_kind) == splat.HIT_LIDAR).all()
    lidar_albedo = centre(lidar_render.albedo).reshape(-1, 3).mean(axis=0)
    splat_albedo = centre(splat_render.albedo).reshape(-1, 3).mean(axis=0)
    print(f"\nLiDAR albedo {lidar_albedo}, splat albedo {splat_albedo}")
    np.testing.assert_allclose(splat_albedo, lidar_albedo, atol=2e-3)
    np.testing.assert_allclose(lidar_albedo, srgb_to_linear(display), atol=2e-3)
    # Both are flat, up-facing, unshadowed: the lit radiance agrees too.
    np.testing.assert_allclose(
        centre(splat_render.radiance).reshape(-1, 3).mean(axis=0),
        centre(lidar_render.radiance).reshape(-1, 3).mean(axis=0),
        rtol=5e-3,
    )


#: Near-black sRGB bytes: where a linear fixed-point colour pack loses most.
DARK_BYTES = np.array([1, 2, 3], np.uint8)
#: Fixed overhead sun, sky off: the radiance is the sun term alone.
SUN_ONLY = {**LIT, "sky_intensity": 0.0}


def lidar_plane(srgb: np.ndarray, **kwargs):
    xs = np.arange(-3.0, 3.0001, 0.1, dtype=np.float32)
    gx, gz = np.meshgrid(xs, xs)
    positions = np.stack([gx, np.zeros_like(gx), gz], axis=-1).reshape(-1, 3)
    return splat.render_fused(
        point_positions=positions,
        point_colors=np.tile(srgb[None, :], (positions.shape[0], 1)),
        lidar_radius=0.15,
        camera=TOP_CAMERA,
        **kwargs,
    )


@pytest.mark.parametrize("srgb", [DARK_BYTES, SRGB_BYTES], ids=["near_black", "orange"])
def test_splat_and_lidar_radiance_agree_under_a_fixed_sun(gpu, srgb):
    """Acceptance 1b near black: both paths carry the same sRGB value to the
    same linear albedo, so under the sun alone their radiance agrees to well
    under 1 % even for bytes 1-3 (a linear 16-bit pack was off by 20 %)."""
    splat_render = splat.render_fused(
        splats=flat_splat(1, srgb / 255.0), camera=TOP_CAMERA, **SUN_ONLY
    )
    lidar_render = lidar_plane(srgb, **SUN_ONLY)
    assert (centre(splat_render.hit_kind) == splat.HIT_SPLAT).all()
    assert (centre(lidar_render.hit_kind) == splat.HIT_LIDAR).all()
    s = centre(splat_render.radiance).reshape(-1, 3).mean(axis=0)
    l = centre(lidar_render.radiance).reshape(-1, 3).mean(axis=0)
    print(f"\n{srgb.tolist()}: splat {s}, LiDAR {l}, ratio {s / l}")
    np.testing.assert_allclose(s, l, rtol=5e-3)
    np.testing.assert_allclose(
        centre(splat_render.albedo).reshape(-1, 3).mean(axis=0),
        srgb_to_linear(srgb / 255.0),
        rtol=5e-3,
    )


def test_near_black_splat_matches_the_decoded_prediction(gpu):
    linear = srgb_to_linear(DARK_BYTES / 255.0)
    lit = splat.render_fused(splats=flat_splat(1, DARK_BYTES / 255.0), camera=TOP_CAMERA, **SUN_ONLY)
    terrain = splat.FusedTerrain(
        heights=np.zeros((9, 9), np.float32), spacing=(10.0, 10.0), albedo=tuple(linear)
    )
    predicted = splat.render_fused(terrain=terrain, camera=TOP_CAMERA, **SUN_ONLY)
    np.testing.assert_allclose(
        centre(lit.radiance).reshape(-1, 3).mean(axis=0),
        centre(predicted.radiance).reshape(-1, 3).mean(axis=0),
        rtol=5e-3,
    )


#: Every BRDF render_fused accepts (src/py_functions/splat.rs brdf_index).
BRDFS = [
    "lambert",
    "phong",
    "blinn_phong",
    "oren_nayar",
    "cook_torrance_ggx",
    "cook_torrance_beckmann",
    "disney_principled",
    "ashikhmin_shirley",
    "ward",
    "toon",
    "minnaert",
]

#: A camera-facing splat: the splat lies in the xy plane, the camera on +z.
FRONT_CAMERA = splat.FusedCamera(origin=(0.0, 0.0, 6.0), look_at=(0.0, 0.0, 0.0), fov_y_deg=30.0)


@pytest.mark.parametrize(
    "exposure, brdf",
    [(e, "lambert") for e in (0.5, 1.0, 2.0)] + [(1.0, b) for b in BRDFS[1:]],
)
def test_captured_mode_reproduces_the_captured_srgb(gpu, exposure, brdf):
    """Acceptance 2: at strength 1 a camera-facing opaque splat reproduces
    its captured sRGB value after the display transform (tolerance: 1 level
    of 255, the 8-bit quantisation of the beauty)."""
    display = SRGB_BYTES / 255.0
    result = splat.render_fused(
        splats=flat_splat(2, display),
        camera=FRONT_CAMERA,
        splat_color="captured",
        exposure=exposure,
        brdf=brdf,
        roughness=0.3,
        metallic=0.5,
        sun_azimuth_deg=30.0,
        sun_elevation_deg=40.0,
        kappa=40.0,
        samples=8,
        width=48,
        height=48,
        seed=5,
        return_aovs=True,
    )
    assert (centre(result.hit_kind) == splat.HIT_SPLAT).all()
    rgb = centre(result.rgba)[..., :3].astype(int)
    error = np.abs(rgb - SRGB_BYTES.astype(int)).max()
    print(f"\ncaptured {brdf} exposure {exposure}: max byte error {error}")
    assert error <= 1, f"captured colour off by {error} levels"
    # Fully captured: nothing is lit, so the albedo and direct AOVs are zero.
    assert np.abs(centre(result.albedo)).max() == 0.0
    assert np.abs(centre(result.direct)).max() == 0.0


#: The exposures captured mode supports (CAPTURED_EXPOSURE_RANGE): the
#: emitter d / (1 - d) / exposure and its square stay finite f32 values.
CAPTURED_EXPOSURE_RANGE = (1e-11, 1e30)
#: Five colours from black to near-white, as (N, 3) sRGB bytes.
CAPTURED_COLOURS = np.array(
    [[0, 0, 0], [1, 2, 3], [200, 120, 40], [64, 128, 192], [254, 253, 255]], np.uint8
)


@pytest.mark.parametrize("exposure", [1e-11, 1e-6, 1e-3, 1e3, 1e6, 1e30])
def test_captured_mode_is_exact_across_its_exposure_range(gpu, exposure):
    """Acceptance 2 over the whole supported range. The splat is smaller
    than the frame, so edge pixels mix the emitter with the sky: their
    squared radiance enters the per-pixel variance, which must stay finite.
    """
    for srgb in CAPTURED_COLOURS:
        result = splat.render_fused(
            splats=flat_splat(2, srgb / 255.0, extent=0.3),
            camera=FRONT_CAMERA,
            splat_color="captured",
            exposure=exposure,
            kappa=40.0,
            samples=8,
            width=48,
            height=48,
            seed=5,
            return_aovs=True,
        )
        kinds = set(np.unique(result.hit_kind).tolist())
        assert {splat.HIT_SPLAT, splat.HIT_MISS} <= kinds, "the frame must show the splat edge"
        rgb = centre(result.rgba, half=4)[..., :3].astype(int)
        error = int(np.abs(rgb - srgb.astype(int)).max())
        assert error <= 1, f"{srgb.tolist()} at exposure {exposure:g}: off by {error} levels"
        assert np.isfinite(result.radiance).all()
        assert np.isfinite(result.stats["variance"])


def test_captured_sequence_views_are_exact_at_their_own_exposures(gpu):
    srgb = SRGB_BYTES
    views = [
        splat.FusedView(camera=FRONT_CAMERA, exposure=e, seed=5)
        for e in (CAPTURED_EXPOSURE_RANGE[0], 0.125, 8.0, CAPTURED_EXPOSURE_RANGE[1])
    ]
    for view, image in zip(
        views,
        splat.render_fused_sequence(
            splats=flat_splat(2, srgb / 255.0),
            views=views,
            splat_color="captured",
            kappa=40.0,
            samples=8,
            width=48,
            height=48,
        ),
    ):
        error = int(np.abs(centre(image)[..., :3].astype(int) - srgb.astype(int)).max())
        assert error <= 1, f"exposure {view.exposure:g}: off by {error} levels"


@pytest.mark.parametrize("exposure", [1e-21, 9e-12, 2e30, 3e38])
def test_captured_mode_rejects_exposures_f32_cannot_represent(exposure):
    """Outside the range the emitter overflows (its square, in the variance)
    or flushes to zero: captured mode refuses instead of rendering wrong."""
    flat = np.zeros((4, 4), np.float32)
    with pytest.raises(ValueError, match="captured.*exposure"):
        splat.render_fused(
            terrain=flat, camera=TOP_CAMERA, splat_color="captured", exposure=exposure
        )
    with pytest.raises(ValueError, match="captured.*exposure"):
        splat.render_fused_sequence(
            terrain=flat,
            views=[splat.FusedView(camera=TOP_CAMERA), splat.FusedView(camera=TOP_CAMERA, exposure=exposure)],
            splat_color="captured",
        )
    # Strength 0 emits nothing, and the other modes never divide by the
    # exposure: they keep accepting any positive exposure.
    for kwargs in (
        dict(splat_color="captured", splat_captured_strength=0.0),
        dict(splat_color="albedo"),
        dict(splat_color="legacy"),
    ):
        splat._captured_exposure_check(kwargs, [exposure])


@pytest.mark.parametrize("brdf", ["lambert", "cook_torrance_ggx", "phong"])
def test_captured_strength_blends_lit_and_captured(gpu, brdf):
    """The whole lit response (diffuse and specular) is weighted 1 - s."""
    display = SRGB_BYTES / 255.0
    cloud = flat_splat(1, display)
    shading = dict(brdf=brdf, roughness=0.3, metallic=0.5, **LIT)
    # A sun off-axis from the camera so a specular lobe is present but finite.
    shading.update(sun_azimuth_deg=30.0, sun_elevation_deg=70.0)
    albedo = splat.render_fused(splats=cloud, camera=TOP_CAMERA, splat_color="albedo", **shading)
    zero = splat.render_fused(
        splats=cloud, camera=TOP_CAMERA, splat_color="captured", splat_captured_strength=0.0,
        **shading,
    )
    # Strength 0 is the albedo mode, bit for bit.
    np.testing.assert_array_equal(zero.rgba, albedo.rgba)
    np.testing.assert_array_equal(zero.radiance, albedo.radiance)

    half = splat.render_fused(
        splats=cloud, camera=TOP_CAMERA, splat_color="captured", splat_captured_strength=0.5,
        **shading,
    )
    d = np.clip(display, 0.0, 0.999)
    emitted = d / (1.0 - d)  # exposure 1
    want = 0.5 * centre(albedo.radiance) + 0.5 * emitted
    np.testing.assert_allclose(centre(half.radiance), want, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(centre(half.albedo), 0.5 * centre(albedo.albedo), atol=2e-3)
    np.testing.assert_allclose(centre(half.direct), 0.5 * centre(albedo.direct), rtol=1e-3, atol=1e-5)


def test_albedo_is_the_default(gpu):
    cloud = flat_splat(1, SRGB_BYTES / 255.0)
    default = splat.render_fused(splats=cloud, camera=TOP_CAMERA, **LIT)
    albedo = splat.render_fused(splats=cloud, camera=TOP_CAMERA, splat_color="albedo", **LIT)
    np.testing.assert_array_equal(default.rgba, albedo.rgba)
    np.testing.assert_array_equal(default.radiance, albedo.radiance)
    views = [splat.FusedView(camera=TOP_CAMERA, sun_azimuth_deg=0.0, sun_elevation_deg=90.0, seed=3)]
    sequence = splat.render_fused_sequence(
        splats=cloud,
        views=views,
        kappa=40.0,
        samples=16,
        width=48,
        height=48,
        return_aovs=True,
    )[0]
    np.testing.assert_array_equal(sequence.rgba, albedo.rgba)


def test_certificate_records_the_colour_mode(gpu):
    from forge3d.diagnostics import render_certificate

    splat.render_fused(
        splats=flat_splat(1, SRGB_BYTES / 255.0),
        camera=TOP_CAMERA,
        splat_color="captured",
        splat_captured_strength=0.25,
        **{**LIT, "samples": 1, "return_aovs": False},
    )
    inputs = render_certificate(sign=False)["inputs"]
    assert inputs["fused.splat_color"] == "captured"
    assert inputs["fused.splat_captured_strength"] == "0.25"
