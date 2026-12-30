"""C02: `geometry.instance_mesh_gpu_render(..., camera=)` draws with the caller's camera.

Projections are checked against an independent pinhole model written here
(right-handed look-at, vertical field of view, pixel (0, 0) at the top-left),
not against the engine's own matrix code.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from _engine_contract_scenes import record_evidence
import forge3d as f3d
from _terrain_runtime import _write_test_hdr, terrain_rendering_available
from forge3d import geometry
from forge3d.geometry import instance_mesh_gpu_render, primitive_mesh
from forge3d.terrain_params import AovSettings, make_terrain_params_config

gpu = pytest.mark.skipif(
    not terrain_rendering_available(), reason="GPU mesh instancing requires a hardware-backed runtime"
)


def _transform(position, scale):
    x, y, z = position
    return np.array([[scale, 0, 0, x, 0, scale, 0, y, 0, 0, scale, z, 0, 0, 0, 1]], dtype=np.float32)


def _pinhole(point, eye, target, up, fov_deg, width, height, aspect=None):
    eye, target, up, point = (np.asarray(v, dtype=np.float64) for v in (eye, target, up, point))
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    d = point - eye
    depth = float(d @ forward)
    assert depth > 0, "fixture point must be in front of the camera"
    focal = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    aspect = width / height if aspect is None else aspect
    ndc_x = focal * float(d @ right) / (depth * aspect)
    ndc_y = focal * float(d @ true_up) / depth
    return np.array([(ndc_x + 1.0) * 0.5 * width, (1.0 - ndc_y) * 0.5 * height])


def _centroid(rgba):
    mask = rgba[..., :3].max(axis=2) > 0
    assert mask.sum() > 12, "the mesh did not reach the frame"
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean() + 0.5, ys.mean() + 0.5]), mask


def _orbit_eye(phi_deg, theta_deg, radius, target=(0.0, 0.0, 0.0)):
    phi, theta = math.radians(phi_deg), math.radians(theta_deg)
    return (
        target[0] + radius * math.cos(theta) * math.cos(phi),
        target[1] + radius * math.sin(theta),
        target[2] + radius * math.cos(theta) * math.sin(phi),
    )


# ---------------------------------------------------------------- validation


def test_payload_fills_documented_defaults():
    payload = geometry.mesh_camera_payload({"eye": (1, 2, 3)}, 200, 100)
    assert tuple(payload) == geometry.MESH_CAMERA_KEYS
    assert payload["eye"] == (1.0, 2.0, 3.0)
    assert payload["target"] == (0.0, 0.0, 0.0)
    assert payload["up"] == (0.0, 1.0, 0.0)
    assert payload["fov_deg"] == 45.0
    assert payload["aspect"] == 2.0
    assert (payload["near"], payload["far"]) == (0.1, 100.0)
    explicit_none = geometry.mesh_camera_payload({"eye": (1, 2, 3), "fov_deg": None, "aspect": None}, 200, 100)
    assert explicit_none == payload


@pytest.mark.parametrize(
    "camera, message",
    [
        ("eye", "mapping"),
        ({}, "eye"),
        ({"eye": None}, "eye"),
        ({"eye": (1, 2)}, "eye"),
        ({"eye": (1, 2, float("nan"))}, "finite"),
        ({"eye": (1, 2, 3), "target": (float("inf"), 0, 0)}, "finite"),
        ({"eye": (0, 0, 0)}, "target"),
        ({"eye": (1, 2, 3), "up": (0, 0, 0)}, "up"),
        ({"eye": (0, 5, 0), "up": (0, 1, 0)}, "parallel"),
        ({"eye": (1, 2, 3), "fov_deg": 0.0}, "fov"),
        ({"eye": (1, 2, 3), "fov_deg": 180.0}, "fov"),
        ({"eye": (1, 2, 3), "fov_deg": float("nan")}, "fov"),
        ({"eye": (1, 2, 3), "fov_deg": True}, "fov"),
        ({"eye": (1, 2, 3), "aspect": 0.0}, "aspect"),
        ({"eye": (1, 2, 3), "aspect": -1.0}, "aspect"),
        ({"eye": (1, 2, 3), "near": 0.0}, "near"),
        ({"eye": (1, 2, 3), "near": 5.0, "far": 5.0}, "near"),
        ({"eye": (1, 2, 3), "near": 6.0, "far": 5.0}, "near"),
        ({"eye": (1, 2, 3), "far": float("inf")}, "far"),
        ({"eye": (1, 2, 3), "zoom": 2.0}, "zoom"),
    ],
)
def test_invalid_cameras_are_refused_before_drawing(camera, message, monkeypatch):
    calls = []
    monkeypatch.setattr(geometry, "_ensure_native",
                        lambda: type("N", (), {"geometry_instance_mesh_gpu_render_py": staticmethod(
                            lambda *a, **k: calls.append((a, k)))})())
    with pytest.raises(ValueError, match=message):
        instance_mesh_gpu_render(object(), np.eye(4, dtype=np.float32).reshape(1, 16), 64, 64, camera=camera)
    assert calls == [], "nothing may reach the native renderer"


@gpu
@pytest.mark.parametrize(
    "camera, message",
    [
        ({"eye": [1.0, 2.0, float("nan")], "aspect": 1.0}, "finite"),
        ({"eye": [0.0, 0.0, 0.0], "aspect": 1.0}, "target"),
        ({"eye": [1.0, 2.0, 3.0], "aspect": 0.0}, "aspect"),
        ({"eye": [1.0, 2.0, 3.0], "aspect": 1.0, "fov_deg": 179.5}, "fov"),
        ({"eye": [1.0, 2.0, 3.0], "aspect": 1.0, "near": 2.0, "far": 1.0}, "near"),
        ({"eye": [0.0, 5.0, 0.0], "aspect": 1.0}, "parallel"),
        ({"eye": [1.0, 2.0, 3.0], "aspect": 1.0, "zoom": 1.0}, "zoom"),
        ({"aspect": 1.0}, "eye"),
    ],
)
def test_native_entry_point_validates_independently(camera, message):
    import forge3d._forge3d as native

    mesh = primitive_mesh("sphere")
    with pytest.raises(ValueError, match=message):
        native.geometry_instance_mesh_gpu_render_py(
            32, 32, geometry._mesh_to_py(mesh), np.eye(4, dtype=np.float32).reshape(1, 16), camera=camera,
        )


# ---------------------------------------------------------------- GPU projection


@gpu
def test_omitting_the_camera_keeps_the_legacy_fixed_view():
    mesh = primitive_mesh("sphere")
    transforms = _transform((0.3, 0.2, -0.4), 0.5)
    legacy = instance_mesh_gpu_render(mesh, transforms, 160, 96)
    explicit = instance_mesh_gpu_render(mesh, transforms, 160, 96, camera={"eye": (3.0, 2.0, 3.0)})
    np.testing.assert_array_equal(legacy, explicit)
    moved = instance_mesh_gpu_render(mesh, transforms, 160, 96, camera={"eye": (-3.0, 2.0, 3.0)})
    assert not np.array_equal(legacy, moved), "the caller's camera must reach the pass"


@gpu
@pytest.mark.parametrize(
    "size, eye, target, up, fov, point",
    [
        ((128, 128), (4.0, 3.0, 5.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 45.0, (0.8, -0.3, 0.2)),
        ((320, 200), (-6.0, 2.0, 1.0), (0.5, 0.0, -0.5), (0.0, 1.0, 0.0), 30.0, (0.0, 0.4, -1.2)),
        ((200, 320), (0.0, 8.0, 0.5), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 60.0, (1.0, 0.0, -0.8)),
        ((256, 144), (2.0, -3.0, 4.0), (0.0, 0.5, 0.0), (0.0, 1.0, 0.0), 75.0, (-0.6, 0.6, 0.0)),
    ],
)
def test_projection_matches_an_independent_pinhole(size, eye, target, up, fov, point):
    width, height = size
    rgba = instance_mesh_gpu_render(
        primitive_mesh("sphere"), _transform(point, 0.4), width, height,
        camera={"eye": eye, "target": target, "up": up, "fov_deg": fov, "near": 0.05, "far": 50.0},
    )
    assert rgba.shape == (height, width, 4) and rgba.dtype == np.uint8
    measured, _ = _centroid(rgba)
    expected = _pinhole(point, eye, target, up, fov, width, height)
    record_evidence("c02_projection", ("fixture", "width", "height", "fov_deg", "observed_x", "observed_y",
                                       "projected_x", "projected_y"),
                    [("pinhole", width, height, fov, *measured.round(3), *expected.round(3))])
    # A small sphere's silhouette centroid sits within ~1 px of its projected centre.
    assert np.allclose(measured, expected, atol=1.5), (measured, expected)


@gpu
def test_an_explicit_aspect_overrides_the_output_shape():
    camera = {"eye": (4.0, 3.0, 5.0), "fov_deg": 50.0, "aspect": 1.0}
    point = (1.0, 0.2, -0.4)
    rgba = instance_mesh_gpu_render(primitive_mesh("sphere"), _transform(point, 0.4), 240, 120, camera=camera)
    measured, _ = _centroid(rgba)
    expected = _pinhole(point, camera["eye"], (0, 0, 0), (0, 1, 0), 50.0, 240, 120, aspect=1.0)
    assert np.allclose(measured, expected, atol=1.5), (measured, expected)


@gpu
def test_near_and_far_do_not_move_pixels_but_far_clips():
    mesh, point = primitive_mesh("sphere"), (0.4, 0.1, 0.0)
    base = {"eye": (4.0, 3.0, 5.0), "fov_deg": 45.0}
    a = instance_mesh_gpu_render(mesh, _transform(point, 0.4), 96, 96, camera={**base, "near": 0.1, "far": 100.0})
    b = instance_mesh_gpu_render(mesh, _transform(point, 0.4), 96, 96, camera={**base, "near": 1.0, "far": 30.0})
    np.testing.assert_allclose(_centroid(a)[0], _centroid(b)[0], atol=0.5)
    clipped = instance_mesh_gpu_render(mesh, _transform(point, 0.4), 96, 96, camera={**base, "near": 0.1, "far": 2.0})
    assert clipped[..., :3].max() == 0, "geometry beyond far must not be drawn"


@gpu
def test_fuji_scale_fixture_tracks_the_requested_fov():
    """Studio-scale orbit (26 km radius, 256 px): a 40 vs 70 degree request.

    The mesh must stay on its side of frame, sit within 7 px of the
    independent projection, and move toward the centre as the FOV widens by
    the ratio of the focal lengths.
    """
    eye = _orbit_eye(135.0, 35.0, 26000.0)
    point = (3200.0, 600.0, 2600.0)
    results = {}
    for fov in (40.0, 70.0):
        rgba = instance_mesh_gpu_render(
            primitive_mesh("sphere"), _transform(point, 900.0), 256, 256,
            camera={"eye": eye, "fov_deg": fov, "near": 10.0, "far": 120000.0},
        )
        measured, mask = _centroid(rgba)
        expected = _pinhole(point, eye, (0, 0, 0), (0, 1, 0), fov, 256, 256)
        record_evidence("c02_projection", ("fixture", "width", "height", "fov_deg", "observed_x", "observed_y",
                                           "projected_x", "projected_y"),
                        [(f"fuji-scale changed_px={int(mask.sum())}", 256, 256, fov,
                          *measured.round(3), *expected.round(3))])
        assert np.allclose(measured, expected, atol=7.0), (fov, measured, expected)
        results[fov] = measured
    narrow, wide = results[40.0] - 128.0, results[70.0] - 128.0
    assert narrow[0] * wide[0] > 0 and narrow[1] * wide[1] > 0, (narrow, wide)
    assert abs(narrow[0]) > abs(wide[0]) + 4.0, (narrow, wide)
    ratio = math.tan(math.radians(35.0)) / math.tan(math.radians(20.0))
    np.testing.assert_allclose(np.linalg.norm(narrow) / np.linalg.norm(wide), ratio, rtol=0.05)


@gpu
def test_fuji_scale_mesh_changes_pixels_and_removing_it_restores_the_baseline():
    """One mesh on the Studio-scale orbit, then none: the baseline returns exactly."""
    camera = {"eye": _orbit_eye(135.0, 35.0, 26000.0), "fov_deg": 40.0, "near": 10.0, "far": 120000.0}
    empty = np.zeros((0, 16), dtype=np.float32)
    mesh = primitive_mesh("sphere")
    baseline = instance_mesh_gpu_render(mesh, empty, 256, 256, camera=camera)
    with_mesh = instance_mesh_gpu_render(mesh, _transform((3200.0, 600.0, 2600.0), 900.0), 256, 256,
                                         camera=camera)
    removed = instance_mesh_gpu_render(mesh, empty, 256, 256, camera=camera)
    difference = np.abs(with_mesh[..., :3].astype(np.int32) - baseline[..., :3].astype(np.int32)).sum(axis=2)
    changed = int((difference > 8).sum())
    record_evidence("c02_rgb_diff", ("fixture", "changed_px_sum_rgb_gt_8", "removed_equals_baseline"),
                    [("fuji-scale fov=40", changed, bool(np.array_equal(removed, baseline)))])
    assert changed > 20, changed
    np.testing.assert_array_equal(removed, baseline)


# ---------------------------------------------------------------- depth


@gpu
def test_returned_depth_is_linear_over_the_clip_range_and_leaves_rgba_unchanged():
    mesh, transform = primitive_mesh("sphere"), _transform((0.0, 0.0, 0.0), 0.5)
    camera = {"eye": (0.0, 0.0, 5.0), "near": 1.0, "far": 11.0}
    plain = instance_mesh_gpu_render(mesh, transform, 97, 65, camera=camera)
    rgba, depth = instance_mesh_gpu_render(mesh, transform, 97, 65, camera=camera, return_depth=True)
    np.testing.assert_array_equal(rgba, plain)
    assert depth.shape == (65, 97) and depth.dtype == np.float32
    np.testing.assert_array_equal(depth > 0, rgba[..., :3].any(axis=2))
    # The sphere's nearest point is its radius in front of the target.
    radius = 0.5 * float(np.linalg.norm(np.asarray(mesh.positions), axis=1).max())
    assert depth[32, 48] == pytest.approx((5.0 - radius - 1.0) / 10.0, abs=2e-3)

    # The original fixed camera carries its own clip range (0.1..100).
    _, legacy = instance_mesh_gpu_render(mesh, transform, 97, 65, return_depth=True)
    assert legacy[32, 48] == pytest.approx((math.sqrt(22.0) - radius - 0.1) / 99.9, abs=2e-4)


@gpu
def test_terrain_depth_hides_a_mesh_behind_a_ridge_but_not_one_in_front(tmp_path):
    width, height, near, far = 192, 128, 0.1, 100.0
    polar, radius = math.radians(70.0), 6.0
    heights = np.zeros((257, 257), dtype=np.float32)
    heights[:, 120:137] = 1.0  # a wall along x = 0; the camera looks from +X
    _write_test_hdr(tmp_path / "environment.hdr")
    params = f3d.TerrainRenderParams(make_terrain_params_config(
        size_px=(width, height), render_scale=1.0, terrain_span=4.0, z_scale=1.0, exposure=1.0,
        domain=(0.0, 1.0), camera_mode="mesh:zup", msaa_samples=1, cam_radius=radius,
        cam_phi_deg=0.0, cam_theta_deg=70.0, fov_y_deg=45.0, clip=(near, far),
        aov=AovSettings(enabled=True, depth=True),
    ))
    frame, aov = f3d.TerrainRenderer(f3d.Session(window=False)).render_with_aov(
        f3d.MaterialSet.terrain_default(),
        f3d.IBL.from_hdr(str(tmp_path / "environment.hdr"), intensity=1.0), params, heights,
    )
    still, terrain = frame.to_numpy()[..., :3], aov.depth()
    camera = {"eye": (radius * math.sin(polar), 0.0, radius * math.cos(polar)), "up": (0.0, 0.0, 1.0),
              "fov_deg": 45.0, "near": near, "far": far}

    def changed_pixels(x):
        rgba, depth = instance_mesh_gpu_render(
            primitive_mesh("sphere"), _transform((x, 0.0, -0.3), 0.3), width, height,
            camera=camera, return_depth=True,
        )

        def changed(mask):
            composite = still.copy()
            composite[mask] = rgba[..., :3][mask]
            return int((composite != still).any(axis=2).sum())

        return changed(depth > 0), changed((depth > 0) & ((terrain == 0) | (depth <= terrain)))

    drawn, visible = changed_pixels(-0.6)
    assert drawn > 20 and visible == 0, (drawn, visible)
    drawn, visible = changed_pixels(0.8)
    assert drawn > 20 and visible == drawn, (drawn, visible)
