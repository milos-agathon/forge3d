"""C06: `MapScene.last_frame` is a versioned per-render result.

Each successful native render publishes one `MapSceneFrame` with the beauty,
exactly the requested AOV planes and the terrain projection it drew with.
"""
from __future__ import annotations

import gc
import itertools
import weakref
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from _engine_contract_scenes import flat_recipe, ramp_hdr
from _terrain_runtime import terrain_rendering_available
from forge3d import map_scene


class _Missing:
    """Stands in for an absent frame API so each test fails, not collection."""

    def __init__(self, error):
        self._error = error

    def __getattr__(self, name):
        raise self._error


try:
    from forge3d import map_scene_frame as F
except ImportError as error:  # a build without the C06 result type
    F = _Missing(error)

#: The contract's AOV planes, in canonical order.
FRAME_PLANES = ("albedo", "normal", "depth")

gpu = pytest.mark.skipif(not terrain_rendering_available(), reason="MapScene frames need a hardware-backed runtime")

COMBOS = [combo for n in range(4) for combo in itertools.combinations(FRAME_PLANES, n)]
SIZE = (112, 72)  # non-square, and not a multiple of the 8x8 workgroup


def _hill():
    rows, cols = np.mgrid[:64, :64]
    return (12.0 * np.exp(-((rows - 30) ** 2 + (cols - 36) ** 2) / 160.0)).astype(np.float32)


def _recipe(tmp_path, aovs=(), **kwargs):
    hdr = ramp_hdr(tmp_path / "env.hdr")
    kwargs.setdefault("size", SIZE)
    return flat_recipe(hdr_path=hdr, aovs=aovs, heights=_hill(), distance=110.0, elevation_deg=55.0,
                       azimuth_deg=135.0, **kwargs)


# ---------------------------------------------------------------- pure result type


def test_plane_specs_are_the_documented_contract():
    assert F.FRAME_RESULT_VERSION == "forge3d.mapscene.frame/1"
    assert F.PLANE_SPECS["beauty"].dtype == "uint8" and F.PLANE_SPECS["beauty"].channels == 4
    for name in ("albedo", "normal"):
        assert F.PLANE_SPECS[name].dtype == "float32" and F.PLANE_SPECS[name].channels == 3
    assert F.PLANE_SPECS["depth"].channels == 1 and F.PLANE_SPECS["depth"].background == (F.DEPTH_BACKGROUND,)
    assert F.PLANE_SPECS["albedo"].color_space == "linear"


@pytest.mark.parametrize("name, array, message", [
    ("depth", np.full((4, 6), 1.5, np.float32), r"\[0, 1\]"),
    ("depth", np.full((4, 6), np.nan, np.float32), "non-finite"),
    ("normal", np.zeros((4, 5, 3), np.float32), "shape"),
    ("albedo", np.zeros((4, 6), np.float32), "shape"),
    ("beauty", np.zeros((4, 6, 4), np.float32), "uint8"),
    ("uv", np.zeros((4, 6, 2), np.float32), "unknown"),
])
def test_invalid_planes_are_refused(name, array, message):
    with pytest.raises(ValueError, match=message):
        F.validate_plane(name, array, 4, 6)


def test_a_requested_plane_that_is_missing_fails_explicitly():
    beauty = np.zeros((4, 6, 4), np.uint8)
    with pytest.raises(F.MissingFramePlaneError, match="depth"):
        F.MapSceneFrame(beauty=beauty, planes={}, requested=("depth",), projection=None, backend="test")
    frame = F.MapSceneFrame(beauty=beauty, planes={}, requested=(), projection=None, backend="test")
    with pytest.raises(F.MissingFramePlaneError, match="not requested"):
        frame.depth
    with pytest.raises(F.MissingFramePlaneError, match="projection"):
        frame.projection


def test_frames_own_read_only_copies_and_release():
    source = np.zeros((4, 6, 4), np.uint8)
    depth = np.zeros((4, 6), np.float32)
    frame = F.MapSceneFrame(beauty=source, planes={"depth": depth}, requested=("depth",), projection=None,
                          backend="test")
    source[:] = 255
    depth[:] = 0.5
    assert frame.beauty.max() == 0 and frame.depth.max() == 0.0
    with pytest.raises(ValueError):
        frame.beauty[0, 0, 0] = 1
    frame.release()
    assert frame.released
    with pytest.raises(F.FrameReleasedError):
        frame.beauty
    with pytest.raises(F.FrameReleasedError):
        frame.depth


# ---------------------------------------------------------------- GPU


@gpu
@pytest.mark.parametrize("combo", COMBOS, ids=lambda c: "+".join(c) or "none")
def test_every_aov_combination_publishes_exactly_its_planes(tmp_path, monkeypatch, combo):
    exported = {}
    original = map_scene._write_exr_array

    def capture(path, array, **kwargs):
        exported[str(path)] = np.asarray(array).copy()
        return original(path, array, **kwargs)

    monkeypatch.setattr(map_scene, "_write_exr_array", capture)
    target = tmp_path / "frame.png"
    scene = map_scene.MapScene(recipe=_recipe(tmp_path, aovs=combo))
    report = scene.render(str(target))
    assert type(report).__name__ == "ValidationReport"
    frame = scene.last_frame
    assert isinstance(frame, F.MapSceneFrame) and frame.version == F.FRAME_RESULT_VERSION
    assert frame.size == SIZE and frame.requested_planes == combo
    beauty = frame.beauty
    assert beauty.dtype == np.uint8 and beauty.shape == (SIZE[1], SIZE[0], 4) and beauty.flags.c_contiguous
    np.testing.assert_array_equal(np.asarray(Image.open(target).convert("RGBA")), beauty)
    for name in FRAME_PLANES:
        assert frame.has_plane(name) == (name in combo)
        if name not in combo:
            with pytest.raises(F.MissingFramePlaneError):
                frame.plane(name)
            continue
        plane = frame.plane(name)
        channels = F.PLANE_SPECS[name].channels
        assert plane.dtype == np.float32 and not plane.flags.writeable and np.isfinite(plane).all()
        assert plane.shape == ((SIZE[1], SIZE[0]) if channels == 1 else (SIZE[1], SIZE[0], channels))
        written = exported[str(tmp_path / f"frame_aov-{name}.exr")]
        np.testing.assert_array_equal(np.squeeze(written)[..., :channels] if channels > 1 else np.squeeze(written), plane)
    if combo:
        assert scene.last_aov_frame is not None
    assert frame.projection.size == SIZE


@gpu
def test_plane_conventions_and_background_sentinel(tmp_path):
    scene = map_scene.MapScene(recipe=_recipe(tmp_path, aovs=FRAME_PLANES))
    scene.render(str(tmp_path / "all.png"))
    frame = scene.last_frame
    background = frame.depth == F.DEPTH_BACKGROUND
    terrain = ~background
    assert background.any() and terrain.sum() > 500, "fixture must show both terrain and sky"
    assert np.all(frame.depth[terrain] > 0.0) and np.all(frame.depth <= 1.0)
    np.testing.assert_array_equal(frame.normal[background], 0.0)
    np.testing.assert_array_equal(frame.albedo[background], 0.0)
    lengths = np.linalg.norm(frame.normal[terrain], axis=-1)
    np.testing.assert_allclose(lengths, 1.0, atol=2e-2)
    # Environment frame: +Y up. Terrain normals face the sky.
    up = frame.normal[terrain][:, 1]
    assert np.mean(up > 0.0) > 0.99 and np.median(up) > 0.6, np.percentile(up, [1, 50, 99])
    assert np.all(frame.albedo[terrain] >= 0.0) and np.all(frame.albedo[terrain] <= 1.0)
    # Orientation: row 0 is the top. The hill's peak (north-west of centre in
    # grid rows/cols) lands where the frame's own projection puts it, and the
    # depth there is the nearest-to-camera terrain the peak column shows.
    rows, cols = np.nonzero(terrain)
    centre = frame.projection.project_points([(0.5, 0.5, 0.0, 0.0)])[0]
    assert centre is not None
    assert rows.min() <= centre[1] <= rows.max() and cols.min() <= centre[0] <= cols.max()
    ys, xs = int(centre[1]), int(centre[0])
    assert terrain[ys, xs], "the projected terrain centre must be a terrain pixel"


@gpu
def test_projection_matches_the_depth_plane_without_and_with_aovs(tmp_path):
    plain = map_scene.MapScene(recipe=_recipe(tmp_path))
    plain.render(str(tmp_path / "plain.png"))
    assert plain.last_frame.requested_planes == () and plain.last_aov_frame is None
    projection = plain.last_frame.projection  # available without any AOV export
    deep = map_scene.MapScene(recipe=_recipe(tmp_path, aovs=("depth",)))
    deep.render(str(tmp_path / "deep.png"))
    depth = deep.last_frame.depth
    np.testing.assert_array_equal(plain.last_frame.beauty, deep.last_frame.beauty)

    heights = _hill()
    rows, cols = heights.shape
    points, checked = [], 0
    for r in range(4, rows - 4, 5):
        for c in range(4, cols - 4, 5):
            points.append((c / (cols - 1), r / (rows - 1), float(heights[r, c]), 0.0))
    for projected in projection.project_points(points):
        if projected is None:
            continue
        x, y, device_depth = projected
        if not (2 <= x < SIZE[0] - 2 and 2 <= y < SIZE[1] - 2):
            continue
        window = depth[int(y) - 1:int(y) + 2, int(x) - 1:int(x) + 2]
        if np.any(window == 0.0):
            continue  # a silhouette edge; occluded or background neighbours
        expected = projection.normalized_depth(device_depth)
        if np.min(np.abs(window - expected)) < 2e-3:
            checked += 1
    assert checked >= 0.6 * len(points), f"only {checked} of {len(points)} projected samples matched the depth plane"


@gpu
def test_lifetime_a_b_and_a_failed_c(tmp_path, monkeypatch):
    scene = map_scene.MapScene(recipe=_recipe(tmp_path, aovs=("depth",)))
    scene.render(str(tmp_path / "a.png"))
    a = scene.last_frame
    a_beauty, a_depth = a.beauty.copy(), a.depth.copy()

    scene.recipe = replace(scene.recipe, camera=replace(scene.recipe.camera, azimuth_deg=45.0),
                           output=replace(scene.recipe.output, aovs=()))
    scene.render(str(tmp_path / "b.png"))
    b = scene.last_frame
    assert b is not a and b.render_id > a.render_id
    assert b.requested_planes == () and scene.last_aov_frame is None
    with pytest.raises(F.MissingFramePlaneError):
        b.depth  # B never inherits A's plane
    assert not np.array_equal(a_beauty, b.beauty)
    # A stays valid and unchanged until it is released.
    np.testing.assert_array_equal(a.beauty, a_beauty)
    np.testing.assert_array_equal(a.depth, a_depth)
    a.release()
    with pytest.raises(F.FrameReleasedError):
        a.depth
    assert not b.released

    def fail(*args, **kwargs):
        raise RuntimeError("injected native failure")

    monkeypatch.setattr(map_scene, "_render_terrain_renderer_result", fail)
    with pytest.raises(Exception, match="injected native failure"):
        scene.render(str(tmp_path / "c.png"))
    assert scene.last_frame is None and scene.last_aov_frame is None and scene.last_terrain_params is None
    assert not b.released, "a caller's frame survives the scene's next render"

    # Retry D: a fresh frame of D's own render, never B's and never C's.
    monkeypatch.undo()
    scene.render(str(tmp_path / "d.png"))
    d = scene.last_frame
    assert d is not None and d is not b and d.render_id > b.render_id
    np.testing.assert_array_equal(d.beauty, b.beauty)  # same recipe as B, rendered anew
    assert d.projection.params is not b.projection.params



def test_a_frame_without_native_params_carries_no_projection(tmp_path):
    """Adapters that render through other params still publish; the projection is explicit."""
    from types import SimpleNamespace

    scene = map_scene.MapScene(recipe=_recipe(tmp_path))
    result = map_scene._MapSceneNativeRenderResult(
        rgba=np.zeros((4, 6, 4), dtype=np.uint8), terrain_params=SimpleNamespace(size_px=(6, 4)),
    )
    scene._publish_frame(result.rgba, {}, result, "gpu_terrain")
    assert scene.last_frame is not None and scene.last_frame.size == (6, 4)
    with pytest.raises(F.MissingFramePlaneError, match="no terrain projection"):
        scene.last_frame.projection

@gpu
def test_a_missing_native_plane_publishes_nothing(tmp_path, monkeypatch):
    original = map_scene._render_terrain_renderer_result

    class WithoutDepth:
        def __init__(self, frame):
            self._frame = frame

        has_depth = False

        def __getattr__(self, name):
            return getattr(self._frame, name)

    def drop_depth(*args, **kwargs):
        result = original(*args, **kwargs)
        return replace(result, aov_frame=WithoutDepth(result.aov_frame))

    scene = map_scene.MapScene(recipe=_recipe(tmp_path, aovs=("depth",)))
    scene.render(str(tmp_path / "ok.png"))
    assert scene.last_frame is not None
    monkeypatch.setattr(map_scene, "_render_terrain_renderer_result", drop_depth)
    target = tmp_path / "missing.png"
    with pytest.raises(Exception, match="did not produce"):
        scene.render(str(target))
    assert scene.last_frame is None
    assert not (tmp_path / "missing_aov-depth.exr").exists()


@gpu
def test_release_frame_and_bounded_retention(tmp_path):
    scene = map_scene.MapScene(recipe=_recipe(tmp_path, aovs=("depth",)))
    refs = []
    for index in range(4):
        scene.recipe = replace(scene.recipe, camera=replace(scene.recipe.camera, azimuth_deg=30.0 * index))
        scene.render(str(tmp_path / f"r{index}.png"))
        refs.append(weakref.ref(scene.last_frame))
    gc.collect()
    alive = [ref() is not None for ref in refs]
    assert alive == [False, False, False, True], "a scene retains only its latest frame"
    last = scene.last_frame
    scene.release_frame()
    assert scene.last_frame is None and scene.last_aov_frame is None and scene.last_terrain_params is None
    assert last.released


@gpu
def test_parallel_scenes_keep_their_own_frames(tmp_path):
    first = map_scene.MapScene(recipe=_recipe(tmp_path, aovs=("depth",)))
    other = _recipe(tmp_path, aovs=("normal",))
    second = map_scene.MapScene(recipe=replace(other, camera=replace(other.camera, azimuth_deg=300.0)))
    with map_scene._shared_terrain_render_context():
        first.render(str(tmp_path / "first.png"))
        second.render(str(tmp_path / "second.png"))
        first_frame = first.last_frame
        first.render(str(tmp_path / "first-again.png"))
    assert first.last_frame is not first_frame
    np.testing.assert_array_equal(first.last_frame.beauty, first_frame.beauty)  # deterministic re-render
    assert first.last_frame.requested_planes == ("depth",) and second.last_frame.requested_planes == ("normal",)
    np.testing.assert_array_equal(np.asarray(Image.open(tmp_path / "second.png").convert("RGBA")),
                                  second.last_frame.beauty)
    assert not np.array_equal(first.last_frame.beauty, second.last_frame.beauty)
