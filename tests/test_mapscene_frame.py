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


def _pil_affine(view_size, roll_deg, crop, source_size):
    """PIL AFFINE coefficients (output pixel samples the source) for a crop+roll.

    Written from the documented convention, independently of `FrameView`: the
    crop centre lands on the output centre and the image turns clockwise.
    """
    import math

    x0, y0, crop_w, crop_h = crop if crop is not None else (0, 0, *source_size)
    c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    out_w, out_h = view_size
    cx, cy = x0 + crop_w / 2.0, y0 + crop_h / 2.0
    return (c, s, cx - c * out_w / 2.0 - s * out_h / 2.0, -s, c, cy + s * out_w / 2.0 - c * out_h / 2.0)


def _pil_view(array, view_size, coefficients, *, nearest):
    image = Image.fromarray(np.ascontiguousarray(array))
    out = image.transform(tuple(view_size), Image.Transform.AFFINE, coefficients,
                          Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR)
    return np.asarray(out)


def _assert_nearest_matches(actual, reference, view_size, coefficients, *, tie=1e-4):
    """Nearest samples equal the reference except where a source coordinate ties a pixel edge.

    PIL accumulates the affine in lower precision, so a centre that maps
    within ``tie`` of a source pixel boundary may round either way.
    """
    a, b, c, d, e, f = coefficients
    xs, ys = np.meshgrid(np.arange(view_size[0]) + 0.5, np.arange(view_size[1]) + 0.5)
    sx, sy = a * xs + b * ys + c, d * xs + e * ys + f
    ties = (np.abs(sx - np.round(sx)) < tie) | (np.abs(sy - np.round(sy)) < tie)
    differ = np.any(actual != reference, axis=tuple(range(2, actual.ndim))) if actual.ndim > 2 else actual != reference
    assert not np.any(differ & ~ties), f"{int(np.sum(differ & ~ties))} pixels differ away from a pixel edge"
    assert differ.sum() <= max(8, 0.002 * differ.size), int(differ.sum())


def _source_coverage(view_size, coefficients, source_size):
    """View pixels whose centre maps inside the source (independent of `FrameView`)."""
    return _pil_view(np.full(source_size[::-1], 255, np.uint8), view_size, coefficients, nearest=True) > 0


@pytest.mark.parametrize("kwargs, message", [
    ({"crop": (0, 0, 7, 4)}, "exceeds"),
    ({"crop": (-1, 0, 2, 2)}, "non-negative"),
    ({"crop": (0, 0, 0, 2)}, "positive"),
    ({"crop": (0, 0, 2)}, "crop is"),
    ({"roll_deg": float("nan")}, "finite"),
    ({"roll_deg": True}, "finite"),
    ({"size": (0, 3)}, "positive"),
    ({"size": (2.5, 3)}, "positive"),
])
def test_frame_views_are_validated(kwargs, message):
    with pytest.raises(ValueError, match=message):
        F.FrameView(source_size=(6, 4), **kwargs)


def test_frame_view_maps_round_trip_and_match_studio_roll():
    import math

    view = F.FrameView(source_size=(112, 72), crop=(8, 4, 96, 64), roll_deg=23.0, size=(80, 50))
    xs, ys = np.meshgrid(np.linspace(0, 112, 9), np.linspace(0, 72, 7))
    back = view.inverse(*view.forward(xs, ys))
    np.testing.assert_allclose(back[0], xs, atol=1e-9)
    np.testing.assert_allclose(back[1], ys, atol=1e-9)
    # Studio's RolledFrame (whole rotated sensor, no crop) samples with these
    # coefficients; the view must be the same map.
    w, h, out_w, out_h, roll = 112, 72, 90, 60, -17.0
    c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    studio = (c, s, (w - c * out_w - s * out_h) / 2, -s, c, (h + s * out_w - c * out_h) / 2)
    whole = F.FrameView(source_size=(w, h), roll_deg=roll, size=(out_w, out_h))
    for X, Y in ((0.0, 0.0), (45.0, 30.0), (89.5, 59.5), (12.25, 50.0)):
        sx, sy = whole.inverse(X, Y)
        assert sx == pytest.approx(studio[0] * X + studio[1] * Y + studio[2], abs=1e-9)
        assert sy == pytest.approx(studio[3] * X + studio[4] * Y + studio[5], abs=1e-9)


def test_frame_view_resampling_matches_an_independent_affine():
    rng = np.random.default_rng(7)
    beauty = rng.integers(0, 256, size=(72, 112, 4), dtype=np.uint8)
    beauty[..., 3] = 255
    depth = rng.uniform(0.05, 1.0, size=(72, 112)).astype(np.float32)
    depth[:20, :30] = 0.0
    frame = F.MapSceneFrame(beauty=beauty, planes={"depth": depth}, requested=("depth",), projection=None,
                            backend="test")
    identity = frame.view()
    assert np.array_equal(identity.beauty, beauty) and np.array_equal(identity.depth, depth)
    crop, roll, size = (8, 4, 96, 64), 23.0, (80, 50)
    viewed = frame.view(crop=crop, roll_deg=roll, size=size)
    assert viewed.size == size and viewed.frame_view.roll_deg == roll and viewed.requested_planes == ("depth",)
    coefficients = _pil_affine(size, roll, crop, (112, 72))
    _assert_nearest_matches(viewed.depth, _pil_view(depth, size, coefficients, nearest=True), size, coefficients)
    covered = _source_coverage(size, coefficients, (112, 72))
    assert np.all(viewed.depth[~covered] == F.DEPTH_BACKGROUND)
    assert np.all(viewed.beauty[~covered] == 0)
    # Interior pixels (away from the rotated border) are fully sampled by both.
    interior = covered
    for _ in range(2):
        padded = np.pad(interior, 1, constant_values=False)
        interior = (padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1]
                    & padded[1:-1, :-2] & padded[1:-1, 2:])
    assert interior.sum() > 2500
    reference = _pil_view(beauty, size, coefficients, nearest=False).astype(int)
    assert np.abs(viewed.beauty.astype(int)[interior] - reference[interior]).max() <= 1


def test_a_quarter_roll_is_an_exact_rotation():
    rng = np.random.default_rng(3)
    depth = rng.uniform(0.0, 1.0, size=(72, 112)).astype(np.float32)
    beauty = rng.integers(0, 256, size=(72, 112, 4), dtype=np.uint8)
    frame = F.MapSceneFrame(beauty=beauty, planes={"depth": depth}, requested=("depth",), projection=None,
                            backend="test")
    quarter = frame.view(roll_deg=90.0, size=(72, 112))
    # Clockwise on screen.
    np.testing.assert_array_equal(quarter.depth, np.rot90(depth, k=-1))
    np.testing.assert_array_equal(quarter.beauty, np.rot90(beauty, k=-1))
    twice = quarter.view(roll_deg=90.0, size=(112, 72))
    np.testing.assert_array_equal(twice.depth, np.rot90(depth, k=2))
    assert twice.frame_view.roll_deg == 180.0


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


@gpu
def test_a_cache_replay_publishes_the_frame_and_its_projection(tmp_path):
    cache = tmp_path / "cache"
    first_scene = map_scene.MapScene(recipe=_recipe(tmp_path))
    first_scene.render(str(tmp_path / "fresh.png"), cache=str(cache))
    assert first_scene.last_render_metadata["cache_hit"] is False
    fresh = first_scene.last_frame
    assert fresh is not None and not fresh.replayed

    replay_scene = map_scene.MapScene(recipe=_recipe(tmp_path))
    replay_scene.render(str(tmp_path / "replay.png"), cache=str(cache))
    assert replay_scene.last_render_metadata["cache_hit"] is True
    replay = replay_scene.last_frame
    assert replay is not None and replay.replayed and replay.render_id > fresh.render_id
    assert replay_scene.last_terrain_params is not None and replay_scene.last_aov_frame is None
    assert replay.requested_planes == () and replay.size == SIZE
    np.testing.assert_array_equal(np.asarray(Image.open(tmp_path / "replay.png").convert("RGBA")), replay.beauty)
    np.testing.assert_array_equal(replay.beauty, fresh.beauty)

    # The replayed projection is the drawn one: identical points, clip and size.
    heights = _hill()
    points = [(c / 63.0, r / 63.0, float(heights[r, c]), off)
              for r in range(0, 64, 7) for c in range(0, 64, 7) for off in (0.0, 3.0)]
    assert replay.projection.project_points(points) == fresh.projection.project_points(points)
    assert replay.projection.clip == fresh.projection.clip
    assert replay.projection.render_size == fresh.projection.render_size
    assert replay.projection.camera_mode == fresh.projection.camera_mode
    assert replay.projection.shared_frame == fresh.projection.shared_frame
    assert replay.projection.params is not fresh.projection.params

    # The same scene replays again: a new frame each time, never a stale one.
    replay_scene.render(str(tmp_path / "again.png"), cache=str(cache))
    again = replay_scene.last_frame
    assert again is not replay and again.render_id > replay.render_id and again.replayed
    replay.release()
    assert not again.released


@gpu
def test_a_failed_render_between_replays_reports_no_stale_frame(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    scene = map_scene.MapScene(recipe=_recipe(tmp_path))
    scene.render(str(tmp_path / "a.png"), cache=str(cache))
    scene.render(str(tmp_path / "b.png"), cache=str(cache))
    b = scene.last_frame
    assert b.replayed

    def fail(*args, **kwargs):
        raise RuntimeError("injected replay failure")

    monkeypatch.setattr(map_scene, "_replayed_terrain_params", fail)
    with pytest.raises(RuntimeError, match="injected replay failure"):
        scene.render(str(tmp_path / "c.png"), cache=str(cache))
    assert scene.last_frame is None and scene.last_terrain_params is None
    assert not (tmp_path / "c.png").exists(), "a failed replay must not publish its image"
    monkeypatch.undo()
    scene.render(str(tmp_path / "d.png"), cache=str(cache))
    d = scene.last_frame
    assert d is not None and d is not b and d.render_id > b.render_id and not b.released


def _registered_samples(projection, depth, *, margin=2):
    """Projected hill samples whose depth matches the plane (the C06 depth check)."""
    heights = _hill()
    rows, cols = heights.shape
    points = [(c / (cols - 1), r / (rows - 1), float(heights[r, c]), 0.0)
              for r in range(4, rows - 4, 5) for c in range(4, cols - 4, 5)]
    height, width = depth.shape
    inside = matched = 0
    for projected in projection.project_points(points):
        if projected is None:
            continue
        x, y, device_depth = projected
        if not (margin <= x < width - margin and margin <= y < height - margin):
            continue
        window = depth[int(y) - 1:int(y) + 2, int(x) - 1:int(x) + 2]
        if np.any(window == 0.0):
            continue
        inside += 1
        if np.min(np.abs(window - projection.normalized_depth(device_depth))) < 2e-3:
            matched += 1
    return inside, matched


@gpu
@pytest.mark.parametrize("crop, roll, size", [
    ((10, 6, 92, 60), 0.0, None),          # crop only
    (None, 23.0, (90, 60)),                # roll only (Studio's rotated sensor)
    ((8, 4, 96, 64), -31.0, (80, 50)),     # crop, then roll
], ids=["crop", "roll", "crop+roll"])
def test_crop_and_roll_keep_projected_landmarks_registered(tmp_path, crop, roll, size):
    scene = map_scene.MapScene(recipe=_recipe(tmp_path, aovs=FRAME_PLANES))
    scene.render(str(tmp_path / "frame.png"))
    frame = scene.last_frame
    viewed = frame.view(crop=crop, roll_deg=roll, size=size)
    expected_size = size if size is not None else (crop[2], crop[3])
    assert viewed.size == expected_size and viewed.projection.size == expected_size
    coefficients = _pil_affine(expected_size, roll, crop, SIZE)
    # Foreground/background boundary: the viewed depth is the source depth
    # moved by the independent affine, so no pixel blends terrain and sky.
    _assert_nearest_matches(viewed.depth, _pil_view(frame.depth, expected_size, coefficients, nearest=True),
                            expected_size, coefficients)
    terrain = viewed.depth > 0.0
    assert terrain.sum() > 300 and (~terrain).sum() > 100, "the view must show terrain and background"
    # Every plane keeps its conventions: background sentinel and unit normals.
    np.testing.assert_array_equal(viewed.albedo[~terrain], 0.0)
    np.testing.assert_array_equal(viewed.normal[~terrain], 0.0)
    np.testing.assert_allclose(np.linalg.norm(viewed.normal[terrain], axis=-1), 1.0, atol=2e-2)

    # Landmarks: hill samples projected through the viewed projection land on
    # view pixels whose depth is theirs, as in the unviewed frame.
    inside, matched = _registered_samples(viewed.projection, viewed.depth)
    assert inside >= 25, inside
    assert matched >= 0.6 * inside, f"{matched} of {inside} viewed samples matched the viewed depth"

    # The hill peak: the viewed projection equals the unviewed projection
    # moved by the independently inverted PIL affine.
    peak = (36 / 63.0, 30 / 63.0, float(_hill()[30, 36]), 0.0)
    source = frame.projection.project_points([peak])[0]
    target = viewed.projection.project_points([peak])[0]
    a, b, c, d, e, f = coefficients
    det = a * e - b * d
    X = (e * (source[0] - c) - b * (source[1] - f)) / det
    Y = (-d * (source[0] - c) + a * (source[1] - f)) / det
    assert target[0] == pytest.approx(X, abs=1e-6) and target[1] == pytest.approx(Y, abs=1e-6)
    assert target[2] == source[2]
    px, py = int(target[0]), int(target[1])
    assert 0 <= px < expected_size[0] and 0 <= py < expected_size[1]
    assert terrain[py, px], "the projected peak must be a terrain pixel in the view"
    assert frame.size == SIZE and not frame.released  # the source frame is untouched
