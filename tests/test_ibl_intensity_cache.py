"""C05: IBL intensity reaches the pixels across shared-renderer cache reuse.

The cache key is the normalized intensity plus the HDR's content digest, so a
retained IBL is reused only for identical bytes at an identical intensity.
"""
from __future__ import annotations

import logging
import math
import os
import types
from pathlib import Path

import numpy as np
import pytest

from _engine_contract_scenes import FUJI, flat_recipe, ramp_hdr, record_evidence
from _terrain_runtime import terrain_rendering_available
from forge3d import map_scene

gpu = pytest.mark.skipif(not terrain_rendering_available(), reason="IBL rendering needs a hardware-backed runtime")


# ---------------------------------------------------------------- normalization


@pytest.mark.parametrize("value, expected", [(None, 1.0), (0, 0.0), (0.0, 0.0), (-0.0, 0.0), (2, 2.0), (0.7, 0.7)])
def test_intensity_normalization(value, expected):
    result = map_scene._normalized_ibl_intensity(value)
    assert result == expected and math.copysign(1.0, result) == 1.0


@pytest.mark.parametrize("value", [-1.0, -1e-9, float("nan"), float("inf"), float("-inf"), True, "bright", [1.0]])
def test_invalid_intensity_fails_wherever_it_is_read(value):
    recipe = flat_recipe(hdr_path=None, ibl_intensity=value)
    with pytest.raises(ValueError, match="intensity"):
        map_scene._normalized_ibl_intensity(value)
    with pytest.raises(ValueError, match="intensity"):
        map_scene._recipe_ibl_intensity(recipe)
    with pytest.raises(ValueError, match="intensity"):
        map_scene._mapscene_ibl_intensity({"intensity": value}, ("ibl",))


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_native_ibl_rejects_the_same_values(tmp_path, value):
    import forge3d as f3d

    hdr = ramp_hdr(tmp_path / "env.hdr")
    with pytest.raises(ValueError, match="intensity"):
        f3d.IBL.from_hdr(str(hdr), intensity=value)
    ibl = f3d.IBL.from_hdr(str(hdr), intensity=1.0)
    with pytest.raises(ValueError, match="intensity"):
        ibl.intensity = value
    assert ibl.intensity == 1.0


# ---------------------------------------------------------------- cache (fake engine)


class _FakeIBL:
    def __init__(self, path, intensity):
        self.path, self.intensity = path, float(np.float32(intensity))


def _fake_resources(calls):
    def from_hdr(path, intensity=1.0):
        calls.append((path, intensity))
        return _FakeIBL(path, intensity)

    fake = types.SimpleNamespace(
        IBL=types.SimpleNamespace(from_hdr=from_hdr),
        MaterialSet=types.SimpleNamespace(terrain_default=lambda: object()),
    )
    return map_scene._TerrainRenderResources(fake)


def test_cache_key_is_content_and_intensity(tmp_path, caplog):
    calls = []
    resources = _fake_resources(calls)
    hdr = ramp_hdr(tmp_path / "env.hdr")
    caplog.set_level(logging.DEBUG, logger="forge3d.map_scene")
    first = resources.env_maps(str(hdr), intensity=1.0)
    off = resources.env_maps(str(hdr), intensity=0.0)
    again = resources.env_maps(str(hdr), intensity=1.0)
    off_again = resources.env_maps(str(hdr), intensity=-0.0)
    assert calls == [(str(hdr), 1.0), (str(hdr), 0.0)]
    assert again is first and off_again is off and off is not first
    assert (first.intensity, off.intensity) == (1.0, 0.0)
    messages = [record.getMessage() for record in caplog.records]
    assert sum("ibl build" in m for m in messages) == 2
    assert sum("ibl reuse" in m for m in messages) == 2
    assert any("intensity=0.0" in m for m in messages) and any("intensity=1.0" in m for m in messages)


def test_default_intensity_is_one_and_explicit_zero_is_kept(tmp_path):
    calls = []
    resources = _fake_resources(calls)
    hdr = ramp_hdr(tmp_path / "env.hdr")
    assert resources.env_maps(str(hdr)).intensity == 1.0
    assert resources.env_maps(str(hdr), intensity=0).intensity == 0.0
    assert [c[1] for c in calls] == [1.0, 0.0]


def test_same_path_size_and_mtime_with_new_bytes_rebuilds(tmp_path):
    calls = []
    resources = _fake_resources(calls)
    hdr = tmp_path / "env.hdr"
    ramp_hdr(hdr, bias=0.0)
    stat = os.stat(hdr)
    first = resources.env_maps(str(hdr), intensity=1.0)
    ramp_hdr(hdr, bias=0.25)
    os.utime(hdr, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert os.stat(hdr).st_size == stat.st_size and os.stat(hdr).st_mtime_ns == stat.st_mtime_ns
    second = resources.env_maps(str(hdr), intensity=1.0)
    assert second is not first and len(calls) == 2


def test_cache_is_bounded_least_recently_used(tmp_path, caplog):
    calls = []
    resources = _fake_resources(calls)
    hdr = ramp_hdr(tmp_path / "env.hdr")
    capacity = map_scene._TerrainRenderResources.IBL_CACHE_CAPACITY
    caplog.set_level(logging.DEBUG, logger="forge3d.map_scene")
    keep = resources.env_maps(str(hdr), intensity=0.5)
    for step in range(capacity * 3):
        resources.env_maps(str(hdr), intensity=1.0 + step)
        assert resources.env_maps(str(hdr), intensity=0.5) is keep  # touched every step: never evicted
        assert len(resources._ibl_cache) <= capacity
    assert any("ibl evict" in record.getMessage() for record in caplog.records)
    builds_before = len(calls)
    resources.env_maps(str(hdr), intensity=1.0)  # long evicted: built again
    assert len(calls) == builds_before + 1


def test_a_mismatched_constructor_intensity_is_refused(tmp_path):
    hdr = ramp_hdr(tmp_path / "env.hdr")
    fake = types.SimpleNamespace(
        IBL=types.SimpleNamespace(from_hdr=lambda path, intensity=1.0: _FakeIBL(path, 1.0)),
        MaterialSet=types.SimpleNamespace(terrain_default=lambda: object()),
    )
    resources = map_scene._TerrainRenderResources(fake)
    with pytest.raises(RuntimeError, match="requested 0.25"):
        resources.env_maps(str(hdr), intensity=0.25)
    assert len(resources._ibl_cache) == 0


# ---------------------------------------------------------------- GPU


def _fuji_heights(samples=512):
    """The Fuji DEM resampled to ``samples``^2, in grid-sample height units."""
    rasterio = pytest.importorskip("rasterio")
    with rasterio.open(FUJI) as dataset:
        heights = dataset.read(1, out_shape=(samples, samples), resampling=rasterio.enums.Resampling.average)
        nodata = dataset.nodata
    heights = np.where((heights == nodata) | ~np.isfinite(heights) | (heights < -1000), 0.0, heights)
    # 30 m source pixels: keep the mountain's true proportions on the grid.
    spacing_m = 30.0 * 2594 / samples
    return (heights / spacing_m).astype(np.float32)


def _fuji_recipe(hdr, intensity, heights, size=512):
    """Fuji at 512 px, lit only by the IBL (sun off) so intensity dominates."""
    from dataclasses import replace

    recipe = flat_recipe(hdr_path=hdr, ibl_intensity=intensity, size=(size, size), heights=heights,
                         distance=900.0, elevation_deg=55.0, azimuth_deg=135.0, fov_deg=45.0)
    return replace(recipe, lighting=replace(recipe.lighting, intensity=0.0))


def _changed(a, b):
    return int(np.sum(np.abs(a[..., :3].astype(int) - b[..., :3].astype(int)).sum(axis=2) > 8))


@gpu
@pytest.mark.skipif(not FUJI.is_file() or FUJI.stat().st_size < 1_000_000, reason="Fuji DEM (LFS) not checked out")
@pytest.mark.parametrize("sequence", [(1.0, 0.0, 1.0), (0.0, 1.0, 0.0)], ids=["1-0-1", "0-1-0"])
def test_intensity_changes_reach_pixels_through_one_shared_renderer(tmp_path, sequence, caplog):
    hdr = ramp_hdr(tmp_path / "env.hdr")
    heights = _fuji_heights()
    caplog.set_level(logging.DEBUG, logger="forge3d.map_scene")
    frames = []
    with map_scene._shared_terrain_render_context():
        for index, intensity in enumerate(sequence):
            scene = map_scene.MapScene(recipe=_fuji_recipe(hdr, intensity, heights))
            scene.render(str(tmp_path / f"frame{index}.png"))
            assert scene.last_render_backend == "gpu_terrain"
            frames.append(scene.last_frame.beauty.copy())
    first, second, third = frames
    record_evidence("c05_intensity_toggles", ("sequence", "toggle", "changed_pixels"), [
        ("-".join(str(v) for v in sequence), "first-second", _changed(first, second)),
        ("-".join(str(v) for v in sequence), "second-third", _changed(second, third)),
    ])
    assert _changed(first, second) > 1000, _changed(first, second)
    assert _changed(second, third) > 1000, _changed(second, third)
    np.testing.assert_array_equal(first, third)
    messages = [record.getMessage() for record in caplog.records]
    assert sum("ibl build" in m for m in messages) == 2, messages
    assert sum("ibl reuse" in m for m in messages) == 1, messages


@gpu
@pytest.mark.skipif(not FUJI.is_file() or FUJI.stat().st_size < 1_000_000, reason="Fuji DEM (LFS) not checked out")
def test_warm_endpoint_matches_a_fresh_process(tmp_path):
    """The reused-renderer endpoint equals a cold render in a new interpreter."""
    import subprocess
    import sys

    hdr = ramp_hdr(tmp_path / "env.hdr")
    heights = _fuji_heights()
    np.save(tmp_path / "heights.npy", heights)
    with map_scene._shared_terrain_render_context():
        for index, intensity in enumerate((0.0, 1.0)):
            scene = map_scene.MapScene(recipe=_fuji_recipe(hdr, intensity, heights))
            scene.render(str(tmp_path / f"warm{index}.png"))
    warm = scene.last_frame.beauty.copy()
    script = (
        "import sys, numpy as np; sys.path.insert(0, sys.argv[1]);"
        "import test_ibl_intensity_cache as t; from forge3d import map_scene;"
        "heights = np.load(sys.argv[3]);"
        "scene = map_scene.MapScene(recipe=t._fuji_recipe(sys.argv[2], 1.0, heights));"
        "scene.render(sys.argv[4])"
    )
    tests_dir = str(Path(__file__).resolve().parent)
    subprocess.run([sys.executable, "-c", script, tests_dir, str(hdr), str(tmp_path / "heights.npy"),
                    str(tmp_path / "cold.png")], check=True, timeout=600)
    from PIL import Image

    cold = np.asarray(Image.open(tmp_path / "cold.png").convert("RGBA"))
    record_evidence("c05_warm_cold", ("intensity", "changed_pixels", "max_abs_diff"), [
        (1.0, _changed(warm, cold), int(np.abs(warm.astype(int) - cold.astype(int)).max())),
    ])
    np.testing.assert_array_equal(warm, cold)


@gpu
def test_the_frame_cache_keys_on_intensity_and_hdr_bytes(tmp_path):
    """ANAMNESIS replays a frame only for the same intensity and HDR bytes."""
    from PIL import Image

    hdr = tmp_path / "env.hdr"
    ramp_hdr(hdr)
    cache = tmp_path / "cache"

    def run(intensity, name):
        from dataclasses import replace

        recipe = flat_recipe(hdr_path=hdr, ibl_intensity=intensity, size=(96, 72))
        # Sun off: the IBL is the only light, so its intensity owns the pixels.
        scene = map_scene.MapScene(recipe=replace(recipe, lighting=replace(recipe.lighting, intensity=0.0)))
        scene.render(str(tmp_path / name), cache=str(cache))
        return np.asarray(Image.open(tmp_path / name).convert("RGBA")), scene.last_render_metadata

    one, meta = run(1.0, "a.png")
    assert meta.get("bypass_reason") is None, meta.get("bypass_reason")
    assert not meta["cache_hit"]
    zero, meta = run(0.0, "b.png")
    # A replay would be bitwise identical; the >1000 px toggle is the Fuji test's.
    assert not meta["cache_hit"] and not np.array_equal(one, zero)
    one_again, meta = run(1.0, "c.png")
    assert meta["cache_hit"]
    np.testing.assert_array_equal(one, one_again)
    stat = os.stat(hdr)
    ramp_hdr(hdr, bias=0.25)
    os.utime(hdr, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    edited, meta = run(1.0, "d.png")
    assert not meta["cache_hit"], "same path, size and mtime with new bytes must not replay"
    assert not np.array_equal(edited, one)
