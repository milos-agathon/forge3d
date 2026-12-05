"""Physical Vulkan recovery through the native terrain and poster entry points."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
from PIL import Image
import pytest

import forge3d as f3d

from test_continua import _poster, _terrain


pytestmark = pytest.mark.skipif(
    os.environ.get("FORGE3D_RUN_RESURGAM_GPU") != "1",
    reason="requires a physical Vulkan adapter and the resurgam-test-hooks build",
)


def _report():
    return json.loads(f3d._forge3d.render_execution_report())


def _recovery_records(report):
    return [
        row for row in report["degradations"]
        if row["kind"] in {"device_lost", "device_recovered"}
    ]


def _assert_recovery(report, event):
    assert event["reason"] == "Destroyed"
    generation = event["generation"]
    assert report["inputs"]["gpu_device_generation"] == str(generation + 1)
    assert report["adapter"]["device"] == event["adapter"]
    assert report["adapter"]["backend"] == event["backend"]
    records = _recovery_records(report)
    assert [(row["kind"], row["name"]) for row in records] == [
        ("device_lost", str(generation)),
        ("device_recovered", str(generation + 1)),
    ]
    print(json.dumps({"callback": event, "adapter": report["adapter"], "records": records}))


def _assert_identical(baseline, actual, name, path):
    for suffix, frame in (("before", baseline), ("after", actual)):
        Image.fromarray(frame).save(path / f"{name}-{suffix}.png")
        print(f"{name} {suffix} RGBA SHA-256 {hashlib.sha256(frame).hexdigest()}")
    np.testing.assert_array_equal(actual, baseline)


def _no_loss_parity(report, rgba, name):
    baseline_dir = os.environ.get("FORGE3D_RESURGAM_BASELINE_DIR")
    if baseline_dir:
        path = Path(baseline_dir)
        with Image.open(path / f"{name}.png") as baseline:
            np.testing.assert_array_equal(rgba, np.asarray(baseline))
        saved = json.loads((path / f"{name}.json").read_text(encoding="utf-8"))
        for cert in (saved, report):
            for gpu_pass in cert["passes"]:
                gpu_pass.pop("gpu_ms", None)
        assert report == saved
    assert _recovery_records(report) == []
    assert "gpu_device_generation" not in report["inputs"]


def test_fresh_scene_and_four_tile_poster_recover_in_process(tmp_path, monkeypatch):
    monkeypatch.delenv("FORGE3D_CERT_SIGNING_KEY", raising=False)
    native = f3d._forge3d
    destroy = native._test_destroy_terrain_device
    session = f3d.Session(backend="vulkan")
    assert session.device_type in {"DiscreteGpu", "IntegratedGpu"}

    before = _terrain()["rgba"]
    _no_loss_parity(_report(), before, "scene")
    event = destroy()
    with pytest.raises(RuntimeError) as stale_session:
        f3d.TerrainRenderer(session)
    assert stale_session.value.code == "stale_device_generation"

    # Even an explicit environment change cannot silently move a recovering tile.
    with monkeypatch.context() as env:
        env.setenv("WGPU_BACKENDS", "dx12")
        with pytest.raises(RuntimeError) as changed_adapter:
            _terrain()
        assert changed_adapter.value.code == "device_recovery_adapter_changed"

    after = _terrain()["rgba"]
    _assert_recovery(_report(), event)
    _assert_identical(before, after, "scene", tmp_path)

    uninterrupted = _poster()
    _no_loss_parity(_report(), uninterrupted["rgba"], "poster")
    completions = []
    loss = []
    checkpoint = tmp_path / "tiles"
    receipts = {}

    def progress(update):
        if not update.tile_complete:
            return
        completions.append(update.tile)
        if len(completions) <= 2:
            receipt = update.checkpoint_path
            receipts[receipt] = (receipt.stat().st_mtime_ns, receipt.read_bytes())
        if len(completions) == 2:
            loss.append(destroy())

    certificate = tmp_path / "recovered-poster.json"
    recovered = _poster(
        checkpoint_path=checkpoint, on_progress=progress, certificate=str(certificate),
    )
    assert recovered["certificate_digest"]
    exported = json.loads(certificate.read_text(encoding="utf-8"))
    assert _recovery_records(exported) == _recovery_records(_report())
    assert completions == [(0, 0), (1, 0), (0, 1), (1, 1)]
    assert [tile["frames"] for tile in recovered["tiles"]] == [64] * 4
    assert recovered["frames_dispatched"] == 64 * 4
    assert recovered["recovered_tiles"] == 0
    for receipt, (written_at, contents) in receipts.items():
        assert receipt.stat().st_mtime_ns == written_at
        assert receipt.read_bytes() == contents
    assert len(loss) == 1
    _assert_recovery(_report(), loss[0])
    _assert_identical(uninterrupted["rgba"], recovered["rgba"], "poster", tmp_path)


def test_categorical_reference_recovers_ids_validity_and_colour():
    class_id = 2**53 + 1
    colour = (35, 189, 63, 255)
    classes = np.full((16, 16), class_id, dtype=np.int64)
    style = f3d.CategoricalRasterStyle({class_id: colour}, display_sampling="area_majority")
    camera = {"origin": (0, 20, 0), "look_at": (0, 0, 0), "up": (0, 0, -1), "half_height": 4}

    def render():
        return f3d.hybrid_render_terrain_reference(
            np.zeros(classes.shape, dtype=np.float32), 4, 4, camera,
            camera_model="orthographic", min_frames=2, max_frames=2, spp=1,
            categorical_albedo=(classes, style), categorical_unlit=True,
        )

    before = render()
    assert before["class_valid"].all()
    np.testing.assert_array_equal(before["class_id"], class_id)
    np.testing.assert_array_equal(before["rgba"], np.broadcast_to(colour, (4, 4, 4)))
    event = f3d._forge3d._test_destroy_terrain_device()
    after = render()
    for key in ("rgba", "class_id", "class_valid"):
        np.testing.assert_array_equal(after[key], before[key])
    report = _report()
    assert json.loads(report["inputs"]["categorical_sampling"])["source_ids"] == [class_id]
    _assert_recovery(report, event)


def test_failed_tile_attempt_keeps_last_verified_frame_and_omits_passes(tmp_path):
    mesh = {
        "mesh_vertices": np.array([(-2, -1, -2), (2, -1, -2), (0, -1, 2)], dtype=np.float32),
        "mesh_indices": np.array([(0, 1, 2)], dtype=np.uint32),
    }
    uninterrupted = _poster(**mesh)
    uninterrupted_report = _report()
    loss = []
    completions = []

    def progress(update):
        if update.tile_complete:
            completions.append(update.tile)
        elif update.tile == (0, 1) and update.completed_frames == 8 and not loss:
            assert update.checkpoint_path.is_file()
            loss.append(f3d._forge3d._test_destroy_terrain_device())

    cache_path = tmp_path / "frames-cache"
    with pytest.warns(RuntimeWarning, match="cache bypassed"):
        recovered = _poster(
            checkpoint_path=tmp_path / "tiles", checkpoint_every=8, on_progress=progress,
            cache=str(cache_path), **mesh,
        )
    assert not cache_path.exists()
    assert completions == [(0, 0), (1, 0), (0, 1), (1, 1)]
    assert recovered["tiles"][2]["resume_frame"] == 8
    assert recovered["frames_dispatched"] == 64 * 4 - 8
    report = _report()
    assert [gpu_pass["label"] for gpu_pass in report["passes"]] == [
        gpu_pass["label"] for gpu_pass in uninterrupted_report["passes"]
    ]
    _assert_recovery(report, loss[0])
    _assert_identical(uninterrupted["rgba"], recovered["rgba"], "in-flight-poster", tmp_path)


def test_recovery_readmits_the_deterministic_device():
    # Deterministic policy is latched at first device creation. Both
    # generations of this admission test live in one child Python process.
    env = dict(os.environ, FORGE3D_DETERMINISTIC="1", WGPU_BACKENDS="vulkan")
    env.pop("FORGE3D_DETERMINISTIC_ALLOW_SOFTWARE", None)
    program = textwrap.dedent("""\
        import json
        import forge3d as f3d
        native = f3d._forge3d
        old = f3d.Session()
        assert old.device_type in {"DiscreteGpu", "IntegratedGpu"}
        info = native.engine_info()
        probe = native.determinism_probe()
        assert probe["status"] == "ok"
        jitter = native.dd_jitter_demo()
        destroy = native._test_destroy_terrain_device
        first = destroy()
        assert native.engine_info() == info
        assert native.determinism_probe() == probe
        new = f3d.Session()
        assert new.info() == old.info()
        recovered_jitter = native.dd_jitter_demo()
        report = json.loads(recovered_jitter.pop("certificate_json"))
        jitter.pop("certificate_json")
        assert recovered_jitter == jitter
        assert report["adapter"]["device"] == first["adapter"]
        assert report["adapter"]["backend"] == first["backend"]
        transitions = [(row["kind"], row["name"]) for row in report["degradations"]
                       if row["kind"] in {"device_lost", "device_recovered"}]
        generation = first["generation"]
        assert transitions == [("device_lost", str(generation)),
                               ("device_recovered", str(generation + 1))]
        assert report["inputs"]["gpu_device_generation"] == str(generation + 1)
        second = destroy()
        assert first["deterministic_canaries_passed"]
        assert second["deterministic_canaries_passed"]
        assert second["generation"] == first["generation"] + 1
        print(json.dumps([first, second]))
        print(json.dumps({"arithmetic": probe["probe_sha256"], "raster": probe["raster_sha256"],
                          "jitter": jitter["dd_hash_a"], "transitions": transitions}))
    """)
    subprocess.run([sys.executable, "-c", program], env=env, check=True)


def test_pre_loss_terrain_renderer_rejects_gpu_work():
    session = f3d.Session(backend="vulkan")
    renderer = f3d.TerrainRenderer(session)
    event = f3d._forge3d._test_destroy_terrain_device()
    assert event["reason"] == "Destroyed"
    assert f3d.Session(backend="vulkan").info() == session.info()
    with pytest.raises(RuntimeError) as stale_renderer:
        renderer.set_lights([])
    assert stale_renderer.value.code == "stale_device_generation"
