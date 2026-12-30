"""Public cache publication, interruption and callback observability."""
import hashlib
import json
from pathlib import Path

import pytest

from forge3d import anamnesis as cache


def _reference(path, count):
    return cache.render_sequence(
        {"output": {"width": 64, "height": 64}}, range(count), path,
        reference_only=True, capabilities={"backend": "cpu"},
    )


def test_cold_store_batches_without_changing_results(tmp_path, monkeypatch):
    root = tmp_path / "store"
    direct = _reference(None, 70)
    opened = []
    original = Path.open

    def observe(path, mode="r", *args, **kwargs):
        if path.parent == root and path.name == cache._Store.DATA and mode == "ab":
            opened.append(path.name)
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe)
    cold = _reference(root, 70)
    writes = len(cold.observed_recompute)
    assert writes > 256
    assert 1 < len(opened) <= 1 + (writes - 1 + 127) // 128
    opened.clear()
    warm = _reference(root, 70)
    assert not opened
    assert direct.frame_blobs == cold.frame_blobs == warm.frame_blobs
    assert cold.pass_keys == warm.pass_keys
    assert cold.predicted_recompute == cold.observed_recompute
    assert warm.predicted_recompute == warm.observed_recompute == []
    verification = cache.verify(root)
    assert verification["valid"] == writes
    assert verification["quarantined"] == 0


def test_extending_a_reference_sequence_batches_new_passes(tmp_path, monkeypatch):
    root = tmp_path / "store"
    first = _reference(root, 3)
    opened = []
    original = Path.open

    def observe(path, mode="r", *args, **kwargs):
        if path.parent == root and path.name == cache._Store.DATA and mode == "ab":
            opened.append(path.name)
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe)
    extended = _reference(root, 70)
    writes = len(extended.observed_recompute)
    assert writes > 256
    assert 1 < len(opened) <= (writes + 127) // 128
    assert extended.prediction_matches
    assert extended.frame_blobs == _reference(None, 70).frame_blobs
    assert extended.frame_blobs[:3] == first.frame_blobs
    assert not _reference(root, 70).observed_recompute
    assert cache.verify(root)["valid"] == len(extended.pass_keys)


def test_incremental_reference_with_extra_work_still_publishes_each_pass(tmp_path, monkeypatch):
    root = tmp_path / "store"
    options = dict(reference_only=True, reference_work_factor=1, capabilities={"backend": "cpu"})
    cache.render_sequence({}, range(2), root, **options)
    original = Path.open
    appends = 0

    def observe(path, mode="r", *args, **kwargs):
        nonlocal appends
        if path == root / cache._Store.DATA and mode == "ab":
            appends += 1
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe)
    result = cache.render_sequence({}, range(5), root, **options)
    assert appends == len(result.observed_recompute) > 1
    assert result.frame_blobs == cache.render_sequence({}, range(5), None, **options).frame_blobs


def test_interrupted_reference_extension_keeps_the_completed_tail(tmp_path, monkeypatch):
    root = tmp_path / "store"
    first = _reference(root, 2)
    original = cache._execute_reference
    completed = 0

    def interrupt(*args, **kwargs):
        nonlocal completed
        if completed in (1, 63, 127, 128, 129, 137):
            # Inspect the live bytes before cleanup or exception unwinding.
            records = json.loads((root / cache._Store.INDEX).read_bytes())["entries"]
            assert len(records) == len(first.pass_keys) + completed
            last = records[next(reversed(records))]
            payload = (root / cache._Store.DATA).read_bytes()[last["offset"]:]
            assert len(payload) == last["length"]
            assert hashlib.sha256(payload).hexdigest() == last["metadata"]["self_hash"]
        if completed == 137:
            raise RuntimeError("interrupted extension")
        blob = original(*args, **kwargs)
        completed += 1
        return blob

    with monkeypatch.context() as patch:
        patch.setattr(cache, "_execute_reference", interrupt)
        with pytest.raises(RuntimeError, match="interrupted extension"):
            _reference(root, 40)
    assert cache.verify(root)["valid"] == len(first.pass_keys) + completed
    assert _reference(root, 40).frame_blobs == _reference(None, 40).frame_blobs


def test_reference_window_detects_a_changed_index_before_releasing_lock(tmp_path, monkeypatch):
    root = tmp_path / "store"
    _reference(root, 2)
    original = cache._ReferenceFiles.finish

    def interfere(files):
        # Simulate an uncoordinated writer between close and the final check.
        with (root / cache._Store.INDEX).open("ab") as stream:
            stream.write(b" ")
        original(files)

    with monkeypatch.context() as patch:
        patch.setattr(cache._ReferenceFiles, "finish", interfere)
        with pytest.raises(RuntimeError, match="packed store changed"):
            _reference(root, 4)
    assert not (root / cache._LAST_MANIFEST).exists()
    assert _reference(root, 4).frame_blobs == _reference(None, 4).frame_blobs
    assert not _reference(root, 4).observed_recompute


def test_interrupted_calculation_keeps_every_completed_pass(tmp_path, monkeypatch):
    root = tmp_path / "store"
    original = cache._execute_reference
    completed = 0

    def interrupt(*args, **kwargs):
        nonlocal completed
        if completed == 17:
            raise RuntimeError("interrupted calculation")
        blob = original(*args, **kwargs)
        completed += 1
        return blob

    with monkeypatch.context() as patch:
        patch.setattr(cache, "_execute_reference", interrupt)
        with pytest.raises(RuntimeError, match="interrupted calculation"):
            _reference(root, 5)
    assert not (root / cache._LAST_MANIFEST).exists()
    assert cache.verify(root)["valid"] == completed
    assert _reference(root, 5).frame_blobs == _reference(None, 5).frame_blobs


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("extend", [False, True])
def test_failed_index_append_retries_without_a_stale_manifest(tmp_path, monkeypatch, partial, extend):
    root = tmp_path / "store"
    manifest = root / cache._LAST_MANIFEST
    count = 40 if extend else 12
    if extend:
        _reference(root, 2)
        assert manifest.exists()
    original = Path.open
    appends = 0

    def interrupt(path, mode="r", *args, **kwargs):
        nonlocal appends
        if path == root / cache._Store.INDEX and mode == "r+b":
            appends += 1
            if appends == 2:
                if partial:
                    # The data has landed and a prefix of the new index has
                    # overwritten its closing braces when the writer fails.
                    with original(path, mode, *args, **kwargs) as stream:
                        stream.seek(-2, 2)
                        stream.write(b',"incomplete":{')
                raise OSError("interrupted packed index write")
        return original(path, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", interrupt)
        with pytest.raises(OSError, match="interrupted packed index write"):
            _reference(root, count)
    assert not manifest.exists()
    assert _reference(root, count).frame_blobs == _reference(None, count).frame_blobs
    assert not _reference(root, count).observed_recompute
    assert cache.verify(root)["quarantined"] == 0


@pytest.mark.parametrize("structured", [False, True])
def test_external_callback_can_still_observe_preceding_passes(tmp_path, structured):
    root = tmp_path / "external"
    seen = []

    def external(recipe, frame, inputs=None):
        entries = json.loads((root / cache._Store.INDEX).read_bytes())["entries"]
        seen.append(len(entries))
        return bytes([frame])

    if structured:
        options = dict(
            pass_executors={"frame.output": external},
            pass_executor_fingerprints={"frame.output": b"external"},
            pass_executor_contexts={"frame.output": b"transparent"},
        )
    else:
        options = dict(
            render_frame=external, render_frame_fingerprint=b"external",
            render_frame_context=b"transparent",
        )
    cache.render_sequence(
        {}, range(3), root, capabilities={"backend": "cpu"}, reference_only=True,
        **options,
    )
    assert 0 < seen[0] < seen[1] < seen[2]
    seen.clear()
    cache.render_sequence(
        {}, range(6), root, capabilities={"backend": "cpu"}, reference_only=True,
        **options,
    )
    assert len(seen) == 3
    assert 0 < seen[0] < seen[1] < seen[2]
