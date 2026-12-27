"""Shared packed stores must never expose an in-progress publication."""

import json
import multiprocessing
import os
from contextlib import nullcontext
from pathlib import Path

import pytest

from forge3d import anamnesis as an


def _spawn_context(monkeypatch):
    # Spawn copies sys.path, including paths added by unrelated collected tests.
    # Give the child the same package root as the parent's cache module.
    monkeypatch.syspath_prepend(str(Path(an.__file__).resolve().parents[1]))
    return multiprocessing.get_context("spawn")


def _package_origin(pipe):
    import forge3d

    with pipe:
        pipe.send(Path(forge3d.__file__).resolve())


def test_spawned_cache_worker_loads_the_parent_package(tmp_path, monkeypatch):
    import forge3d

    # Collection in another test can leave a source package first on sys.path.
    shadow = tmp_path / "forge3d"
    shadow.mkdir()
    (shadow / "__init__.py").write_text(
        "from types import SimpleNamespace\n"
        'anamnesis = SimpleNamespace(_Store=SimpleNamespace(INDEX="index", DATA="data"))\n',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    ctx = _spawn_context(monkeypatch)
    parent, child = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=_package_origin, args=(child,))
    worker.start()
    child.close()
    try:
        assert parent.poll(30), "child never reported its Forge3D package"
        assert parent.recv() == Path(forge3d.__file__).resolve()
        worker.join(30)
        assert worker.exitcode == 0
    finally:
        parent.close()
        if worker.is_alive():
            worker.terminate()
            worker.join(10)


def _reader(root, key, backend, pipe):
    import forge3d

    pipe.send("ready")
    assert pipe.recv() == "read"
    if backend == "native":
        blob = forge3d.anamnesis_store_get(root, key, an._DEFAULT_MAX_BYTES)
    else:
        hit = an._Store(root, an._DEFAULT_MAX_BYTES, True).get(key)
        blob = hit[0] if hit else None
    pipe.send(blob)
    pipe.close()


@pytest.mark.parametrize("backend", ["native", "python"])
def test_reader_waits_for_compaction_before_deciding_to_quarantine(tmp_path, monkeypatch, backend):
    # Stop a real GC exactly after it invalidates the index, before it moves
    # the surviving payload. The other process must see the new offsets.
    store = an._Store(tmp_path, an._DEFAULT_MAX_BYTES, True)
    victim, survivor = an.leaf_key(b"victim"), an.leaf_key(b"survivor")
    store.put_leaf(victim, b"victim", label="older")
    store.put_leaf(survivor, b"survivor", label="newer")
    store._active_plan_keys.add(survivor)

    ctx = _spawn_context(monkeypatch)
    parent, child = ctx.Pipe()
    reader = ctx.Process(target=_reader, args=(tmp_path, survivor, backend, child))
    reader.start()
    child.close()
    try:
        assert parent.poll(30) and parent.recv() == "ready"
        truncate = os.truncate

        def pause_at_invalid_index(path, length):
            truncate(path, length)
            if path == tmp_path / store.INDEX:
                assert path.stat().st_size == 0
                parent.send("read")
                assert not parent.poll(0.5), "reader finished inside a partial publication"

        monkeypatch.setattr(os, "truncate", pause_at_invalid_index)
        assert store.gc(store.disk_bytes() - 1) > 0
        assert parent.poll(30) and parent.recv() == b"survivor"
        reader.join(30)
        assert reader.exitcode == 0
    finally:
        parent.close()
        if reader.is_alive():
            reader.terminate()
            reader.join(10)
    assert store.verify() == {"valid": 1, "quarantined": 0, "bytes_checked": 8}
    assert not list((tmp_path / "quarantine").iterdir())


def _write_and_touch(root, worker, ready):
    import forge3d

    budget = an._DEFAULT_MAX_BYTES
    key = an.leaf_key(b"shared")
    ready.wait(timeout=60)
    if worker == 0:
        store = an._Store(root, budget, True)
        store.put_leaf(key, b"shared", label="seed")
        with store.protect_reads([]):
            for step in range(8):
                blob = bytes([worker, step])
                store.put_leaf(an.leaf_key(blob), blob, label="python")
                assert store.get(key)[0] == b"shared"
        store.flush_accesses()
    else:
        assert forge3d.anamnesis_store_put_leaf(root, b"shared", "seed", budget) == key
        for step in range(8):
            blob = bytes([worker, step])
            assert forge3d.anamnesis_store_get(root, key, budget) == b"shared"
            assert forge3d.anamnesis_store_put_leaf(root, blob, "native", budget) == an.leaf_key(blob)


def test_processes_share_hits_and_publish_each_append_once(tmp_path, monkeypatch):
    ctx = _spawn_context(monkeypatch)
    ready = ctx.Barrier(3)
    # Race first admission as well as a shared insertion, touches and appends.
    root = tmp_path / "cold"
    children = [ctx.Process(target=_write_and_touch, args=(root, worker, ready))
                for worker in (0, 1)]
    for child in children:
        child.start()
    try:
        _write_and_touch(root, 2, ready)
        for child in children:
            child.join(60)
            assert child.exitcode == 0
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                child.join(10)

    expected = [b"shared"] + [bytes([w, i]) for w in range(3) for i in range(8)]
    size = sum(map(len, expected))
    assert an.verify(root) == {"valid": len(expected), "quarantined": 0, "bytes_checked": size}
    assert (root / an._Store.DATA).stat().st_size == size
    store = an._Store(root, an._DEFAULT_MAX_BYTES, True)
    for blob in expected:
        assert store.get(an.leaf_key(blob))[0] == blob
    assert not list((root / "quarantine").iterdir())


def _contend_for_gil(root):
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
    import threading
    import forge3d

    key = forge3d.anamnesis_store_put_leaf(root, b"seed", "seed", an._DEFAULT_MAX_BYTES)
    entered = threading.Event()

    def read():
        entered.set()
        return forge3d.anamnesis_store_get(root, key, an._DEFAULT_MAX_BYTES)

    # The waiting extension must let this Python thread release its handle.
    with ThreadPoolExecutor(max_workers=1) as pool:
        with an.lock_store(root):
            result = pool.submit(read)
            assert entered.wait(10)
            with pytest.raises(FutureTimeoutError):
                result.result(0.25)
        assert result.result(10) == b"seed"


def test_native_wait_does_not_hold_the_gil(tmp_path, monkeypatch):
    # Bound a regression that would otherwise hang the whole test runner.
    child = _spawn_context(monkeypatch).Process(target=_contend_for_gil, args=(tmp_path,))
    child.start()
    try:
        child.join(60)
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.terminate()
            child.join(10)


def test_protected_hits_dont_reopen_pack_after_external_eviction(tmp_path, monkeypatch):
    store = an._Store(tmp_path, an._DEFAULT_MAX_BYTES, True)
    key = an.leaf_key(b"seed")
    store.put_leaf(key, b"seed", label="test")
    with store.protect_reads([key]), store.prefetch_reads([key]):
        an._Store(tmp_path, an._DEFAULT_MAX_BYTES, True).gc(0)
        with monkeypatch.context() as patch:
            patch.setattr(an, "lock_store", lambda root: pytest.fail("unexpected disk access"))
            assert store.get(key)[0] == b"seed"
    assert store.get(key) is None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires inherited Unix descriptors")
def test_forked_child_does_not_keep_another_threads_lock(tmp_path):
    import fcntl
    import threading
    from concurrent.futures import ThreadPoolExecutor

    acquired, release = threading.Event(), threading.Event()

    def owner():
        with an.lock_store(tmp_path):
            acquired.set()
            assert release.wait(30)

    ctx = multiprocessing.get_context("fork")
    stop = ctx.Event()
    child = ctx.Process(target=stop.wait, args=(30,))
    with ThreadPoolExecutor(1) as pool:
        held = pool.submit(owner)
        try:
            assert acquired.wait(10)
            child.start()
            release.set()
            held.result(10)
            # A second open description must acquire immediately while the
            # child still has its copy of the first one. Never block CI here.
            fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                assert child.is_alive()
            finally:
                os.close(fd)
        finally:
            release.set()
            stop.set()
            if child.pid is not None:
                child.join(10)
                if child.is_alive():
                    child.terminate()
                    child.join(10)
    assert child.exitcode == 0


def test_native_clock_update_reuses_python_payload_segments(tmp_path, monkeypatch):
    import forge3d

    store = an._Store(tmp_path, an._DEFAULT_MAX_BYTES, True)
    key = an.leaf_key(b"seed")
    store.put_leaf(key, b"seed", label="test")
    # Force a real native edit even on a same-millisecond hit, and a
    # distinct mtime even on filesystems with coarse timestamps.
    index = tmp_path / store.INDEX
    records = json.loads(index.read_bytes())
    records["entries"][key]["metadata"]["last_access_unix_ms"] = 1_000_000_000_000
    index.write_text(json.dumps(records, separators=(",", ":")), encoding="utf-8")
    os.utime(index, (1, 1))
    assert store.get(key)[0] == b"seed"
    payload = store._data
    signature = store._signature
    assert forge3d.anamnesis_store_get(tmp_path, key, store.max_bytes) == b"seed"
    assert store._packed_signature() != signature
    read = Path.read_bytes

    def check(path):
        assert path != tmp_path / store.DATA, "clock update reread the entire payload"
        return read(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", check)
        store.put_leaf(an.leaf_key(b"next"), b"next", label="test")
        assert store._data is payload
        assert store.get(key)[0] == b"seed"
    assert store.verify() == {"valid": 2, "quarantined": 0, "bytes_checked": 8}


@pytest.mark.parametrize("source", ["resident", "preload"])
def test_foreign_appends_read_only_the_new_payload(tmp_path, monkeypatch, source):
    store = an._Store(tmp_path, an._DEFAULT_MAX_BYTES, True)
    seed = b"S" * 65536
    store.put_leaf(an.leaf_key(seed), seed, label="seed")
    writer = an._Store(tmp_path, store.max_bytes, True)
    data = tmp_path / store.DATA
    reads = []
    original = Path.open

    def observe(path, mode="r", *args, **kwargs):
        stream = original(path, mode, *args, **kwargs)
        if path == data and mode == "rb":
            read = stream.read

            def counted(*args):
                start = stream.tell()
                result = read(*args)
                reads.append((start, len(result)))
                return result

            stream.read = counted
        return stream

    with an._preload_packed_store(tmp_path) if source == "preload" else nullcontext():
        if source == "preload":
            assert an._PACKED_PRELOADS.pending[os.path.abspath(tmp_path)].result() is not None
        writer.put_leaf(an.leaf_key(b"first"), b"first", label="other")
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", observe)
            if source == "preload":
                store = an._Store(tmp_path, store.max_bytes, True)
            with store.protect_reads([]):
                store.put_leaf(an.leaf_key(b"ours"), b"ours", label="local")
                writer.put_leaf(an.leaf_key(b"second"), b"second", label="other")
                store.put_leaf(an.leaf_key(b"last"), b"last", label="local")
        assert reads == [(len(seed), 5), (len(seed) + 5, 4), (len(seed) + 9, 6)]
        reads.clear()
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", observe)
            assert store.verify()["valid"] == 5
        # Verification checks each live range in the reused prefix once.
        assert sorted(reads) == [(0, len(seed)), (len(seed), 5), (len(seed) + 5, 4)]
        for blob in (seed, b"first", b"ours", b"second", b"last"):
            assert store.get(an.leaf_key(blob))[0] == blob
    assert an._Store(tmp_path, store.max_bytes, True).verify() == {
        "valid": 5, "quarantined": 0, "bytes_checked": len(seed) + 19,
    }


def test_verify_skips_records_evicted_to_reserve_quarantine_space(tmp_path):
    store = an._Store(tmp_path, an._DEFAULT_MAX_BYTES, True)
    store.put_leaf(an.leaf_key(b"seed"), b"seed", label="first")
    other = b"x" * (2 * store._index_bytes())
    store.put_leaf(an.leaf_key(other), other, label="later")
    (tmp_path / "quarantine" / "prior").write_bytes(b"old")
    (tmp_path / store.DATA).write_bytes(b"bad!" + other)
    store = an._Store(tmp_path, store.disk_bytes(), True)
    # Reserving the first packet's directory entry evicts the later key.
    assert store.verify() == {"valid": 0, "quarantined": 1, "bytes_checked": 4}
    assert not store.entries()
    assert store.disk_bytes() <= store.max_bytes


def test_short_tail_read_is_retried_without_quarantine(tmp_path, monkeypatch):
    from io import BytesIO

    reader = an._Store(tmp_path, an._DEFAULT_MAX_BYTES, True)
    reader.put_leaf(an.leaf_key(b"seed"), b"seed", label="seed")
    writer = an._Store(tmp_path, reader.max_bytes, True)
    key = an.leaf_key(b"tail")
    writer.put_leaf(key, b"tail", label="other")
    original = Path.open

    def short(path, mode="r", *args, **kwargs):
        if path == tmp_path / reader.DATA and mode == "rb":
            return BytesIO(b"seedta")
        return original(path, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", short)
        with pytest.raises(OSError, match="short read"):
            reader.get(key)
    assert reader.get(key)[0] == b"tail"
    assert not list((tmp_path / "quarantine").iterdir())


@pytest.mark.parametrize("operation", ["get", "verify", "gc", "prefetch"])
def test_foreign_repair_then_append_does_not_restore_stale_corruption(tmp_path, operation):
    seed = an._Store(tmp_path, an._DEFAULT_MAX_BYTES, True)
    key = an.leaf_key(b"good")
    seed.put_leaf(key, b"good", label="seed")
    data = tmp_path / seed.DATA
    data.write_bytes(b"bad!")
    reader = an._Store(tmp_path, seed.max_bytes, True)
    writer = an._Store(tmp_path, seed.max_bytes, True)
    assert writer.get(key) is None
    writer.put_leaf(key, b"good", label="seed")
    writer.put_leaf(an.leaf_key(b"tail"), b"tail", label="new")
    # The repaired record has its old key, digest, length and offset.
    assert data.read_bytes() == b"goodtail"
    if operation == "verify":
        assert reader.verify() == {"valid": 2, "quarantined": 0, "bytes_checked": 8}
    elif operation == "gc":
        reader._active_plan_keys.add(key)
        assert reader.gc(reader.disk_bytes() - 1) > 0
        assert data.read_bytes() == b"good"
    elif operation == "prefetch":
        with reader.protect_reads([key]), reader.prefetch_reads([key]):
            assert reader.get(key)[0] == b"good"
    assert reader.get(key)[0] == b"good"
    assert an._Store(tmp_path, seed.max_bytes, True).get(key)[0] == b"good"


def test_growth_after_reclaiming_orphan_tail_reloads_old_range(tmp_path):
    store = an._Store(tmp_path, an._DEFAULT_MAX_BYTES, True)
    seed = an.leaf_key(b"seed")
    store.put_leaf(seed, b"seed", label="seed")
    data = tmp_path / store.DATA
    # A writer died after appending bytes, before publishing its index.
    with data.open("ab") as stream:
        stream.write(b"orphan")
    reader = an._Store(tmp_path, store.max_bytes, True)
    writer = an._Store(tmp_path, store.max_bytes, True)
    with writer._transaction():
        writer._rewrite(writer._records)
    replacement = b"new long record"
    key = an.leaf_key(replacement)
    writer.put_leaf(key, replacement, label="new")
    assert data.stat().st_size > len(reader._data)
    assert reader.get(key)[0] == replacement
    assert reader.get(seed)[0] == b"seed"
    assert not list((tmp_path / "quarantine").iterdir())


@pytest.mark.parametrize("filename", [an._Store.INDEX, an._Store.DATA])
def test_transient_refresh_failure_does_not_quarantine_valid_data(tmp_path, monkeypatch, filename):
    import errno

    store = an._Store(tmp_path, an._DEFAULT_MAX_BYTES, True)
    key = an.leaf_key(b"original")
    store.put_leaf(key, b"original", label="test")
    other = an._Store(tmp_path, store.max_bytes, True)
    other.put_leaf(an.leaf_key(b"new"), b"new", label="test")
    original = Path.open

    def fail_once(path, *args, **kwargs):
        if path == tmp_path / filename:
            raise OSError(errno.EMFILE, "temporary descriptor exhaustion")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", fail_once)
        with pytest.raises(OSError, match="temporary descriptor exhaustion"):
            store.get(key)
    assert store.get(key)[0] == b"original"
    assert store.get(an.leaf_key(b"new"))[0] == b"new"
    assert not list((tmp_path / "quarantine").iterdir())


def test_open_joins_finishing_preload_before_taking_directory_lock(tmp_path, monkeypatch):
    from concurrent.futures import Future

    seed = an._Store(tmp_path, an._DEFAULT_MAX_BYTES, True)
    key = an.leaf_key(b"seed")
    seed.put_leaf(key, b"seed", label="test")
    snapshot = an._load_packed_snapshot(tmp_path)
    assert snapshot is not None

    class FinishingRead(Future):
        # Model the gap between the preload closing its handle and the
        # executor publishing the return value.
        def result(self, timeout=None):
            if not self.done():
                self.set_result(snapshot)
            return super().result(timeout)

    pending = FinishingRead()
    lock, read = an.lock_store, Path.read_bytes

    def checked_lock(root):
        assert pending.done(), "joining a blocked preload inside the lock can deadlock"
        return lock(root)

    def checked_read(path):
        assert path.name not in (seed.INDEX, seed.DATA), "preloaded files were read twice"
        return read(path)

    monkeypatch.setattr(an._PACKED_PRELOADS, "pending", {os.path.abspath(tmp_path): pending}, raising=False)
    monkeypatch.setattr(an, "lock_store", checked_lock)
    monkeypatch.setattr(Path, "read_bytes", checked_read)
    assert an._Store(tmp_path, seed.max_bytes, True).get(key)[0] == b"seed"


@pytest.mark.parametrize("source", ["resident", "preload"])
def test_same_size_compaction_reloads_relocated_payload(tmp_path, monkeypatch, source):
    store = an._Store(tmp_path, an._DEFAULT_MAX_BYTES, True)
    a, b, c, d = (an.leaf_key(blob) for blob in (b"A", b"B", b"C", b"D"))
    for key, blob in ((a, b"A"), (b, b"B"), (c, b"C")):
        store.put_leaf(key, blob, label="seed")
    old = store._signature
    with an._preload_packed_store(tmp_path) if source == "preload" else nullcontext():
        if source == "preload":
            assert an._PACKED_PRELOADS.pending[os.path.abspath(tmp_path)].result()[0] == old

        writer = an._Store(tmp_path, store.max_bytes, True)
        writer._active_plan_keys = {b, c}
        assert writer.gc(writer.disk_bytes() - 1) > 0
        writer.put_leaf(d, b"D", label="longer label changes the index size")
        data = tmp_path / store.DATA
        assert data.read_bytes() == b"BCD"
        assert writer._signature.index.size != old.index.size

        # Model a same-tick, same-size rewrite. The index is visibly new,
        # but neither the resident bytes nor a speculative copy are current.
        original = an._file_signature
        monkeypatch.setattr(an, "_file_signature", lambda path: old.data if path == data else original(path))
        if source == "preload":
            store = an._Store(tmp_path, store.max_bytes, True)
        store._active_plan_keys = {c, d}
        assert store.gc(store.disk_bytes() - 1) > 0
        assert data.read_bytes() == b"CD"
    assert an.verify(tmp_path) == {"valid": 2, "quarantined": 0, "bytes_checked": 2}
    assert not list((tmp_path / "quarantine").iterdir())


@pytest.mark.parametrize("operation", ["explain", "verify", "verify_python"])
def test_diagnostics_preserve_store_larger_than_default(tmp_path, monkeypatch, operation):
    store = an._Store(tmp_path, an._DEFAULT_MAX_BYTES, True)
    key = an.leaf_key(b"cached")
    store.put_leaf(key, b"cached", label="seed")
    manifest = json.dumps({"entries": {"frame": key}}).encode()
    store.write_control(an._LAST_MANIFEST, manifest)
    paths = [tmp_path / name for name in (store.DATA, store.INDEX, an._LAST_MANIFEST)]
    saved = [path.read_bytes() for path in paths]
    # Model a cache created with a larger explicit render budget, without
    # needing multi-gigabyte fixtures. Any eviction also drops the manifest.
    monkeypatch.setattr(an, "_DEFAULT_MAX_BYTES", store.disk_bytes() - 1)
    if operation == "verify_python":
        monkeypatch.setattr(an, "get_native_module", lambda: None)
    if operation == "explain":
        assert an.explain(key, tmp_path)["kind"] == "leaf"
    else:
        assert an.verify(tmp_path) == {"valid": 1, "quarantined": 0, "bytes_checked": 6}
    assert [path.read_bytes() for path in paths] == saved


@pytest.mark.parametrize("target", ["partial", "zero"])
def test_python_gc_reports_bytes_reclaimed_at_the_requested_target(tmp_path, monkeypatch, target):
    monkeypatch.setattr(an, "get_native_module", lambda: None)
    store = an._Store(tmp_path, an._DEFAULT_MAX_BYTES, True)
    for blob in (b"one", b"two"):
        store.put_leaf(an.leaf_key(blob), blob, label="seed")
    before = store.disk_bytes()
    removed = an.gc(0 if target == "zero" else before - 1, tmp_path)
    assert removed == before - store.disk_bytes() > 0
    assert len(an._Store(tmp_path, store.max_bytes, True).entries()) == (0 if target == "zero" else 1)


@pytest.mark.parametrize("target", [-1, 1 << 64])
def test_python_gc_rejects_out_of_range_targets_before_open(tmp_path, monkeypatch, target):
    monkeypatch.setattr(an, "get_native_module", lambda: None)
    with pytest.raises(OverflowError):
        an.gc(target, tmp_path / "cache")
    assert not (tmp_path / "cache").exists()
