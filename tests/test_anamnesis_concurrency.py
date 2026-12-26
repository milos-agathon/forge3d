"""Shared packed stores must never expose an in-progress publication."""

import multiprocessing
import os

import pytest

from forge3d import anamnesis as an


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

    ctx = multiprocessing.get_context("spawn")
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


def test_processes_share_hits_and_publish_each_append_once(tmp_path):
    ctx = multiprocessing.get_context("spawn")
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


def test_native_wait_does_not_hold_the_gil(tmp_path):
    # Bound a regression that would otherwise hang the whole test runner.
    child = multiprocessing.get_context("spawn").Process(target=_contend_for_gil, args=(tmp_path,))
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
