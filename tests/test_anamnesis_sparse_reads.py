"""Bound payload I/O when reopening a handful of verified frames from a large pack."""
from pathlib import Path

import pytest

from forge3d import anamnesis as an


def _seed(root):
    store = an._Store(root, 2**24, True)
    entries = {}
    for value in range(12):
        data = bytes([value]) * 4096
        key = an.leaf_key(data)
        store.put_leaf(key, data, label="test.reopen")
        entries[key] = data
    return entries


def _payload_reads(monkeypatch, path):
    reads = []
    original = Path.open

    class Reader:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.stream.close()

        def seek(self, offset):
            return self.stream.seek(offset)

        def read(self, size=-1):
            start = self.stream.tell()
            result = self.stream.read(size)
            reads.append((start, len(result)))
            return result

    def track(self, mode="r", *args, **kwargs):
        stream = original(self, mode, *args, **kwargs)
        return Reader(stream) if self == path and mode == "rb" else stream

    monkeypatch.setattr(Path, "open", track)
    return reads


@pytest.mark.parametrize("preload", [False, True])
def test_reopen_reads_only_requested_payloads(tmp_path, monkeypatch, preload):
    entries = _seed(tmp_path)
    keys = list(entries)
    monkeypatch.setattr(an, "_EAGER_PAYLOAD_LIMIT", 1024, raising=False)
    reads = _payload_reads(monkeypatch, tmp_path / an._Store.DATA)
    with an._preload_packed_store(tmp_path if preload else None, single_frame=True):
        store = an._Store(tmp_path, 2**24, True)
    selected = [keys[11], keys[2], keys[11]]
    with store.protect_reads(selected), store.prefetch_reads(selected):
        for key in selected:
            assert store.get(key)[0] == entries[key]
    assert sorted(reads) == [(2 * 4096, 4096), (11 * 4096, 4096)]
    assert store._resident_keys == set(entries)


def test_sequence_preload_still_reads_whole_pack_in_worker(tmp_path, monkeypatch):
    entries = _seed(tmp_path)
    monkeypatch.setattr(an, "_EAGER_PAYLOAD_LIMIT", 1024, raising=False)
    reads = _payload_reads(monkeypatch, tmp_path / an._Store.DATA)
    with an._preload_packed_store(tmp_path):
        pending = an._PACKED_PRELOADS.pending[str(tmp_path)]
        assert pending.result() is not None
        assert reads == [(0, 4096 * len(entries))]
        store = an._Store(tmp_path, 2**24, True)
    assert store.verify()["valid"] == len(entries)
    assert len(reads) == 1


def test_partial_reopen_preserves_unread_payloads_on_append_and_verify(tmp_path, monkeypatch):
    entries = _seed(tmp_path)
    monkeypatch.setattr(an, "_EAGER_PAYLOAD_LIMIT", 1024, raising=False)
    store = an._Store(tmp_path, 2**24, True)
    key = next(iter(entries))
    with store.protect_reads([key]), store.prefetch_reads([key]):
        assert store.get(key)[0] == entries[key]
        data = b"another entry"
        store.put_leaf(an.leaf_key(data), data, label="test.append")
    entries[an.leaf_key(data)] = data
    reopened = an._Store(tmp_path, 2**24, True)
    result = reopened.verify()
    assert result["quarantined"] == 0
    assert result["valid"] == len(entries)
    for key, blob in entries.items():
        assert reopened.get(key)[0] == blob


def test_bad_sparse_payload_is_quarantined_without_losing_neighbors(tmp_path, monkeypatch):
    entries = _seed(tmp_path)
    key = next(iter(entries))
    with (tmp_path / an._Store.DATA).open("r+b") as stream:
        stream.write(b"!")
    monkeypatch.setattr(an, "_EAGER_PAYLOAD_LIMIT", 1024, raising=False)
    store = an._Store(tmp_path, 2**24, True)
    with store.protect_reads([key]), store.prefetch_reads([key]):
        assert store.get(key) is None
    del entries[key]
    assert store._resident_keys == set(entries)
    assert any((tmp_path / "quarantine").iterdir())
    assert all(store.get(k)[0] == v for k, v in entries.items())


def test_partial_reopen_refuses_a_mixed_snapshot(tmp_path, monkeypatch):
    entries = _seed(tmp_path)
    monkeypatch.setattr(an, "_EAGER_PAYLOAD_LIMIT", 1024, raising=False)
    store = an._Store(tmp_path, 2**24, True)
    first, second = list(entries)[:2]
    original = store._read_entry

    def changed(key, *args):
        result = original(key, *args)
        if key == first:
            # Simulate another writer appending as this prefetch reads.
            with (tmp_path / an._Store.DATA).open("ab") as stream:
                stream.write(b"more")
        return result

    monkeypatch.setattr(store, "_read_entry", changed)
    with pytest.raises(RuntimeError, match="packed store changed"):
        with store.protect_reads([first, second]), store.prefetch_reads([first, second]):
            pytest.fail("the changed snapshot should not be published")
    assert not store._memory_entries
    assert not any((tmp_path / "quarantine").iterdir())


def test_dense_reopen_uses_single_read_and_keeps_trailing_bytes(tmp_path, monkeypatch):
    entries = _seed(tmp_path)
    path = tmp_path / an._Store.DATA
    # Crash residue beyond the last indexed byte is part of the footprint.
    with path.open("ab") as stream:
        stream.write(b"tail")
    monkeypatch.setattr(an, "_EAGER_PAYLOAD_LIMIT", 1024, raising=False)
    reads = _payload_reads(monkeypatch, path)
    store = an._Store(tmp_path, 2**24, True)
    with store.protect_reads(entries), store.prefetch_reads(entries):
        for key, blob in entries.items():
            assert store.get(key)[0] == blob
    assert reads == [(0, 4096 * len(entries) + 4)]
    assert len(store._data) == path.stat().st_size


def _seed_sequence(tmp_path, monkeypatch):
    from collections import OrderedDict

    calls = []

    def render(recipe, frame):
        calls.append(frame)
        return bytes([frame]) * 4096

    kwargs = dict(
        recipe={"layers": []},
        cache=tmp_path,
        capabilities={"backend": "offline", "granted": [], "limits": {}},
        render_frame=render,
        render_frame_fingerprint=b"static-test-renderer",
        render_frame_context=b"4096-byte-payload",
    )
    monkeypatch.setattr(an, "_STORE_POOL", OrderedDict())
    monkeypatch.setattr(an, "_EAGER_PAYLOAD_LIMIT", 1024, raising=False)
    initial = an.render_sequence(**kwargs, frames=range(12))
    assert calls == list(range(12))
    an._STORE_POOL.clear()
    calls.clear()
    return kwargs, initial, calls


def test_reopen_one_frame_preserves_prediction_and_skips_renderer(tmp_path, monkeypatch):
    kwargs, initial, calls = _seed_sequence(tmp_path, monkeypatch)
    reads = _payload_reads(monkeypatch, tmp_path / an._Store.DATA)
    for _ in range(2):
        hit = an.render_sequence(**kwargs, frames=[9])
        assert hit.frame_blobs == [initial.frame_blobs[9]]
        assert hit.predicted_recompute == hit.observed_recompute == []
    assert not calls
    assert [length for _, length in reads] == [4096]


def test_public_dense_sequence_reopens_payload_once(tmp_path, monkeypatch):
    kwargs, initial, calls = _seed_sequence(tmp_path, monkeypatch)
    path = tmp_path / an._Store.DATA
    tracked_open = Path.open
    opens = []

    def track(file, mode="r", *args, **kwargs):
        if file == path and mode == "rb":
            opens.append(mode)
        return tracked_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track)
    result = an.render_sequence(**kwargs, frames=range(12))
    assert result.frame_blobs == initial.frame_blobs
    assert result.predicted_recompute == result.observed_recompute == []
    assert opens == ["rb"]
    assert calls == []


def test_sparse_sequence_owns_verified_bytes_before_eviction(tmp_path, monkeypatch):
    kwargs, initial, calls = _seed_sequence(tmp_path, monkeypatch)
    prefetch = an._Store.prefetch_reads
    evictions = []

    def evict_before_prefetch(store, keys, *, subset=None):
        assert subset and all(read is not None for read in subset.values())
        assert not getattr(store._locking, "held", False)
        contender = an._Store(tmp_path, 2**24, True)
        contender.gc(0)
        assert not contender.entries()
        evictions.append(True)
        return prefetch(store, keys, subset=subset)

    monkeypatch.setattr(an._Store, "prefetch_reads", evict_before_prefetch)
    result = an.render_sequence(**kwargs, frames=[9])
    assert result.frame_blobs == [initial.frame_blobs[9]]
    assert result.predicted_recompute == result.observed_recompute == []
    assert evictions == [True]
    assert calls == []
