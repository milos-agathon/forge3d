"""Publication, recovery and payload identity for the native geodata cache."""

import hashlib
import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from _loopback import bind_loopback_or_skip

from forge3d import gis
from forge3d._native import NATIVE_AVAILABLE

pytestmark = pytest.mark.skipif(not NATIVE_AVAILABLE, reason="requires the native GIS cache")


def _publish(folder, url, body, media="application/geo+json"):
    return gis.fetch_remote_geodata(
        url, cache={"cache_dir": folder, "mock_body": body, "content_type": media}
    )


@pytest.mark.parametrize("occupied", [False, True])
def test_refresh_survives_changes_of_format_and_tied_timestamps(tmp_path: Path, occupied):
    # Other users may have permission to publish in the cache root only.
    internal = tmp_path / ".forge3d-geodata"
    if occupied:
        internal.write_bytes(b"leave alone")
    url = "https://example.test/service?layer=7"
    key = hashlib.sha256(url.encode()).hexdigest()
    files = {}
    for index, suffix in enumerate(("geojson", "json", "geojson", "json")):
        body = json.dumps({"generation": index}).encode()
        media = "application/geo+json" if suffix == "geojson" else "application/json"
        result = _publish(tmp_path, url, body, media)
        files[suffix] = body
        for ext, expected in files.items():
            entry = tmp_path / f"{key}.{ext}"
            assert entry.read_bytes() == expected
            os.utime(entry, (1_700_000_000, 1_700_000_000))

        hit = gis.cache_geodata(url, tmp_path)
        assert hit["status"] == "hit"
        assert hit["cache_path"] == result["cache_path"]
        assert hit["checksum"] == result["checksum"]
        assert hit["content_type"] == media
    if occupied:
        assert internal.read_bytes() == b"leave alone"
        assert not list(tmp_path.glob("*.tmp"))


def test_newest_legacy_representation_wins_without_a_format_record(tmp_path: Path):
    url = "https://example.test/service"
    key = hashlib.sha256(url.encode()).hexdigest()
    for ext in ("json", "geojson"):
        (tmp_path / f"{key}.{ext}").write_bytes(b"{}")
    for first, last in (("geojson", "json"), ("json", "geojson")):
        os.utime(tmp_path / f"{key}.{first}", (1_600_000_000, 1_600_000_000))
        os.utime(tmp_path / f"{key}.{last}", (1_700_000_000, 1_700_000_000))
        assert Path(gis.cache_geodata(url, tmp_path)["cache_path"]).suffix == "." + last


def test_interrupted_format_switch_keeps_last_generation_and_both_bodies(tmp_path: Path):
    url = "https://example.test/service"
    original = _publish(tmp_path, url, b'{"revision":1}', "application/json")
    other = _publish(tmp_path, url, b'{"revision":2}')
    path = Path(original["cache_path"])

    # A writer stopped after the body rename and before committing its type.
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b'{"revision":3}')
    replacement.replace(path)
    hit = gis.cache_geodata(url, tmp_path)
    assert hit["cache_path"] == other["cache_path"]
    assert hit["checksum"] == other["checksum"]
    direct = gis.cache_geodata(path.name, tmp_path)
    assert direct["checksum"] == "sha256:" + hashlib.sha256(b'{"revision":3}').hexdigest()
    retry = _publish(tmp_path, url, path.read_bytes(), "application/json")
    assert gis.cache_geodata(url, tmp_path)["checksum"] == retry["checksum"] == direct["checksum"]


@pytest.mark.parametrize("operation", ["touch", "copy"])
def test_copy_or_touch_does_not_revive_a_superseded_format(tmp_path: Path, operation):
    url = "https://example.test/service"
    source = tmp_path / "source"
    old = Path(_publish(source, url, b'{"revision":1}')["cache_path"])
    current = _publish(source, url, b'{"revision":2}', "application/json")
    folder = source
    if operation == "copy":
        folder = tmp_path / "copy"
        folder.mkdir()
        for item in source.iterdir():
            if item.is_file() and item != old:
                shutil.copyfile(item, folder / item.name)
        shutil.copyfile(old, folder / old.name)

    # A backup tool can write the superseded file last, even if neither
    # representation has changed. Force that ordering on coarse filesystems.
    future = max(p.stat().st_mtime for p in folder.iterdir()) + 3600
    os.utime(folder / old.name, (future, future))
    hit = gis.cache_geodata(url, folder)
    assert hit["status"] == "hit"
    assert hit["checksum"] == current["checksum"]
    assert hit["content_type"] == current["content_type"]
    assert Path(hit["cache_path"]) == folder / Path(current["cache_path"]).name
    assert (folder / old.name).read_bytes() == b'{"revision":1}'


def test_format_change_survives_a_clock_rollback(tmp_path: Path):
    url = "https://example.test/service"
    previous = Path(_publish(tmp_path, url, b"{}")["cache_path"])
    future = previous.stat().st_mtime + 86_400
    os.utime(previous, (future, future))
    before = previous.stat().st_mtime_ns
    current = _publish(tmp_path, url, b'{"revision":2}', "application/json")
    assert gis.cache_geodata(url, tmp_path)["cache_path"] == current["cache_path"]
    assert previous.stat().st_mtime_ns == before


def test_missing_body_with_a_retained_record_can_be_refreshed(tmp_path: Path):
    url = "https://example.test/service"
    _publish(tmp_path, url, b"{}")
    old = Path(_publish(tmp_path, url, b'{"revision":2}', "application/json")["cache_path"])
    _publish(tmp_path, url, b'{"revision":3}')
    old.unlink()
    # A different user might own this record in a shared sticky directory.
    # Hold it open on Windows so replacing it would fail.
    (record,) = tmp_path.glob(".*.json.*generation")
    with record.open("rb"):
        update = _publish(tmp_path, url, b'{"revision":4}', "application/json")
        hit = gis.cache_geodata(url, tmp_path)
        assert hit["cache_path"] == update["cache_path"]
        assert hit["checksum"] == update["checksum"]


def test_delayed_generation_cannot_undo_a_later_format_switch(tmp_path: Path):
    url = "https://example.test/service"
    for folder in (tmp_path, tmp_path / "paused"):
        _publish(folder, url, b"{}")
        _publish(folder, url, b'{"revision":2}', "application/json")
    # Save the real files produced by a writer that pauses between committing
    # its body and its record. Replay only the latter after two more writers.
    body = _publish(tmp_path / "paused", url, b'{"revision":3}')
    path = Path(body["cache_path"])
    shutil.copyfile(path, tmp_path / path.name)
    (pending,) = (tmp_path / "paused").glob(".*.geojson.*generation")
    _publish(tmp_path, url, b'{"revision":4}', "application/json")
    latest = _publish(tmp_path, url, b'{"revision":5}')
    pending.replace(tmp_path / pending.name)
    hit = gis.cache_geodata(url, tmp_path)
    assert hit["checksum"] == latest["checksum"]


def test_reading_generations_needs_no_access_to_another_users_file(tmp_path: Path):
    url = "https://example.test/service"
    _publish(tmp_path, url, b"{}")
    _publish(tmp_path, url, b'{"revision":2}', "application/json")
    (old,) = tmp_path.glob(".*.generation")
    old.chmod(0)
    try:
        expected = _publish(tmp_path, url, b'{"revision":3}')
    finally:
        old.chmod(0o600)
    assert gis.cache_geodata(url, tmp_path)["checksum"] == expected["checksum"]
    assert old.stat().st_size == 0  # No contents to read, even under a restrictive umask.


def test_initial_race_cannot_tie_a_later_format_switch(tmp_path: Path):
    url = "https://example.test/service"
    first = Path(_publish(tmp_path, url, b"{}", "application/json")["cache_path"])
    latest = _publish(tmp_path, url, b'{"revision":2}')
    # A writer that saw only one representation at startup resumed late.
    (tmp_path / f".{first.name}.0000000000000000.generation").touch()
    assert gis.cache_geodata(url, tmp_path)["checksum"] == latest["checksum"]


def test_generation_cleanup_only_retires_recognized_empty_records(tmp_path: Path):
    url = "https://example.test/service"
    first = Path(_publish(tmp_path, url, b"{}")["cache_path"])
    _publish(tmp_path, url, b"{}", "application/json")
    unrelated = [
        tmp_path / f".{first.name}.ffffffffffffffff.generation",
        tmp_path / f".{first.name}.3.generation",
        tmp_path / f".{first.name}.000000000000000x.generation",
        tmp_path / f".{first.name}.0000000000000003.generation.extra",
    ]
    for path in unrelated:
        path.touch()
    unrelated[0].write_bytes(b"keep")
    _publish(tmp_path, url, b'{"revision":3}')
    latest = _publish(tmp_path, url, b'{"revision":4}')
    assert unrelated[0].read_bytes() == b"keep"
    assert all(path.is_file() for path in unrelated)
    assert gis.cache_geodata(url, tmp_path)["checksum"] == latest["checksum"]


def test_identical_replies_can_reactivate_either_format(tmp_path: Path):
    url = "https://example.test/service"
    for media in ("application/geo+json", "application/json") * 4:
        expected = _publish(tmp_path, url, b"{}", media)
        hit = gis.cache_geodata(url, tmp_path)
        assert hit["cache_path"] == expected["cache_path"]
        assert hit["content_type"] == media
    assert len(list(tmp_path.glob(".*.generation"))) == 2


def test_same_format_keeps_one_prior_active_record_for_readers(tmp_path: Path):
    url = "https://example.test/service"
    _publish(tmp_path, url, b"{}")
    _publish(tmp_path, url, b"{}", "application/json")
    _publish(tmp_path, url, b'{"revision":"superseded"}')
    for i in range(8):
        body = json.dumps({"revision": i}).encode()
        current = _publish(tmp_path, url, body, "application/json")
        records = sorted(tmp_path.glob(".*.json.*.generation"))
        assert len(records) == min(i + 1, 2)

    # A reader partway through a directory listing can miss the newest
    # record while the writer retires older ones. Model that partial view.
    records[-1].unlink()
    assert gis.cache_geodata(url, tmp_path)["checksum"] == current["checksum"]


def test_tied_format_generations_choose_consistently_then_accept_next_write(tmp_path: Path):
    url = "https://example.test/service"
    first = Path(_publish(tmp_path, url, b'{"a":1}')["cache_path"])
    assert not list(tmp_path.glob(".*.generation"))
    second = Path(_publish(tmp_path, url, b'{"b":2}', "application/json")["cache_path"])
    # Concurrent publishers can read the same previous generation.
    (tmp_path / f".{first.name}.0000000000000001.generation").touch()
    winner = gis.cache_geodata(url, tmp_path)["cache_path"]
    assert Path(winner) in (first, second)
    for path in (first, second):
        os.utime(path, (1_500_000_000, 1_500_000_000))
        assert gis.cache_geodata(url, tmp_path)["cache_path"] == winner
    media = "application/json" if Path(winner) == first else "application/geo+json"
    latest = _publish(tmp_path, url, b'{"revision":3}', media)
    assert gis.cache_geodata(url, tmp_path)["checksum"] == latest["checksum"]


def test_writer_reclaims_interrupted_payload_without_sweeping_other_files(tmp_path: Path):
    internal = tmp_path / ".forge3d-geodata"
    internal.mkdir()
    stage = internal / (".forge3d-" + "a" * 32 + ".tmp")
    recent = internal / (".forge3d-" + "b" * 32 + ".tmp")
    recent.write_bytes(b"in progress")
    other = internal / ".forge3d-test.tmp"
    legacy = tmp_path / ".geodata-1-2.tmp"
    for path in (stage, other, legacy):
        path.write_bytes(b"old")
        os.utime(path, (1_500_000_000, 1_500_000_000))

    result = _publish(tmp_path, "https://example.test/other.json", b"{}")
    assert Path(result["cache_path"]).read_bytes() == b"{}"
    assert not stage.exists()
    assert recent.read_bytes() == b"in progress"
    assert other.read_bytes() == legacy.read_bytes() == b"old"


def test_cache_does_not_reap_an_old_but_active_writer(tmp_path: Path):
    internal = tmp_path / ".forge3d-geodata"
    internal.mkdir()
    stage = internal / (".forge3d-" + "f" * 32 + ".tmp")
    stage.write_bytes(b"in progress")
    with stage.open("r+b") as file:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX)
        os.utime(stage, (1_500_000_000, 1_500_000_000))
        _publish(tmp_path, "https://example.test/sibling.json", b"{}")
        assert stage.exists()
    assert stage.read_bytes() == b"in progress"
    _publish(tmp_path, "https://example.test/next.json", b"{}")
    assert not stage.exists()


def test_concurrent_vector_misses_keep_their_own_response_metadata(tmp_path: Path):
    parties = 4
    ready = threading.Barrier(parties, timeout=10)
    payloads = []
    mutex = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            with mutex:
                i = len(payloads)
                feature = {
                    "type": "Feature", "properties": {"generation": i},
                    "geometry": {"type": "Point", "coordinates": [i, 1]},
                }
                data = json.dumps({"type": "FeatureCollection", "features": [feature]}).encode()
                payloads.append(data)
            self.send_response(200)
            self.send_header("Content-Type", "application/geo+json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("ETag", f'"generation-{i}"')
            self.end_headers()
            ready.wait()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = bind_loopback_or_skip(ThreadingHTTPServer, Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/records.geojson"
    try:
        with ThreadPoolExecutor(parties) as pool:
            jobs = [pool.submit(gis.fetch_vector, url, cache={"cache_dir": tmp_path})
                    for _ in range(parties)]
            try:
                results = [job.result(timeout=20) for job in jobs]
            except RuntimeError as err:
                if "backend_unavailable" in str(err) and "gis-remote" in str(err):
                    pytest.skip("gis-remote feature unavailable")
                raise
    finally:
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()

    assert len(payloads) == parties
    for result in results:
        i = result["features"][0]["properties"]["generation"]
        assert result["remote"]["etag"] == f'"generation-{i}"'
        assert result["remote"]["checksum"] == "sha256:" + hashlib.sha256(payloads[i]).hexdigest()
    hit = gis.fetch_vector(url, cache={"cache_dir": tmp_path})
    i = hit["features"][0]["properties"]["generation"]
    assert hit["remote"]["status"] == "hit"
    assert hit["remote"]["checksum"] == "sha256:" + hashlib.sha256(payloads[i]).hexdigest()
