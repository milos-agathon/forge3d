"""Publication, recovery and payload identity for the native geodata cache."""

import hashlib
import json
import os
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


def test_refresh_survives_changes_of_format_and_tied_timestamps(tmp_path: Path):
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


def test_newest_legacy_representation_wins_without_a_format_record(tmp_path: Path):
    url = "https://example.test/service"
    key = hashlib.sha256(url.encode()).hexdigest()
    for ext in ("json", "geojson"):
        (tmp_path / f"{key}.{ext}").write_bytes(b"{}")
    for first, last in (("geojson", "json"), ("json", "geojson")):
        os.utime(tmp_path / f"{key}.{first}", (1_600_000_000, 1_600_000_000))
        os.utime(tmp_path / f"{key}.{last}", (1_700_000_000, 1_700_000_000))
        assert Path(gis.cache_geodata(url, tmp_path)["cache_path"]).suffix == "." + last


def test_writer_reclaims_interrupted_payload_without_sweeping_other_files(tmp_path: Path):
    # This slot is reserved under the directory's writer lock.
    internal = tmp_path / ".forge3d-geodata"
    internal.mkdir()
    stage = internal / "pending.tmp"
    stage.write_bytes(b"interrupted")
    other = tmp_path / ".geodata-1-2.tmp"
    other.write_bytes(b"another writer")
    os.utime(other, (1_500_000_000, 1_500_000_000))

    result = _publish(tmp_path, "https://example.test/other.json", b"{}")
    assert Path(result["cache_path"]).read_bytes() == b"{}"
    assert not stage.exists()
    assert other.read_bytes() == b"another writer"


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
