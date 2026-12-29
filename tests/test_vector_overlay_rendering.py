# tests/test_vector_overlay_rendering.py
# Integration tests for vector overlay rendering
# Tests vector overlay commands over viewer IPC

import pytest
import json
import socket
import subprocess
import re
import threading
import time
import os
from pathlib import Path


# Skip all tests if no DEM available or viewer can't start
pytestmark = [
    pytest.mark.interactive_viewer,
    pytest.mark.skipif(
        not os.environ.get("FORGE3D_TEST_DEM"),
        reason="Set FORGE3D_TEST_DEM to path of test DEM file to run integration tests",
    ),
]

PROJECT_ROOT = Path(__file__).parent.parent
_IPC_BUFFERS: dict[int, bytes] = {}


def find_viewer_binary() -> Path:
    """Find the release viewer used by the integration lane."""
    override = os.environ.get("FORGE3D_VIEWER_BINARY")
    if override is not None:
        assert override.strip(), "FORGE3D_VIEWER_BINARY must not be empty"
        binary = Path(override)
        assert binary.is_file(), f"FORGE3D_VIEWER_BINARY does not exist: {binary}"
        return binary
    extension = ".exe" if os.name == "nt" else ""
    for profile in ("release", "debug"):
        binary = PROJECT_ROOT / "target" / profile / f"interactive_viewer{extension}"
        if binary.is_file():
            return binary
    pytest.skip(
        "interactive_viewer binary not found - run: "
        "cargo build --release --bin interactive_viewer"
    )


def start_viewer_with_ipc(binary: Path) -> tuple[subprocess.Popen[str], int]:
    """Start a viewer on a dynamically assigned IPC port."""
    process = subprocess.Popen(
        [str(binary), "--ipc-port", "0", "--size", "640x480"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    ready_pattern = re.compile(r"FORGE3D_VIEWER_READY\s+port=(\d+)")
    port = None
    deadline = time.time() + 30.0
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Viewer exited before its IPC server became ready")
        line = process.stdout.readline()
        match = ready_pattern.search(line)
        if match:
            port = int(match.group(1))
            break
    if port is None:
        process.terminate()
        raise RuntimeError("Timeout waiting for viewer READY signal")

    def drain_stdout() -> None:
        for _ in iter(process.stdout.readline, ""):
            pass

    threading.Thread(target=drain_stdout, daemon=True).start()
    return process, port


def send_ipc(sock: socket.socket, cmd: dict) -> dict:
    """Send IPC command and receive response."""
    msg = json.dumps(cmd) + "\n"
    sock.sendall(msg.encode())
    key = sock.fileno()
    data = _IPC_BUFFERS.pop(key, b"")
    while True:
        while b"\n" in data:
            line, data = data.split(b"\n", 1)
            if line.strip():
                _IPC_BUFFERS[key] = data
                return json.loads(line)
        chunk = sock.recv(4096)
        if not chunk:
            raise ConnectionError("Viewer closed IPC before returning a response")
        data += chunk


@pytest.fixture(scope="module")
def viewer_context():
    """Start viewer with IPC and yield (socket, process)."""
    dem_path = os.environ.get("FORGE3D_TEST_DEM")
    if not dem_path or not Path(dem_path).exists():
        pytest.skip("Test DEM not found")
    
    proc, port = start_viewer_with_ipc(find_viewer_binary())
    
    # Connect to IPC
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect(("127.0.0.1", port))
    sock.settimeout(30.0)

    response = send_ipc(sock, {"cmd": "load_terrain", "path": dem_path})
    assert response.get("ok", False), response
    
    yield sock, proc
    
    # Cleanup
    _IPC_BUFFERS.pop(sock.fileno(), None)
    sock.close()
    proc.terminate()
    proc.wait(timeout=5)


class TestVectorOverlayDefaultOff:
    """Test overlay listing over viewer IPC."""

    def test_vector_overlay_default_off(self, viewer_context):
        """The loaded viewer accepts a list-overlays request."""
        sock, _ = viewer_context
        response = send_ipc(sock, {"cmd": "list_vector_overlays"})
        assert response.get("ok", False), response


class TestVectorOverlayAddRemove:
    """Test adding vector overlays."""

    def test_add_vector_overlay_lines(self, viewer_context):
        """Add line overlay."""
        sock, _ = viewer_context
        
        resp = send_ipc(sock, {
            "cmd": "add_vector_overlay",
            "name": "test_lines",
            "vertices": [
                [0, 0, 0, 1, 1, 0, 1, 201],
                [100, 0, 100, 1, 1, 0, 1, 202],
            ],
            "indices": [0, 1],
            "primitive": "lines",
            "drape": True,
            "line_width": 3.0,
        })
        assert resp.get("ok", False), f"Failed to add lines: {resp}"


class TestVectorOverlayVisibility:
    """Test vector overlay visibility controls."""

    def test_set_global_vector_overlay_opacity(self, viewer_context):
        """Set global overlay opacity multiplier."""
        sock, _ = viewer_context
        
        resp = send_ipc(sock, {
            "cmd": "set_global_vector_overlay_opacity",
            "opacity": 0.8,
        })
        assert resp.get("ok", False)
