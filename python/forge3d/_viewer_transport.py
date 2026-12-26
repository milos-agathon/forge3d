"""Shared process lifecycle and socket transport for the two viewer command APIs.

Each call sends one NDJSON command and consumes one reply. Unread bytes belong
to the socket, so callers can switch APIs without losing buffered reply lines.
Only one request may be outstanding on a socket; this is not a batching API.
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import threading
import time
from typing import Any, Dict, Optional, Type
from weakref import WeakKeyDictionary


# Values must not retain their socket: unused connections and their buffers
# should be collectible, including sockets closed directly by raw callers.
_receive_buffers: WeakKeyDictionary[socket.socket, bytearray] = WeakKeyDictionary()


def send_command(
    sock: socket.socket,
    cmd: Dict[str, Any],
    *,
    error_type: Optional[Type[Exception]] = None,
) -> Dict[str, Any]:
    """Exchange one command using the caller's existing failure convention.

    With ``error_type``, EOF and invalid JSON raise that exception, while socket
    failures propagate unchanged. Without it, connection and JSON failures return
    error dictionaries and partial replies at EOF/timeout are parsed, as in the
    legacy raw helper. Invalid UTF-8 still raises on both paths. The connected
    socket's timeout is never changed.
    """
    payload = (json.dumps(cmd) + "\n").encode("utf-8")
    if error_type is None and len(payload) > 100000:
        print(f"  Sending large IPC message: {len(payload) / 1024 / 1024:.1f} MB")

    try:
        sock.sendall(payload)
    except Exception as exc:
        if error_type is not None:
            raise
        return {"ok": False, "error": f"Send failed: {exc}"}

    data = _receive_buffers.setdefault(sock, bytearray())
    # Discard inter-reply ASCII whitespace kept over from an earlier call.
    # Freshly received blank lines retain each caller's existing behavior.
    del data[:len(data) - len(data.lstrip())]
    # A newline is one byte. After checking any buffered reply, only the
    # newly received bytes can contain it, even for a split UTF-8 character.
    search_from = 0
    while data.find(b"\n", search_from) < 0:
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            if error_type is not None:
                data.clear()
                raise
            if not data:
                return {"ok": False, "error": "Timeout waiting for response"}
            break
        except Exception as exc:
            data.clear()
            if error_type is not None:
                raise
            return {"ok": False, "error": f"Receive failed: {exc}"}

        if not chunk:
            if error_type is not None:
                data.clear()
                raise error_type("Connection closed by viewer")
            break
        search_from = len(data)
        data.extend(chunk)

    while True:
        line, _, remaining = data.partition(b"\n")
        data[:] = remaining
        decoded = line.decode("utf-8")
        if error_type is None:
            decoded = decoded.strip()
            # The raw helper historically stripped leading whitespace from the
            # whole received buffer. Skip buffered blank lines without reading
            # ahead or consuming another non-empty reply.
            if not decoded and data:
                continue
            if not decoded:
                return {"ok": False, "error": "Empty response from viewer"}
        break

    try:
        return json.loads(decoded)
    except json.JSONDecodeError as exc:
        message = f"Invalid JSON response: {exc}"
        if error_type is not None:
            raise error_type(message) from exc
        return {"ok": False, "error": message}


def forget_connection(sock: socket.socket) -> None:
    """Release unread data when an API explicitly closes its connection."""
    _receive_buffers.pop(sock, None)


def start_viewer(
    cmd: list[str], timeout: float, ready_pattern: re.Pattern[str], *,
    error_type: type[Exception] | None = None, print_output: bool = False,
) -> tuple[subprocess.Popen[str], int, threading.Thread | None]:
    """Launch, wait for the caller's READY marker, and keep draining stdout."""
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    start = time.time()
    while time.time() - start < timeout:
        if process.poll() is not None:
            if error_type is None:
                raise RuntimeError("Viewer exited unexpectedly")
            output = process.stdout.read() if process.stdout else ""
            raise error_type(f"Viewer process exited unexpectedly: {output}")
        line = process.stdout.readline() if error_type is None or process.stdout else ""
        if not line:
            if error_type is not None:
                time.sleep(0.01)
            continue
        if print_output:
            print(f"  {line.rstrip()}")
        match = ready_pattern.search(line)
        if match:
            port = int(match.group(1))
            if error_type is not None and process.stdout is None:
                return process, port, None

            def drain_stdout() -> None:
                try:
                    for line in process.stdout:
                        if print_output:
                            print(f"  {line.rstrip()}")
                except Exception:
                    pass

            thread = threading.Thread(target=drain_stdout, daemon=True)
            thread.start()
            return process, port, thread

    process.terminate()
    if error_type is None:
        raise RuntimeError(f"Timeout waiting for viewer after {timeout}s")
    raise error_type(f"Timed out waiting for viewer READY line after {timeout}s")


def terminate_viewer(process: subprocess.Popen, timeout: float) -> None:
    try:
        process.terminate()
        process.wait(timeout=timeout)
    except Exception:
        try:
            process.kill()
        except Exception:
            pass
