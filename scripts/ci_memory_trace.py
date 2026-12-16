"""Pytest plugin: record host memory at every test boundary.

    python -m pytest -p scripts.ci_memory_trace --forge3d-memory-trace=trace.jsonl ...

Each line is one sample: the test node, the phase (``setup`` start or
``teardown`` end), the process working set and private (committed) bytes,
the system commit charge and limit, and available physical memory. Failures
record their exception type and a classification:

``host_allocation``  Python ``MemoryError`` / NumPy ``_ArrayMemoryError``
``gpu_memory``       a wgpu/native out-of-memory or device-lost message
``other``            anything else

``summarize`` prints the per-test peak and growth, so a test that retains
memory for its successors is visible as a rising floor.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import pytest

GPU_MEMORY = re.compile(r"out of memory|OutOfMemory|device lost|DeviceLost|VK_ERROR_OUT_OF_DEVICE_MEMORY",
                        re.IGNORECASE)
HOST_ERRORS = ("MemoryError", "_ArrayMemoryError")


def classify(exception_type: str, message: str) -> str:
    if exception_type in HOST_ERRORS or "Unable to allocate" in message:
        return "host_allocation"
    if GPU_MEMORY.search(message):
        return "gpu_memory"
    return "other"


def _windows_memory() -> dict[str, int]:
    import ctypes
    from ctypes import wintypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64)]

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t)]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    return {"process_working_set": counters.WorkingSetSize, "process_private": counters.PrivateUsage,
            "process_peak_working_set": counters.PeakWorkingSetSize,
            "system_commit": status.ullTotalPageFile - status.ullAvailPageFile,
            "system_commit_limit": status.ullTotalPageFile, "system_available": status.ullAvailPhys}


def _posix_memory() -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("VmRSS", "VmHWM", "VmData"):
                values[key] = int(rest.split()[0]) * 1024
        meminfo = {line.split(":")[0]: int(line.split()[1]) * 1024
                   for line in Path("/proc/meminfo").read_text().splitlines() if line.split()[1:]}
    except OSError:
        return {}
    return {"process_working_set": values.get("VmRSS", 0), "process_private": values.get("VmData", 0),
            "process_peak_working_set": values.get("VmHWM", 0),
            "system_commit": meminfo.get("Committed_AS", 0), "system_commit_limit": meminfo.get("CommitLimit", 0),
            "system_available": meminfo.get("MemAvailable", 0)}


def supported() -> bool:
    """Whether this host exposes the counters the trace records (Win32 or /proc)."""
    return os.name == "nt" or Path("/proc/self/status").exists()


def sample() -> dict[str, int]:
    return _windows_memory() if os.name == "nt" else _posix_memory()


class _Trace:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = path.open("a", encoding="utf-8")

    def write(self, record: dict[str, Any]) -> None:
        self.handle.write(json.dumps(record, sort_keys=True) + "\n")
        self.handle.flush()


_TRACE: _Trace | None = None


def pytest_addoption(parser):
    parser.addoption("--forge3d-memory-trace", metavar="PATH",
                     help="Append host memory samples at each test boundary to this JSONL file.")


def pytest_configure(config):
    global _TRACE
    path = config.getoption("--forge3d-memory-trace")
    if path:
        if not supported():
            # A trace of zeros would read as "no growth"; refuse instead.
            raise pytest.UsageError(f"--forge3d-memory-trace needs Win32 or /proc memory counters, "
                                    f"which {sys.platform} does not provide")
        _TRACE = _Trace(Path(path))
        _TRACE.write({"event": "session_start", "time": time.time(), **sample()})


def pytest_runtest_logstart(nodeid, location):
    if _TRACE:
        _TRACE.write({"event": "test_start", "node": nodeid, "time": time.time(), **sample()})


def pytest_runtest_logreport(report):
    if not _TRACE:
        return
    if report.failed:
        exception_type, message = "", str(report.longrepr)[-4000:]
        excinfo = getattr(report, "longrepr", None)
        crash = getattr(excinfo, "reprcrash", None)
        if crash is not None:
            message = crash.message
            exception_type = message.split(":", 1)[0].rsplit(".", 1)[-1]
        _TRACE.write({"event": "failure", "node": report.nodeid, "phase": report.when,
                      "exception": exception_type, "class": classify(exception_type, message),
                      "message": message[:500], "time": time.time(), **sample()})


def pytest_runtest_logfinish(nodeid, location):
    if _TRACE:
        _TRACE.write({"event": "test_end", "node": nodeid, "time": time.time(), **sample()})


def pytest_unconfigure(config):
    global _TRACE
    if _TRACE:
        _TRACE.write({"event": "session_end", "time": time.time(), **sample()})
        _TRACE.handle.close()
        _TRACE = None


def summarize(path: Path, top: int = 15) -> dict[str, Any]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    starts = {r["node"]: r for r in records if r["event"] == "test_start"}
    rows = []
    for end in (r for r in records if r["event"] == "test_end"):
        start = starts.get(end["node"])
        if start:
            rows.append({"node": end["node"],
                         "private_growth": end.get("process_private", 0) - start.get("process_private", 0),
                         "private_end": end.get("process_private", 0),
                         "peak_working_set": end.get("process_peak_working_set", 0),
                         "system_commit_end": end.get("system_commit", 0),
                         "available_end": end.get("system_available", 0)})
    failures = [r for r in records if r["event"] == "failure"]
    return {"tests": len(rows),
            "peak_private": max((r["private_end"] for r in rows), default=0),
            "peak_system_commit": max((r.get("system_commit", 0) for r in records), default=0),
            "min_available": min((r.get("system_available", 0) for r in records if r.get("system_available")),
                                 default=0),
            "largest_growth": sorted(rows, key=lambda r: -r["private_growth"])[:top],
            "failures": [{k: f[k] for k in ("node", "phase", "exception", "class")} for f in failures]}


if __name__ == "__main__":
    report = summarize(Path(sys.argv[1]))
    mib = 1 << 20
    print(f"{report['tests']} tests; peak process private {report['peak_private'] / mib:.0f} MiB; "
          f"peak system commit {report['peak_system_commit'] / mib:.0f} MiB; "
          f"min available {report['min_available'] / mib:.0f} MiB")
    for row in report["largest_growth"]:
        print(f"  {row['private_growth'] / mib:+8.1f} MiB  {row['node']}")
    for failure in report["failures"]:
        print(f"  FAILURE [{failure['class']}] {failure['exception']} in {failure['node']} ({failure['phase']})")
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
