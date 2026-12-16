"""Memory trace plugin used by the TESSELLA physical job (no GPU needed)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import ci_memory_trace as cmt
from tests._release_contract_migration import ACCEPT_LEGACY_RELEASE_WORKFLOW

ROOT = Path(os.environ.get("FORGE3D_CI_CONTRACT_ROOT", Path(__file__).resolve().parents[1]))


def test_failures_are_classified_host_gpu_or_other():
    assert cmt.classify("_ArrayMemoryError", "Unable to allocate 20.8 MiB for an array") == "host_allocation"
    assert cmt.classify("MemoryError", "") == "host_allocation"
    assert cmt.classify("RuntimeError", "wgpu error: Out of Memory while creating buffer") == "gpu_memory"
    assert cmt.classify("RuntimeError", "Device lost") == "gpu_memory"
    assert cmt.classify("AssertionError", "pop detected") == "other"


# The trace runs only in the Windows TESSELLA job; Linux /proc also works.
# macOS has neither counter set, and the plugin refuses to trace there.
needs_counters = pytest.mark.skipif(not cmt.supported(), reason=f"{sys.platform} has no Win32 or /proc memory counters")


def _run_suite(tmp_path, trace):
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")  # no inherited addopts
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    return subprocess.run([sys.executable, "-m", "pytest", str(tmp_path / "test_suite.py"), "-q",
                           "-p", "no:cacheprovider", "-p", "scripts.ci_memory_trace",
                           f"--forge3d-memory-trace={trace}",
                           "-c", str(tmp_path / "pytest.ini"), "--rootdir", str(tmp_path)],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)


def test_tracing_on_a_host_without_counters_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(cmt, "supported", lambda: False)

    class Config:
        @staticmethod
        def getoption(name):
            return str(tmp_path / "trace.jsonl")

    with pytest.raises(pytest.UsageError, match="memory counters"):
        cmt.pytest_configure(Config())
    assert not (tmp_path / "trace.jsonl").exists() and cmt._TRACE is None


@needs_counters
def test_sample_reports_process_and_system_memory():
    values = cmt.sample()
    for key in ("process_working_set", "process_private", "system_commit", "system_available"):
        assert values[key] > 0, key


@needs_counters
def test_plugin_records_boundaries_retention_and_failures(tmp_path):
    suite = tmp_path / "test_suite.py"
    suite.write_text(
        "import numpy as np\n"
        "kept = []\n"
        "def test_retains():\n    kept.append(np.ones(8 << 20, dtype=np.uint8))\n"
        "def test_host_oom():\n    raise MemoryError('Unable to allocate 20.8 MiB')\n"
        "def test_fine():\n    pass\n", encoding="utf-8")
    trace = tmp_path / "trace.jsonl"
    run = _run_suite(tmp_path, trace)
    assert run.returncode == 1, run.stdout + run.stderr
    events = [json.loads(line)["event"] for line in trace.read_text().splitlines()]
    assert events[0] == "session_start" and events[-1] == "session_end"
    assert events.count("test_start") == events.count("test_end") == 3
    report = cmt.summarize(trace)
    assert report["tests"] == 3
    assert report["failures"] == [{"node": "test_suite.py::test_host_oom", "phase": "call",
                                   "exception": "MemoryError", "class": "host_allocation"}]
    grower = report["largest_growth"][0]
    assert grower["node"] == "test_suite.py::test_retains" and grower["private_growth"] >= 7 << 20


def test_tessella_job_traces_memory_and_keeps_its_gates():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    job = workflow.split("  test-tessella-gpu:", 1)[1].split("\n  test-helios-rust-conservative:", 1)[0]
    if "-p scripts.ci_memory_trace" not in job:
        assert ACCEPT_LEGACY_RELEASE_WORKFLOW, "the TESSELLA job must trace memory"
        pytest.skip("legacy workflow: TESSELLA memory trace not wired yet")
    assert "-p scripts.ci_memory_trace" in job
    assert '--forge3d-memory-trace="$env:FORGE3D_TESSELLA_ARTIFACT_DIR/memory-trace.jsonl"' in job
    assert "python scripts/ci_memory_trace.py" in job
    for gate in ("scripts/assert_junit_zero_skips.py", "scripts/tessella_evidence_report.py",
                 "test_flythrough_popping.py"):
        assert gate in job
