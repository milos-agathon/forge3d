"""Engine GPU waits never let wgpu retire unfinished work (P0.5c).

wgpu-core 0.19 caps ``Maintain::Wait`` and ``Maintain::WaitForSubmissionIndex``
at 5 s, then treats the submission as complete: pending readbacks resolve
before the GPU has written them, and resources still in use are freed. On the
paravirtual Metal device of hosted macOS runners a slow submission did exactly
that, and every later compute readback in the process came back zero. All
waits go through ``wait_for_device_idle`` or ``wait_for_submission``, which
poll the real fence; only those helpers may name the capped waits.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPERS = ROOT / "src" / "core" / "gpu.rs"
CAPPED = re.compile(r"Maintain::(?:Wait\b|WaitForSubmissionIndex\b)")


def _code(source: str) -> str:
    """Rust source without line comments (doc comments may name the waits)."""
    return "\n".join(line.split("//", 1)[0] for line in source.splitlines())


def test_no_engine_code_uses_a_capped_wgpu_wait():
    offenders = []
    for path in sorted((ROOT / "src").rglob("*.rs")):
        if path == HELPERS:
            continue
        for number, line in enumerate(_code(path.read_text(encoding="utf-8")).splitlines(), 1):
            if CAPPED.search(line):
                offenders.append(f"{path.relative_to(ROOT).as_posix()}:{number}: {line.strip()}")
    assert not offenders, (
        "use crate::core::gpu::wait_for_submission or wait_for_device_idle; wgpu 0.19 retires "
        "unfinished work after 5 s:\n" + "\n".join(offenders)
    )


def _function(source: str, name: str) -> str:
    start = source.index(f"pub fn {name}(")
    end = source.index("\n}\n", start)
    return source[start:end]


def test_the_wait_helpers_poll_the_real_fence_except_on_gl():
    source = _code(HELPERS.read_text(encoding="utf-8"))
    idle = _function(source, "wait_for_device_idle")
    assert "Maintain::Poll" in idle and "is_queue_empty()" in idle
    assert "device_is_gl(device)" in idle
    submission = _function(source, "wait_for_submission")
    assert "device_is_gl(device)" in submission
    assert "Maintain::WaitForSubmissionIndex(submission)" in submission
    assert "wait_for_device_idle(device)" in submission


def test_the_guard_sees_a_capped_wait():
    assert CAPPED.search(_code("device.poll(wgpu::Maintain::Wait);"))
    assert CAPPED.search(_code("device.poll(wgpu::Maintain::WaitForSubmissionIndex(index));"))
    assert not CAPPED.search(_code("// A separate Maintain::Wait path can prematurely retire"))
    assert not CAPPED.search(_code("device.poll(wgpu::Maintain::Poll);"))
