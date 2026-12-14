"""NVIDIA runner serialization and release reservation (release plan P0.6)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from scripts import gpu_reservation as gr
from tests._release_contract_migration import ACCEPT_LEGACY_RELEASE_WORKFLOW

ROOT = Path(os.environ.get("FORGE3D_CI_CONTRACT_ROOT", Path(__file__).resolve().parents[1]))
NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
RELEASE_SHA = "a" * 40
OTHER_SHA = "b" * 40


def reservation(sha=RELEASE_SHA, hours=6.0, start=NOW - timedelta(hours=1)):
    return json.dumps(gr.make_reservation(sha, "maintainer", "1.54.0", hours, start))


# ---------------------------------------------------------------------------
# Decision table
# ---------------------------------------------------------------------------

def test_no_reservation_runs_everything():
    assert gr.evaluate("schedule", "", OTHER_SHA, None, NOW)["decision"] == "run"
    assert gr.evaluate("workflow_dispatch", "full", OTHER_SHA, "", NOW)["decision"] == "run"


def test_active_reservation_defers_a_nightly_on_another_commit():
    result = gr.evaluate("schedule", "", OTHER_SHA, reservation(), NOW)
    assert result["decision"] == "defer"
    assert RELEASE_SHA in result["reason"] and OTHER_SHA in result["reason"]
    assert result["reserved_sha"] == RELEASE_SHA


def test_release_candidate_dispatch_is_never_deferred():
    for sha in (RELEASE_SHA, OTHER_SHA):
        assert gr.evaluate("workflow_dispatch", "full", sha, reservation(), NOW)["decision"] == "run"


def test_nightly_on_the_reserved_commit_reuses_existing_green_evidence():
    calls = []

    def found(sha):
        calls.append(sha)
        return {"id": 42, "html_url": "https://example.invalid/runs/42"}

    result = gr.evaluate("schedule", "", RELEASE_SHA, reservation(), NOW, found)
    assert calls == [RELEASE_SHA]
    assert result["decision"] == "defer" and result["reused_run"].endswith("/42")
    # Without eligible evidence the duplicate SHA still runs: coverage is never lost.
    assert gr.evaluate("schedule", "", RELEASE_SHA, reservation(), NOW, lambda sha: None)["decision"] == "run"


def test_duplicate_nightly_without_reservation_reuses_evidence_too():
    result = gr.evaluate("schedule", "", OTHER_SHA, None, NOW, lambda sha: {"id": 7})
    assert result["decision"] == "defer" and "duplicate" in result["reason"]


@pytest.mark.parametrize("raw", [
    reservation(start=NOW - timedelta(hours=7)),             # expired
    reservation(hours=6.0, start=NOW - timedelta(hours=6)),  # expires exactly now
    json.dumps({"sha": RELEASE_SHA, "owner": "x", "created_at": "2026-12-13T00:00:00Z",
                "expires_at": "2026-12-15T00:00:00Z"}),      # longer than 24 h
    json.dumps({"sha": "not-a-sha", "owner": "x", "created_at": "2026-12-13T11:00:00Z",
                "expires_at": "2026-12-13T13:00:00Z"}),
    "{not json",
])
def test_expired_or_malformed_reservation_does_not_defer(raw):
    assert gr.evaluate("schedule", "", OTHER_SHA, raw, NOW)["decision"] == "run"


def test_reservation_construction_is_bounded():
    with pytest.raises(SystemExit):
        gr.make_reservation("A" * 40, "x", "1", 1, NOW)
    with pytest.raises(SystemExit):
        gr.make_reservation(RELEASE_SHA, "x", "1", gr.MAX_HOURS + 1, NOW)
    data = gr.make_reservation(RELEASE_SHA, "x", "1.54.0", 12, NOW)
    assert data["expires_at"] == "2026-12-14T00:00:00Z"


def test_evaluate_cli_writes_job_outputs(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv(gr.VARIABLE, reservation())
    assert gr.main(["evaluate", "--event", "schedule", "--sha", OTHER_SHA,
                    "--now", "2026-12-13T12:00:00Z"]) == 0
    outputs = dict(line.split("=", 1) for line in out.read_text().splitlines())
    assert outputs["decision"] == "defer" and outputs["gpu"] == "true"


# ---------------------------------------------------------------------------
# Queue simulation: one NVIDIA runner, the shared concurrency group with an
# unbounded queue, and the reservation decision taken when a run starts.
# ---------------------------------------------------------------------------

@dataclass
class Run:
    name: str
    event: str
    sha: str
    gpu_minutes: int
    arrive: int
    start: int | None = None
    end: int | None = None
    decision: str = ""
    cancelled_at: int | None = None
    gpu: list = field(default_factory=list)


def simulate(runs, reservation_window, evidence=frozenset()):
    """Event loop over minutes. Returns runs with assignments filled in."""
    queue: list[Run] = []
    active: Run | None = None
    pending = sorted(runs, key=lambda r: r.arrive)
    for minute in range(0, 24 * 60):
        for run in [r for r in pending if r.arrive == minute]:
            queue.append(run)  # queue: max -> nothing is evicted
        if active and active.cancelled_at == minute:
            active.end = minute
            active.gpu = [(s, min(e, minute)) for s, e in active.gpu if s < minute]
            active = None
        if active and active.end == minute:
            active = None
        if active is None:
            queue = [r for r in queue if r.cancelled_at is None or r.cancelled_at > minute]
            if queue:
                active = queue.pop(0)
                active.start = minute
                raw = None
                if reservation_window and reservation_window[0] <= minute < reservation_window[1]:
                    raw = reservation(start=NOW, hours=(reservation_window[1] - minute) / 60)
                active.decision = gr.evaluate(active.event, "full", active.sha, raw, NOW,
                                              lambda sha: {"id": 1} if sha in evidence else None)["decision"]
                minutes = active.gpu_minutes if active.decision == "run" else 0
                active.gpu = [(minute, minute + minutes)] if minutes else []
                active.end = minute + max(minutes, 1)
    return runs


def _overlaps(runs):
    intervals = sorted(i for r in runs for i in r.gpu)
    return any(b[0] < a[1] for a, b in zip(intervals, intervals[1:]))


def _gpu_during(runs, window, exclude_sha):
    return [r.name for r in runs for s, e in r.gpu
            if r.sha != exclude_sha and s < window[1] and e > window[0]]


@pytest.mark.parametrize("scenario", ["nightly_first", "release_first", "duplicate_sha",
                                      "different_sha", "expired", "cancelled"])
def test_simulated_overlap_has_zero_competing_assignments(scenario):
    window = (30, 400)
    if scenario == "nightly_first":
        # Active nightly drains first, the release follows, a later nightly cannot evict it.
        runs = [Run("nightly", "schedule", OTHER_SHA, 120, 0),
                Run("release", "workflow_dispatch", RELEASE_SHA, 200, 40),
                Run("nightly-2", "schedule", OTHER_SHA, 120, 60)]
        simulate(runs, window)
        order = sorted(runs, key=lambda r: r.start)
        assert [r.name for r in order] == ["nightly", "release", "nightly-2"]
        assert runs[2].decision == "defer"
    elif scenario == "release_first":
        runs = [Run("release", "workflow_dispatch", RELEASE_SHA, 200, 30),
                Run("nightly", "schedule", OTHER_SHA, 120, 35)]
        simulate(runs, window)
        assert runs[1].decision == "defer" and runs[1].gpu == []
        assert _gpu_during(runs, (runs[0].start, runs[0].end), RELEASE_SHA) == []
    elif scenario == "duplicate_sha":
        runs = [Run("release", "workflow_dispatch", RELEASE_SHA, 200, 30),
                Run("nightly", "schedule", RELEASE_SHA, 120, 35)]
        simulate(runs, window, evidence={RELEASE_SHA})
        assert runs[1].decision == "defer"
    elif scenario == "different_sha":
        runs = [Run("release", "workflow_dispatch", RELEASE_SHA, 200, 30),
                Run("other-dispatch", "workflow_dispatch", OTHER_SHA, 60, 35)]
        simulate(runs, window)
        # A manual dispatch is serialized, never concurrent, and never evicts the release.
        assert runs[0].start < runs[1].start and runs[1].start >= runs[0].end
    elif scenario == "expired":
        runs = [Run("release", "workflow_dispatch", RELEASE_SHA, 200, 30),
                Run("nightly", "schedule", OTHER_SHA, 120, 35)]
        simulate(runs, (30, 100))  # reservation expired before the nightly starts
        assert runs[1].decision == "run" and runs[1].gpu
    else:
        runs = [Run("release", "workflow_dispatch", RELEASE_SHA, 200, 30, cancelled_at=90),
                Run("nightly", "schedule", OTHER_SHA, 120, 35)]
        simulate(runs, (30, 90))  # cancelling the release also ends its reservation
        assert runs[0].end == 90 and runs[1].start == 90 and runs[1].decision == "run"
    assert not _overlaps(runs), scenario


# ---------------------------------------------------------------------------
# Workflow contracts
# ---------------------------------------------------------------------------

def _wf(name):
    return yaml.load((ROOT / ".github/workflows" / name).read_text(encoding="utf-8"),
                     Loader=yaml.BaseLoader)


def _uses_self_hosted(job, workflows):
    if "self-hosted" in json.dumps(job.get("runs-on", "")):
        return True
    uses = job.get("uses", "")
    if uses.startswith("./.github/workflows/"):
        child = workflows.get(uses.rsplit("/", 1)[1])
        if child is None:
            return False
        inputs = job.get("with", {})
        for child_job in child["jobs"].values():
            runs_on = json.dumps(child_job.get("runs-on", ""))
            if "self-hosted" in runs_on and ("physical_windows_gpu" not in runs_on
                                             or inputs.get("physical_windows_gpu") == "true"):
                if child_job.get("if") and "inputs.run_render" in child_job["if"] and inputs.get("run_render") != "true":
                    continue
                return True
    return False


@pytest.fixture(scope="module")
def workflows():
    return {path.name: yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
            for path in (ROOT / ".github/workflows").glob("*.yml")}


def test_gpu_runs_share_one_queued_group_and_prs_stay_cancellable(workflows):
    if ACCEPT_LEGACY_RELEASE_WORKFLOW and "gpu-lease" not in workflows["ci.yml"]["jobs"]:
        return
    ci = workflows["ci.yml"]["concurrency"]
    assert "queue" not in ci, "Workflow-level cancellable concurrency cannot combine with queue: max"
    assert gr.GPU_GROUP not in ci["group"], "GPU lock belongs on GPU jobs, not the whole workflow"
    # Only PRs and hosted core dispatches cancel; a GPU run is never cancelled by a newer one.
    assert ci["cancel-in-progress"] == (
        "${{ github.event_name == 'pull_request' || (github.event_name == 'workflow_dispatch' && inputs.scope == 'core') }}")
    assert "format('pr-{0}', github.event.pull_request.number)" in ci["group"]
    expected_gpu_lock = {"group": gr.GPU_GROUP, "cancel-in-progress": "false", "queue": "max"}
    jobs = workflows["ci.yml"]["jobs"]
    gpu_jobs = [name for name, job in jobs.items() if _uses_self_hosted(job, workflows)]
    assert gpu_jobs
    for name in gpu_jobs:
        assert jobs[name].get("concurrency") == expected_gpu_lock, (
            f"{name} must hold the queued {gr.GPU_GROUP} lock without cancellation"
        )
    cert = workflows["certificate-refresh.yml"]["concurrency"]
    assert cert == expected_gpu_lock


def test_queue_max_never_combines_with_cancellable_concurrency(workflows):
    for name, data in workflows.items():
        blocks = [("workflow", data.get("concurrency"))] + [
            (f"job {job_name}", job.get("concurrency"))
            for job_name, job in data.get("jobs", {}).items()
        ]
        for label, block in blocks:
            if isinstance(block, dict) and "queue" in block:
                assert block.get("cancel-in-progress") == "false", (
                    f"{name} ({label}) combines queue with cancellable concurrency"
                )


def test_reusable_children_never_take_the_caller_lock(workflows):
    for name, data in workflows.items():
        if "workflow_call" in data.get("on", {}):
            text = (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
            assert gr.GPU_GROUP not in text, f"{name} would deadlock on its caller's lock"


def test_every_gpu_job_needs_the_lease(workflows):
    jobs = workflows["ci.yml"]["jobs"]
    if ACCEPT_LEGACY_RELEASE_WORKFLOW and "gpu-lease" not in jobs:
        return
    gpu_jobs = [name for name, job in jobs.items() if _uses_self_hosted(job, workflows)]
    assert {"test-tessella-gpu", "test-nephele-gpu", "test-python-full-windows",
            "determinism-render"} <= set(gpu_jobs)
    for name in gpu_jobs:
        needs = jobs[name]["needs"]
        needs = [needs] if isinstance(needs, str) else needs
        assert "gpu-lease" in needs, f"{name} can reach the NVIDIA runner without the lease"
        # The lease must gate through needs: no status function may bypass a skipped lease.
        condition = jobs[name].get("if", "")
        for bypass in ("always()", "failure()", "cancelled()", "!cancelled()"):
            assert bypass not in condition, name
    lease = jobs["gpu-lease"]
    lease_needs = [lease["needs"]] if isinstance(lease["needs"], str) else lease["needs"]
    assert "gpu-reservation" in lease_needs
    # Drift checks gate the lease without letting a skipped check through.
    assert "release-drift" in lease_needs or ACCEPT_LEGACY_RELEASE_WORKFLOW
    for bypass in ("always()", "failure()", "cancelled()"):
        assert bypass not in lease["if"]
    assert "needs.gpu-reservation.outputs.decision == 'run'" in lease["if"]
    reservation_job = jobs["gpu-reservation"]
    step = next(s for s in reservation_job["steps"] if s.get("id") == "evaluate")
    assert step["env"]["FORGE3D_RELEASE_RESERVATION"] == "${{ vars.FORGE3D_RELEASE_RESERVATION }}"
    assert "scripts.gpu_reservation evaluate" in step["run"]


def test_a_deferred_run_cannot_emit_a_passing_summary(workflows):
    jobs = workflows["ci.yml"]["jobs"]
    if ACCEPT_LEGACY_RELEASE_WORKFLOW and "gpu-lease" not in jobs:
        return
    summary = jobs["full-acceptance-summary"]
    assert {"gpu-reservation", "gpu-lease"} <= set(summary["needs"])
    enforce = next(s for s in summary["steps"] if "check_selected()" in s.get("run", ""))
    assert "needs.gpu-reservation.outputs.decision }}' != 'run'" in enforce["run"]
    assert "needs.gpu-lease.result }}' != 'success'" in enforce["run"]
