"""NVIDIA runner serialization and release reservation (release plan P0.6)."""
from __future__ import annotations

import json
import os
import subprocess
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


@pytest.fixture(autouse=True)
def _first_attempt(monkeypatch):
    # The CLI reads GITHUB_RUN_ATTEMPT; a rerun of this suite in CI must not change it.
    monkeypatch.delenv("GITHUB_RUN_ATTEMPT", raising=False)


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


@pytest.mark.parametrize("scope", ["full", "tessella", "certificate-refresh"])
def test_active_reservation_admits_only_the_reserved_commit(scope):
    assert gr.evaluate("workflow_dispatch", scope, RELEASE_SHA, reservation(), NOW)["decision"] == "run"
    assert gr.evaluate("workflow_dispatch", scope, OTHER_SHA, reservation(), NOW)["decision"] == "defer"
    # Hosted core runs never use the GPU and are never held back.
    assert gr.evaluate("workflow_dispatch", "core", OTHER_SHA, reservation(), NOW)["decision"] == "run"


@pytest.mark.parametrize("event", ["schedule", "workflow_dispatch"])
def test_reserved_commit_yields_to_the_run_that_already_holds_the_runner(event):
    holder = [{"id": 5, "html_url": "https://example.invalid/runs/5"}]
    result = gr.evaluate(event, "full", RELEASE_SHA, reservation(), NOW, lambda sha: None, lambda data: holder)
    assert result["decision"] == "defer" and "runs/5" in result["reason"]
    # Without a reservation nobody asks GitHub, and runs share the queue.
    assert gr.evaluate(event, "full", RELEASE_SHA, None, NOW, None, lambda data: 1 / 0)["decision"] == "run"


def test_nightly_on_the_reserved_commit_reuses_existing_green_evidence():
    calls = []

    def found(sha):
        calls.append(sha)
        return {"id": 42, "html_url": "https://example.invalid/runs/42"}

    result = gr.evaluate("schedule", "", RELEASE_SHA, reservation(), NOW, found)
    assert calls == [RELEASE_SHA]
    assert result["decision"] == "defer" and result["reused_run"].endswith("/42")
    # With neither evidence nor a run in flight, the nightly is the candidate run.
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
# Live runs as GitHub reports them
# ---------------------------------------------------------------------------

class GitHub:
    """Answers the two endpoints competing_runs reads."""

    def __init__(self, monkeypatch):
        self.runs: dict[int, dict] = {}
        self.leases: dict[int, tuple[str, str | None] | None] = {}
        monkeypatch.setattr("scripts.require_full_ci.api_items", self.items)

    def add(self, run_id, sha=RELEASE_SHA, lease=None, created=NOW, event="workflow_dispatch",
            status="in_progress", title="CI (full)", workflow="ci.yml"):
        self.runs[run_id] = {"id": run_id, "head_sha": sha, "event": event, "status": status, "workflow": workflow,
                             "display_title": title, "created_at": gr._fmt(created)}
        self.leases[run_id] = lease

    def items(self, endpoint, key):
        if key == "jobs":
            lease = self.leases[int(endpoint.split("/runs/")[1].split("/")[0])]
            jobs = [{"name": "CI Preflight", "status": "completed", "conclusion": "success"}]
            return jobs + ([{"name": gr.LEASE_JOB, "status": lease[0], "conclusion": lease[1]}] if lease else [])
        workflow = endpoint.split("/workflows/")[1].split("/")[0]
        status = endpoint.split("status=")[1].split("&")[0]
        return [r for r in self.runs.values() if r["workflow"] == workflow and r["status"] == status]


GRANTED, DENIED, WAITING = ("completed", "success"), ("completed", "skipped"), ("queued", None)
BEFORE, DURING = NOW - timedelta(hours=2), NOW - timedelta(minutes=10)


@pytest.mark.parametrize("run,competes", [
    (dict(run_id=1, sha=OTHER_SHA, lease=GRANTED, created=BEFORE), True),       # a nightly already running
    (dict(run_id=1, sha=OTHER_SHA, lease=GRANTED, workflow="certificate-refresh.yml", title="x"), True),
    (dict(run_id=1, lease=GRANTED), True),                                      # in-flight duplicate
    (dict(run_id=1, lease=WAITING), True),                                      # older, still undecided
    (dict(run_id=1, lease=None, status="queued"), True),
    (dict(run_id=99, lease=GRANTED), True),                                     # admitted first, whatever its ID
    (dict(run_id=99, lease=WAITING), False),                                    # newer: it yields to us
    (dict(run_id=1, sha=OTHER_SHA, lease=WAITING, created=BEFORE), True),       # may have passed before we reserved
    (dict(run_id=1, sha=OTHER_SHA, lease=WAITING, created=DURING), False),      # will defer itself
    (dict(run_id=1, lease=DENIED), False),
    (dict(run_id=1, lease=("completed", "failure")), False),
    (dict(run_id=1, lease=GRANTED, status="completed"), False),
    (dict(run_id=1, lease=None, title=gr.CORE_TITLE), False),                   # hosted core run
    (dict(run_id=1, lease=None, event="push"), False),
    (dict(run_id=50, lease=GRANTED), False),                                    # ourselves
])
def test_competing_runs_are_read_from_their_lease(monkeypatch, run, competes):
    github = GitHub(monkeypatch)
    github.add(**run)
    found = gr.competing_runs("r", json.loads(reservation()), 50)
    assert [r["id"] for r in found] == ([run["run_id"]] if competes else [])


def test_a_lease_inside_a_reusable_workflow_counts(monkeypatch):
    github = GitHub(monkeypatch)
    github.add(1, sha=OTHER_SHA, lease=GRANTED, workflow="certificate-refresh.yml")
    monkeypatch.setattr(gr, "LEASE_JOB", "GPU Lease / GPU Lease")
    jobs = github.items("repos/r/actions/runs/1/jobs", "jobs")
    monkeypatch.undo()
    monkeypatch.setattr("scripts.require_full_ci.api_items", lambda endpoint, key: jobs)
    assert jobs[-1]["name"] == "GPU Lease / GPU Lease" and gr._lease("r", {"id": 1}) == "granted"


def test_two_undecided_runs_on_the_reserved_commit_admit_exactly_the_older(monkeypatch):
    github = GitHub(monkeypatch)
    github.add(10, lease=WAITING)
    github.add(11, lease=WAITING)
    data = json.loads(reservation())
    assert gr.competing_runs("r", data, 10) == []
    assert [r["id"] for r in gr.competing_runs("r", data, 11)] == [10]


def test_evaluate_cli_fails_closed_when_github_cannot_be_read(monkeypatch):
    def down(endpoint, key):
        raise subprocess.CalledProcessError(1, "gh")

    monkeypatch.setattr("scripts.require_full_ci.api_items", down)
    monkeypatch.setenv(gr.VARIABLE, reservation())
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    argv = ["evaluate", "--event", "workflow_dispatch", "--scope", "full", "--repository", "r",
            "--run-id", "50", "--now", "2026-12-13T12:00:00Z", "--sha"]
    with pytest.raises(subprocess.CalledProcessError):
        gr.main([*argv, RELEASE_SHA])
    # Another commit is refused without asking; certificate refresh turns that into a failure.
    assert gr.main([*argv, OTHER_SHA]) == 0
    assert gr.main([*argv, OTHER_SHA, "--require-run"]) == 1


def test_reserve_names_the_runs_to_wait_for(monkeypatch, capsys):
    github = GitHub(monkeypatch)
    github.add(7, sha=OTHER_SHA, lease=GRANTED, created=BEFORE)
    calls = []

    def gh(*args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout="4321\n" if args[0] == "api" else "")

    monkeypatch.setattr(gr, "_gh", gh)
    assert gr.main(["reserve", "--repository", "r", "--sha", RELEASE_SHA, "--owner", "x", "--version", "1.54.0"]) == 0
    assert calls and "gh run cancel 7" in capsys.readouterr().out
    # The reservation records the newest run, so older runs cannot be rerun onto the runner.
    assert calls[0][:2] == ("api", "repos/r/actions/runs?per_page=1")
    stored = json.loads(calls[1][calls[1].index("--body") + 1])
    assert stored["after_run_id"] == 4321


# ---------------------------------------------------------------------------
# Queue simulation: GPU jobs take the shared lock one by one, so the jobs of two
# admitted runs interleave. Admission uses the real decision and live-run check.
# ---------------------------------------------------------------------------

@dataclass
class Run:
    number: int
    sha: str
    arrive: int
    event: str = "workflow_dispatch"
    jobs: int = 4
    cancelled_at: int | None = None
    decision: str = ""
    gpu: list = field(default_factory=list)


def simulate(monkeypatch, runs, window, minutes=20, decide_after=5):
    """Admission is decided ``decide_after`` minutes after arrival; the lock is per job, first come first served."""
    github, queue, busy_until, current = GitHub(monkeypatch), [], 0, None
    remaining = {run.number: run.jobs for run in runs}
    for minute in range(24 * 60):
        for run in runs:
            live = github.runs.get(run.number)
            if run.arrive == minute:
                github.add(run.number, run.sha, created=NOW + timedelta(minutes=minute), event=run.event)
            if run.arrive + decide_after == minute:
                raw = None
                if window and window[0] <= minute < window[1]:
                    raw = json.dumps(gr.make_reservation(RELEASE_SHA, "x", "1", (window[1] - window[0]) / 60,
                                                         NOW + timedelta(minutes=window[0])))
                run.decision = gr.evaluate(run.event, "full", run.sha, raw, NOW + timedelta(minutes=minute), None,
                                           lambda data, me=run: gr.competing_runs("r", data, me.number))["decision"]
                github.leases[run.number] = GRANTED if run.decision == "run" else DENIED
                if run.decision == "run":
                    queue.append(run)  # one queued job at a time, like jobs racing for the lock
            if live and run.cancelled_at == minute:
                live["status"] = "completed"
                queue = [item for item in queue if item is not run]
                if current is run:
                    run.gpu[-1] = (run.gpu[-1][0], minute)
                    busy_until, current = minute, None
        if minute >= busy_until:
            if current is not None:
                remaining[current.number] -= 1
                if remaining[current.number]:
                    queue.append(current)
                else:
                    github.runs[current.number]["status"] = "completed"
                current = None
            if queue:
                current = queue.pop(0)
                busy_until = minute + minutes
                current.gpu.append((minute, busy_until))
    return runs


def _intruders(runs, release):
    start, end = release.gpu[0][0], release.gpu[-1][1]
    return [run.number for run in runs if run is not release for s, e in run.gpu if s < end and e > start]


def test_job_locks_alone_interleave_two_runs(monkeypatch):
    """The reason a reservation must admit one run: without it the queue mixes them."""
    release, other = Run(1, RELEASE_SHA, 0), Run(2, OTHER_SHA, 1)
    simulate(monkeypatch, [release, other], None)
    assert _intruders([release, other], release)


@pytest.mark.parametrize("sha,arrive,event", [
    (OTHER_SHA, 31, "schedule"), (OTHER_SHA, 31, "workflow_dispatch"), (RELEASE_SHA, 31, "schedule"),
    (RELEASE_SHA, 31, "workflow_dispatch"), (RELEASE_SHA, 60, "schedule")],
    ids=["other-nightly", "other-manual", "same-sha-nightly", "same-sha-manual", "late-duplicate"])
def test_nothing_interleaves_with_the_reserved_release(monkeypatch, sha, arrive, event):
    release, other = Run(1, RELEASE_SHA, 30), Run(2, sha, arrive, event)
    simulate(monkeypatch, [release, other], (20, 600))
    assert release.decision == "run" and len(release.gpu) == release.jobs
    assert other.decision == "defer" and other.gpu == []


def test_release_behind_an_active_nightly_is_told_to_wait_then_runs_alone(monkeypatch):
    nightly, early, release = Run(1, OTHER_SHA, 0, "schedule"), Run(2, RELEASE_SHA, 30), Run(3, RELEASE_SHA, 120)
    simulate(monkeypatch, [nightly, early, release], (20, 600))
    assert [r.decision for r in (nightly, early, release)] == ["run", "defer", "run"]
    assert _intruders([nightly, early, release], release) == []


def test_cancelling_the_holder_frees_the_reserved_window(monkeypatch):
    nightly, release = Run(1, OTHER_SHA, 0, "schedule", cancelled_at=40), Run(2, RELEASE_SHA, 41)
    simulate(monkeypatch, [nightly, release], (20, 600))
    assert release.decision == "run" and _intruders([nightly, release], release) == []


def test_nightly_coverage_returns_when_the_reservation_expires(monkeypatch):
    release, nightly = Run(1, RELEASE_SHA, 30), Run(2, OTHER_SHA, 200, "schedule")
    simulate(monkeypatch, [release, nightly], (20, 150))
    assert nightly.decision == "run" and len(nightly.gpu) == nightly.jobs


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
    # A core dispatch may cancel only another core dispatch, never a full run on the same ref.
    assert ("github.event_name == 'workflow_dispatch' && inputs.scope == 'core' && "
            "format('manual-{0}', github.ref_name)") in ci["group"]
    assert gr.CORE_TITLE == "CI ({0})".format("core")
    assert "format('CI ({0})', inputs.scope)" in workflows["ci.yml"]["run-name"]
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
    cert_jobs = workflows["certificate-refresh.yml"]["jobs"]
    assert cert_jobs["gpu-lease"]["name"] == jobs["gpu-lease"]["name"] == gr.LEASE_JOB
    assert cert_jobs["gpu-lease"]["uses"] == "./.github/workflows/gpu-lease.yml"
    assert cert_jobs["gpu-lease"]["with"]["ref"] == "${{ github.sha }}"
    lease_job = workflows["gpu-lease.yml"]["jobs"]["lease"]
    assert "evaluate --require-run" in lease_job["steps"][-1]["run"]
    assert lease_job["steps"][0]["with"]["ref"] == "${{ inputs.ref }}"
    assert cert_jobs["build-wheel-windows"]["needs"] == "gpu-lease" and "gpu-lease" in cert_jobs["refresh"]["needs"]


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
    assert "scripts.gpu_reservation evaluate" in step["run"] and '--run-id "$GITHUB_RUN_ID"' in step["run"]


def test_drift_checks_gate_the_hosted_acceptance_matrix_too(workflows):
    jobs = workflows["ci.yml"]["jobs"]
    if ACCEPT_LEGACY_RELEASE_WORKFLOW and "release-drift" not in jobs:
        return
    versions = next(s for s in jobs["preflight"]["steps"] if "release_drift_check.py versions" in s.get("run", ""))
    assert versions["if"] == "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
    cheap = {"preflight", "terrain-golden-paths", "prepare-lfs-fixtures", "build-vtpack-fixture", "build-docs",
             "gpu-reservation", "release-drift", "gpu-lease", "pr-core-success", "full-acceptance-summary"}
    assert {"test-rust", "test-orbis-wasm", "test-python-slow"} <= set(jobs["full-acceptance-summary"]["needs"])

    def reaches(name, target):
        needs = jobs[name].get("needs", [])
        needs = [needs] if isinstance(needs, str) else needs
        return target in needs or any(reaches(n, target) for n in needs)

    for name in jobs["full-acceptance-summary"]["needs"]:
        if name not in cheap:
            assert reaches(name, "release-drift"), f"{name} can start before the drift checks pass"
            # A failed drift check must skip the job: no status function may bypass it.
            assert not any(f in jobs[name].get("if", "") for f in ("always()", "failure()", "cancelled()")), name
    assert all(reaches(name, "preflight") for name in jobs if name != "preflight")


def test_a_deferred_run_cannot_emit_a_passing_summary(workflows):
    jobs = workflows["ci.yml"]["jobs"]
    if ACCEPT_LEGACY_RELEASE_WORKFLOW and "gpu-lease" not in jobs:
        return
    summary = jobs["full-acceptance-summary"]
    assert {"gpu-reservation", "gpu-lease"} <= set(summary["needs"])
    enforce = next(s for s in summary["steps"] if "check_selected()" in s.get("run", ""))
    assert "needs.gpu-reservation.outputs.decision }}' != 'run'" in enforce["run"]
    assert "needs.gpu-lease.result }}' != 'success'" in enforce["run"]


# ---------------------------------------------------------------------------
# "Re-run failed jobs" keeps the first attempt's lease: every GPU job rechecks.
# ---------------------------------------------------------------------------

RECHECK = "./.github/actions/gpu-lease-recheck"
SETUP_STEPS = ("actions/checkout@", "./.github/actions/isolated-python")


def _nvidia_jobs(workflows):
    for name, data in workflows.items():
        for job_name, job in data.get("jobs", {}).items():
            if "gpu-nvidia" in str(job.get("runs-on", "")):
                yield name, job_name, job


def _recheck_problems(workflows):
    """Every NVIDIA job must recheck its lease right after checkout and Python setup."""
    problems = []
    for name, job_name, job in _nvidia_jobs(workflows):
        steps = job.get("steps", [])
        guards = [i for i, step in enumerate(steps) if step.get("uses") == RECHECK]
        if len(guards) != 1:
            problems.append(f"{name}:{job_name} has {len(guards)} lease rechecks")
            continue
        guard = steps[guards[0]]
        before = steps[:guards[0]]
        work = [s.get("name") or s.get("uses") for s in before
                if not str(s.get("uses", "")).startswith(SETUP_STEPS) and not str(s.get("name", "")).startswith("Initialize")]
        if work:
            problems.append(f"{name}:{job_name} runs {work} before the lease recheck")
        if not any(str(s.get("uses", "")).startswith("actions/checkout@") for s in before):
            problems.append(f"{name}:{job_name} rechecks before checking out the script")
        if guard.get("with", {}).get("reservation") != "${{ vars.FORGE3D_RELEASE_RESERVATION }}":
            problems.append(f"{name}:{job_name} does not pass the reservation")
        if "physical_windows_gpu" in str(job.get("runs-on")) and guard.get("if") != "inputs.physical_windows_gpu":
            problems.append(f"{name}:{job_name} rechecks only some GPU legs")
        granted = job.get("permissions") or data_permissions(workflows[name])
        if granted.get("actions") != "read":
            problems.append(f"{name}:{job_name} cannot read the runs it must yield to")
    return problems


def data_permissions(data):
    return data.get("permissions") or {}


def test_every_nvidia_job_rechecks_its_lease_on_a_rerun(workflows):
    if ACCEPT_LEGACY_RELEASE_WORKFLOW and "gpu-lease" not in workflows["ci.yml"]["jobs"]:
        return
    jobs = {(name, job) for name, job, _ in _nvidia_jobs(workflows)}
    assert {("ci.yml", "test-nephele-gpu"), ("ci.yml", "test-anamnesis-restoration"),
            ("test-python-wheel.yml", "test"), ("determinism-matrix.yml", "render-nvidia"),
            ("certificate-refresh.yml", "refresh")} <= jobs
    assert _recheck_problems(workflows) == []
    # The callers grant what the reusable children request.
    assert workflows["ci.yml"]["permissions"]["actions"] == "read"
    action = yaml.load((ROOT / ".github/actions/gpu-lease-recheck/action.yml").read_text(encoding="utf-8"),
                       Loader=yaml.BaseLoader)
    (step,) = action["runs"]["steps"]
    assert step["if"] == "github.run_attempt != '1'"
    assert "gpu_reservation evaluate --require-run" in step["run"] and "exit $LASTEXITCODE" in step["run"]
    for flag in ('--sha "$env:GITHUB_SHA"', '--run-id "$env:GITHUB_RUN_ID"', '--repository "$env:GITHUB_REPOSITORY"'):
        assert flag in step["run"]
    assert step["env"]["FORGE3D_RELEASE_RESERVATION"] == "${{ inputs.reservation }}"


@pytest.mark.parametrize("break_it", ["drop", "late", "no-permission", "unconditional-leg"])
def test_lease_recheck_contract_rejects_a_missing_or_late_guard(workflows, break_it):
    if ACCEPT_LEGACY_RELEASE_WORKFLOW and "gpu-lease" not in workflows["ci.yml"]["jobs"]:
        return
    import copy

    broken = copy.deepcopy(workflows)
    if break_it == "unconditional-leg":
        steps = broken["test-python-wheel.yml"]["jobs"]["test"]["steps"]
        next(s for s in steps if s.get("uses") == RECHECK).pop("if")
    elif break_it == "no-permission":
        broken["determinism-matrix.yml"]["permissions"].pop("actions")
    else:
        steps = broken["ci.yml"]["jobs"]["test-nephele-gpu"]["steps"]
        guard = next(s for s in steps if s.get("uses") == RECHECK)
        steps.remove(guard)
        if break_it == "late":
            steps.append(guard)
    assert _recheck_problems(broken)


def _recheck(monkeypatch, sha, run_id=50):
    monkeypatch.setenv(gr.VARIABLE, reservation())
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    return gr.main(["evaluate", "--require-run", "--event", "workflow_dispatch", "--scope", "full",
                    "--sha", sha, "--repository", "r", "--run-id", str(run_id), "--now", "2026-12-13T12:00:00Z"])


def test_rerun_of_an_old_admitted_run_cannot_compete_with_the_release(monkeypatch):
    github = GitHub(monkeypatch)
    # Run 3 was admitted before the reservation; its failed jobs are rerun later.
    github.add(3, sha=OTHER_SHA, lease=GRANTED, created=BEFORE)
    github.add(60, lease=GRANTED, created=DURING)  # the admitted release run
    assert _recheck(monkeypatch, OTHER_SHA, run_id=3) == 1
    # Even on the reserved commit, a stale run yields to the admitted release run.
    github.add(4, lease=GRANTED, created=BEFORE)
    assert _recheck(monkeypatch, RELEASE_SHA, run_id=4) == 1
    # The release run's own rerun proceeds once nothing else holds the runner.
    github.runs[3]["status"] = github.runs[4]["status"] = "completed"
    assert _recheck(monkeypatch, RELEASE_SHA, run_id=60) == 0


def _gpu_lock_problems(workflows):
    """The queued GPU lock sits on every GPU job of ci.yml and never on the whole workflow."""
    problems = []
    ci = workflows["ci.yml"]
    group = str((ci.get("concurrency") or {}).get("group", ""))
    if gr.GPU_GROUP in group or "queue" in (ci.get("concurrency") or {}):
        problems.append("ci.yml holds the GPU lock for the whole workflow")
    expected = {"group": gr.GPU_GROUP, "cancel-in-progress": "false", "queue": "max"}
    for name, job in ci["jobs"].items():
        if _uses_self_hosted(job, workflows) and job.get("concurrency") != expected:
            problems.append(f"{name} runs on the GPU without the queued lock")
    return problems


@pytest.mark.parametrize("break_it", ["workflow-lock", "job-unlocked", "job-cancellable"])
def test_per_job_gpu_lock_contract_has_negative_controls(workflows, break_it):
    import copy

    if ACCEPT_LEGACY_RELEASE_WORKFLOW and "gpu-lease" not in workflows["ci.yml"]["jobs"]:
        return
    assert _gpu_lock_problems(workflows) == []
    broken = copy.deepcopy(workflows)
    job = broken["ci.yml"]["jobs"]["test-tessella-gpu"]
    if break_it == "workflow-lock":
        broken["ci.yml"]["concurrency"]["group"] += f"-{gr.GPU_GROUP}"
    elif break_it == "job-unlocked":
        job.pop("concurrency")
    else:
        job["concurrency"]["cancel-in-progress"] = "true"
    assert _gpu_lock_problems(broken)



# ---------------------------------------------------------------------------
# Rerun admission before assignment: GitHub evaluates a job's ``if`` before it
# routes the job to a runner, so a stale rerun never reaches the NVIDIA runner.
# ---------------------------------------------------------------------------

def _admission_problems(workflows):
    problems = []
    expression = " ".join(gr.RERUN_ADMISSION.split())
    for name, job_name, job in _nvidia_jobs(workflows):
        condition = " ".join(str(job.get("if", "")).split())
        if "physical_windows_gpu" in str(job.get("runs-on")):
            ok = condition == f"(!inputs.physical_windows_gpu) || ({expression})"
        else:
            ok = condition.endswith(f") && ({expression})") or condition == f"({expression})"
        if not ok:
            problems.append(f"{name}:{job_name} reaches the runner on a rerun without admission")
    jobs = workflows["ci.yml"]["jobs"]
    for job_name, job in jobs.items():
        if job.get("uses") and _uses_self_hosted(job, workflows):
            condition = " ".join(str(job.get("if", "")).split())
            if not condition.endswith(f") && ({expression})"):
                problems.append(f"ci.yml:{job_name} calls GPU work on a rerun without admission")
    return problems


def test_every_gpu_job_is_admitted_before_assignment_on_a_rerun(workflows):
    if ACCEPT_LEGACY_RELEASE_WORKFLOW and "gpu-lease" not in workflows["ci.yml"]["jobs"]:
        return
    assert _admission_problems(workflows) == []
    callers = {n for n, j in workflows["ci.yml"]["jobs"].items() if j.get("uses") and _uses_self_hosted(j, workflows)}
    assert callers == {"test-python-full-windows", "determinism-render"}


@pytest.mark.parametrize("break_it", ["drop", "or", "caller", "leg"])
def test_rerun_admission_contract_rejects_a_bypass(workflows, break_it):
    import copy

    if ACCEPT_LEGACY_RELEASE_WORKFLOW and "gpu-lease" not in workflows["ci.yml"]["jobs"]:
        return
    broken = copy.deepcopy(workflows)
    jobs = broken["ci.yml"]["jobs"]
    if break_it == "drop":
        jobs["test-nephele-gpu"]["if"] = jobs["test-nephele-gpu"]["if"].rsplit(" && ", 1)[0]
    elif break_it == "or":
        jobs["test-tessella-gpu"]["if"] = jobs["test-tessella-gpu"]["if"].replace(") &&\n", ") ||\n").replace(") && (", ") || (")
    elif break_it == "caller":
        jobs["determinism-render"]["if"] = "inputs.scope == 'full'"
    else:
        broken["test-python-wheel.yml"]["jobs"]["test"]["if"] = "always()"
    assert _admission_problems(broken)


AFTER = 1000


def _reserved(sha=RELEASE_SHA, after=AFTER, run_id=0):
    return json.dumps(gr.make_reservation(sha, "x", "1.54.0", 6, NOW - timedelta(hours=1), after, run_id))


@pytest.mark.parametrize("attempt,raw,sha,run_id,admitted", [
    (1, _reserved(), OTHER_SHA, 5, True),             # first attempts go through the hosted lease
    (2, None, OTHER_SHA, 5, True),                    # no reservation: reruns share the queue
    (2, "", OTHER_SHA, 5, True),
    (2, _reserved(), OTHER_SHA, AFTER + 5, False),    # another commit, even if newer
    (2, _reserved(), OTHER_SHA, 5, False),            # stale run on another commit
    (2, _reserved(), RELEASE_SHA, AFTER, False),      # created before the reservation, same commit
    (2, _reserved(), RELEASE_SHA, AFTER + 1, True),   # the release run's own retry
    (3, json.dumps({"sha": RELEASE_SHA}), RELEASE_SHA, 5, True),  # pre-upgrade reservation: commit only
    (2, _reserved(run_id=AFTER + 1), RELEASE_SHA, AFTER + 1, True),   # the pinned run's own retry
    (2, _reserved(run_id=AFTER + 1), RELEASE_SHA, AFTER + 2, False),  # another run on the same commit
    (2, _reserved(run_id=AFTER + 1), OTHER_SHA, AFTER + 1, False),
])
def test_rerun_admission_table(attempt, raw, sha, run_id, admitted):
    assert gr.rerun_admitted(attempt, raw, sha, run_id) is admitted


def test_rerun_admission_fails_closed_on_malformed_reservation():
    with pytest.raises(ValueError):
        gr.rerun_admitted(2, "{not json", RELEASE_SHA, AFTER + 1)
    with pytest.raises(SystemExit):
        gr.make_reservation(RELEASE_SHA, "x", "1", 1, NOW, -1)
    with pytest.raises(SystemExit):
        gr.make_reservation(RELEASE_SHA, "x", "1", 1, NOW, 0, -1)
    for bad in ("7", -3, True, 1.5):
        data = json.loads(_reserved()) | {"run_id": bad}
        assert gr.parse_reservation(json.dumps(data), NOW)[0] is None


# ---------------------------------------------------------------------------
# The pre-assignment expression and the on-runner evaluation agree on reruns
# ---------------------------------------------------------------------------

def _expired(sha=RELEASE_SHA, after=AFTER):
    return json.dumps(gr.make_reservation(sha, "x", "1.54.0", 6, NOW - timedelta(hours=7), after))


RAWS = {"none": None, "empty": "", "active": _reserved(), "expired": _expired(),
        "pinned": _reserved(run_id=AFTER + 1),
        "pre-upgrade": json.dumps({"sha": RELEASE_SHA}), "malformed": "{not json"}


@pytest.mark.parametrize("attempt", [1, 2, 3])
@pytest.mark.parametrize("raw", sorted(RAWS))
@pytest.mark.parametrize("sha", [RELEASE_SHA, OTHER_SHA])
@pytest.mark.parametrize("run_id", [5, AFTER, AFTER + 1])
@pytest.mark.parametrize("event", ["schedule", "workflow_dispatch"])
def test_evaluation_never_admits_a_rerun_the_expression_refused(attempt, raw, sha, run_id, event):
    try:
        expression = gr.rerun_admitted(attempt, RAWS[raw], sha, run_id)
    except ValueError:
        expression = False  # GitHub fails the job on a malformed variable
    decision = gr.evaluate(event, "full", sha, RAWS[raw], NOW, lambda found: None, lambda data: [],
                           attempt, run_id)
    if not expression:
        assert decision["decision"] == "defer", decision
    # Refusals that only the runner can see are about runtime state, never the variable alone.
    # A first attempt is decided by the hosted lease job, before any GPU assignment.
    if expression and decision["decision"] == "defer":
        assert raw in {"active", "pinned"} and (sha == OTHER_SHA or (raw == "pinned" and attempt == 1))


def test_an_expired_reservation_refuses_old_reruns_consistently_until_cleared(monkeypatch, capsys):
    raw = _expired()
    # Run 5 predates the reservation and is on another commit; GitHub skips its rerun.
    assert gr.rerun_admitted(2, raw, OTHER_SHA, 5) is False
    stale = gr.evaluate("workflow_dispatch", "full", OTHER_SHA, raw, NOW, None, None, 2, 5)
    assert stale["decision"] == "defer" and stale["stale"] == "true"
    assert "gpu_reservation release" in stale["reason"]
    # A first attempt is not filtered before assignment; the expired variable no longer defers it.
    first = gr.evaluate("workflow_dispatch", "full", OTHER_SHA, raw, NOW, None, None, 1, 5)
    assert first["decision"] == "run" and first["stale"] == "true"
    # Once cleared, both admit the rerun.
    assert gr.rerun_admitted(2, None, OTHER_SHA, 5) is True
    assert gr.evaluate("workflow_dispatch", "full", OTHER_SHA, None, NOW, None, None, 2, 5)["decision"] == "run"
    monkeypatch.setenv(gr.VARIABLE, raw)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    assert gr.main(["evaluate", "--require-run", "--event", "workflow_dispatch", "--scope", "full",
                    "--sha", OTHER_SHA, "--now", "2026-12-13T12:00:00Z"]) == 1
    out = capsys.readouterr().out
    assert "expired but is still set" in out and "rerun refused before assignment" in out


def test_a_newer_rerun_on_the_reserved_commit_still_yields_to_the_holder(monkeypatch):
    # The expression admits it (it cannot see holders); the runner check defers it.
    github = GitHub(monkeypatch)
    github.add(AFTER + 1, lease=GRANTED, created=DURING)
    assert gr.rerun_admitted(2, _reserved(), RELEASE_SHA, AFTER + 2) is True
    decision = gr.evaluate("workflow_dispatch", "full", RELEASE_SHA, _reserved(), NOW, None,
                           lambda data: gr.competing_runs("r", data, AFTER + 2), 2, AFTER + 2)
    assert decision["decision"] == "defer" and "held by" in decision["reason"]


def test_a_pinned_reservation_refuses_a_competing_same_commit_run_before_assignment():
    # Reservation after run 1000, release run 1001 pinned, a second dispatch 1002 on the same commit.
    raw = _reserved(run_id=AFTER + 1)
    # Its rerun is never assigned to the runner, so it cannot compete with the holder.
    assert gr.rerun_admitted(2, raw, RELEASE_SHA, AFTER + 2) is False
    rerun = gr.evaluate("workflow_dispatch", "full", RELEASE_SHA, raw, NOW, None, lambda data: [], 2, AFTER + 2)
    assert rerun["decision"] == "defer"
    # Its first attempt is deferred by the hosted lease job, before any GPU job exists.
    first = gr.evaluate("workflow_dispatch", "full", RELEASE_SHA, raw, NOW, None, lambda data: [], 1, AFTER + 2)
    assert first["decision"] == "defer" and "pinned to run 1001" in first["reason"]
    # The pinned run and its own reruns are admitted.
    for attempt in (1, 2):
        assert gr.evaluate("workflow_dispatch", "full", RELEASE_SHA, raw, NOW, None, lambda data: [],
                           attempt, AFTER + 1)["decision"] == "run"
    assert gr.rerun_admitted(2, raw, RELEASE_SHA, AFTER + 1) is True
    # A scheduled run on the reserved commit is deferred too: only the pinned run holds the window.
    assert gr.evaluate("schedule", "", RELEASE_SHA, raw, NOW, lambda sha: None, lambda data: [],
                       1, AFTER + 3)["decision"] == "defer"


def test_bind_pins_only_a_run_on_the_reserved_commit_created_after_it():
    raw = _reserved()
    bound = gr.bind_reservation(raw, {"id": AFTER + 1, "head_sha": RELEASE_SHA}, NOW)
    assert bound["run_id"] == AFTER + 1 and bound["after_run_id"] == AFTER
    # Binding the same run again is idempotent; moving it is refused.
    assert gr.bind_reservation(json.dumps(bound), {"id": AFTER + 1, "head_sha": RELEASE_SHA}, NOW) == bound
    for run, message in (({"id": AFTER + 2, "head_sha": RELEASE_SHA}, "already pinned"),):
        with pytest.raises(SystemExit, match=message):
            gr.bind_reservation(json.dumps(bound), run, NOW)
    for run, message in (({"id": AFTER + 1, "head_sha": OTHER_SHA}, "not the reserved"),
                         ({"id": AFTER, "head_sha": RELEASE_SHA}, "created before")):
        with pytest.raises(SystemExit, match=message):
            gr.bind_reservation(raw, run, NOW)
    for stale in (None, "", _expired()):
        with pytest.raises(SystemExit, match="nothing to bind"):
            gr.bind_reservation(stale, {"id": AFTER + 1, "head_sha": RELEASE_SHA}, NOW)


def test_bind_command_writes_the_pinned_reservation(monkeypatch, capsys):
    calls = []
    run = {"id": AFTER + 1, "head_sha": RELEASE_SHA}

    def gh(*args, **kwargs):
        calls.append(args)
        if args[:2] == ("variable", "get"):
            return subprocess.CompletedProcess(args, 0, stdout=_reserved())
        if args[0] == "api":
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps(run))
        return subprocess.CompletedProcess(args, 0, stdout="")

    monkeypatch.setattr(gr, "_gh", gh)
    assert gr.main(["bind", "--repository", "o/r", "--run-id", str(AFTER + 1), "--now", "2026-12-13T12:00:00Z"]) == 0
    (written,) = [c for c in calls if c[:2] == ("variable", "set")]
    assert json.loads(written[written.index("--body") + 1])["run_id"] == AFTER + 1


class _Variable:
    def __init__(self, monkeypatch, value, head="h" * 40):
        self.value, self.calls = value, []

        def gh(*args, **kwargs):
            self.calls.append(args)
            if args[:2] == ("variable", "get"):
                return subprocess.CompletedProcess(args, 0 if self.value else 1, stdout=self.value or "")
            if args[:2] == ("variable", "delete"):
                self.value = None
            return subprocess.CompletedProcess(args, 0, stdout=f"{head}\n" if args[0] == "api" else "")

        monkeypatch.setattr(gr, "_gh", gh)
        monkeypatch.setattr("scripts.require_full_ci.find_green_full_run", lambda repository, sha: None)

    def dispatched(self):
        return [c for c in self.calls if c[:2] == ("workflow", "run")]


def _resume(*extra):
    return gr.main(["resume", "--repository", "r", *extra])


def test_resume_refuses_while_the_reservation_is_active(monkeypatch, capsys):
    raw = json.dumps(gr.make_reservation(RELEASE_SHA, "x", "1", 6, datetime.now(timezone.utc)))
    variable = _Variable(monkeypatch, raw)
    assert _resume() == 1
    assert variable.value == raw and variable.dispatched() == []
    assert "Not resuming" in capsys.readouterr().out


def test_resume_clears_a_stale_reservation_then_restores_coverage(monkeypatch, capsys):
    variable = _Variable(monkeypatch, _expired())
    assert _resume("--dry-run") == 0
    assert variable.value and variable.dispatched() == []
    assert _resume() == 0
    assert variable.value is None and len(variable.dispatched()) == 1
    assert "Cleared the stale reservation" in capsys.readouterr().out


def test_resume_without_a_reservation_only_dispatches(monkeypatch):
    variable = _Variable(monkeypatch, None)
    assert _resume() == 0
    assert not [c for c in variable.calls if c[:2] == ("variable", "delete")] and len(variable.dispatched()) == 1


# ---------------------------------------------------------------------------
# The lease is decided when it is taken, not copied from admission
# ---------------------------------------------------------------------------

def test_the_lease_reevaluates_the_reservation_when_it_is_taken(workflows):
    jobs = workflows["ci.yml"]["jobs"]
    lease = jobs.get("gpu-lease", {"steps": []})
    run = "\n".join(step.get("run", "") for step in lease["steps"])
    if "scripts.gpu_reservation evaluate" not in run:
        assert ACCEPT_LEGACY_RELEASE_WORKFLOW, "the GPU lease must evaluate the reservation again"
        pytest.skip("legacy workflow: the lease records the admission decision")
    step = next(s for s in lease["steps"] if "scripts.gpu_reservation evaluate" in s.get("run", ""))
    assert "--require-run" in step["run"] and '--run-id "$GITHUB_RUN_ID"' in step["run"]
    assert step["env"]["FORGE3D_RELEASE_RESERVATION"] == "${{ vars.FORGE3D_RELEASE_RESERVATION }}"
    assert step["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert lease["permissions"] == {"contents": "read", "actions": "read"}
    assert "continue-on-error" not in step and "continue-on-error" not in lease
    # The grant is written only after the evaluation succeeded.
    assert step["run"].index("evaluate") < step["run"].index("GPU lease granted")


def test_a_reservation_set_after_admission_defers_the_lease(monkeypatch, capsys):
    """Admission ran before any reservation; the lease, taken later, sees it and fails."""
    assert gr.evaluate("workflow_dispatch", "full", OTHER_SHA, None, NOW)["decision"] == "run"
    monkeypatch.setenv(gr.VARIABLE, reservation())
    monkeypatch.setattr(gr, "competing_runs", lambda *args: [])
    code = gr.main(["evaluate", "--require-run", "--event", "workflow_dispatch", "--scope", "full",
                    "--sha", OTHER_SHA, "--repository", "r", "--run-id", "9", "--now", "2026-12-13T12:00:00Z"])
    assert code == 1 and "::error::GPU work deferred" in capsys.readouterr().out
    # Another run that took the runner meanwhile defers the reserved commit too.
    holder = [{"id": 5, "html_url": "https://example.invalid/runs/5"}]
    monkeypatch.setattr(gr, "competing_runs", lambda *args: holder)
    code = gr.main(["evaluate", "--require-run", "--event", "workflow_dispatch", "--scope", "full",
                    "--sha", RELEASE_SHA, "--repository", "r", "--run-id", "9", "--now", "2026-12-13T12:00:00Z"])
    assert code == 1 and "runs/5" in capsys.readouterr().out


def _explain_step(workflows):
    steps = workflows["ci.yml"]["jobs"]["full-acceptance-summary"]["steps"]
    return next((s for s in steps if s.get("name") == "Explain a rerun refused by an expired reservation"), None)


@pytest.mark.parametrize(("expires", "explained"), [("2000-01-01T00:00:00Z", True),
                                                     ("2999-01-01T00:00:00Z", False), ("", False)])
def test_a_rerun_refused_by_an_expired_reservation_is_explained(workflows, expires, explained, tmp_path):
    step = _explain_step(workflows)
    if step is None:
        assert ACCEPT_LEGACY_RELEASE_WORKFLOW, "the summary must explain a rerun refused by an expired reservation"
        pytest.skip("legacy workflow: no expired-reservation explanation")
    assert step["if"] == "github.run_attempt != '1' && vars.FORGE3D_RELEASE_RESERVATION != ''"
    assert "fromJSON(vars.FORGE3D_RELEASE_RESERVATION).expires_at" in step["env"]["EXPIRES_AT"]
    import shutil

    bash = shutil.which("bash")
    if bash is None or subprocess.run([bash, "-c", "date -u -d 2000-01-01T00:00:00Z +%s"],
                                      capture_output=True).returncode != 0:
        pytest.skip("needs bash with GNU date, as on the hosted Ubuntu runner")
    run = subprocess.run([bash, "-c", step["run"]], capture_output=True, text=True,
                         env={**os.environ, "EXPIRES_AT": expires, "GITHUB_REPOSITORY": "o/r"})
    assert run.returncode == 0, run.stderr
    assert ("expired at" in run.stdout) is explained
    if explained:
        assert "python -m scripts.gpu_reservation release --repository o/r" in run.stdout
