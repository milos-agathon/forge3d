"""Release reservation for the single NVIDIA runner.

GPU jobs of ``ci.yml`` and ``certificate-refresh.yml`` share one repository-wide
concurrency group with ``queue: max``, so they execute one at a time and a later
job does not evict a pending one. GitHub caps that queue at 100 pending entries
and orders it by when each job began waiting; it gives no priority, so the queue
alone cannot favour a release. The lock is held per job, so the jobs of two
admitted runs interleave. A release therefore also takes a reservation: the
repository variable ``FORGE3D_RELEASE_RESERVATION`` holding JSON

    {"sha": "<40 hex>", "owner": "<login>", "version": "1.54.0",
     "created_at": "...Z", "expires_at": "...Z", "after_run_id": <int>,
     "run_id": <int>}

``after_run_id`` is the newest Actions run in the repository when the
reservation was made; every run created later has a larger ID. ``run_id`` is 0
until the operator pins the reservation to the release acceptance run with
``bind``. Once it is pinned, only that run is admitted, and only its reruns can
be assigned to the runner: a second run on the same commit cannot compete.

Only repository administrators can write variables, which makes the reservation
protected. It expires after at most ``MAX_HOURS``. While it is active, exactly one
run is admitted: one on the reserved commit, when no other admitted run is still
active. Every other GPU run, scheduled or manual, is *deferred*: it records the
deferral, consumes no GPU time and cannot emit a passing Full Acceptance
Summary. Without a reservation, manual runs are admitted and share the queue.

Admission is read from GitHub: a run whose ``GPU Lease`` job succeeded holds the
runner until it completes. The lease is taken after the drift checks, so it runs
``evaluate --require-run`` again at that moment rather than copying the earlier
admission: a reservation set, pinned or taken by another run in between still
defers the run before any GPU job is queued. Of two runs that are both still undecided, the older
one wins. If GitHub cannot be read while a reservation is active, the evaluation
fails and the run gets no lease.

A scheduled run on a commit that already has an eligible green full summary is a
duplicate with or without a reservation: it reuses that evidence (found through
``scripts/require_full_ci.py``) and is deferred the same way.

"Re-run failed jobs" keeps the GPU Lease of the first attempt, so a rerun never
passes through the hosted admission jobs again. Two checks replace it:

* Before assignment, every GPU job's ``if`` ends with ``RERUN_ADMISSION``. GitHub
  evaluates it before routing the job to a runner. While a reservation variable
  is set, a rerun is assigned only if it is on the reserved commit, its run was
  created after the reservation and, once the reservation is pinned, it is the
  pinned run. A stale rerun is skipped and never reaches the runner. An expired reservation still blocks such reruns until
  ``release`` clears the variable.
* On the runner, ``.github/actions/gpu-lease-recheck`` repeats ``evaluate
  --require-run`` on any later attempt. It applies the same rule first, so it
  never admits a rerun that the expression refused, then adds what the
  expression cannot read: another run that already holds the runner.

GitHub expressions have no clock, so an expired reservation that is still set
keeps refusing other reruns before assignment. ``evaluate`` refuses them too
and reports ``stale=true``; ``release`` or ``resume`` clears the variable. The
Full Acceptance Summary of such a rerun names the expired reservation and the
command that clears it. Clearing it automatically would need a token that can
write repository variables, which ``GITHUB_TOKEN`` cannot.

Subcommands:

* ``evaluate`` (CI): decide ``run`` or ``defer`` and write job outputs.
* ``reserve`` / ``release`` (operator): set or clear the variable with ``gh``.
* ``bind`` (operator): pin the active reservation to the dispatched release
  acceptance run, after checking that the run is on the reserved commit and
  was created after the reservation. A pinned reservation cannot be moved.
  ``reserve`` lists runs that already hold the runner; the release is deferred
  until they finish or are cancelled.
* ``resume`` (operator): after a reservation ends, dispatch full acceptance on
  ``main`` when its head lacks eligible full evidence, restoring nightly coverage.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

VARIABLE = "FORGE3D_RELEASE_RESERVATION"
MAX_HOURS = 24
SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
GPU_GROUP = "forge3d-nvidia-gpu"
GPU_WORKFLOWS = ("ci.yml", "certificate-refresh.yml")
LEASE_JOB = "GPU Lease"
# ci.yml names manual runs after their scope; a core run never uses the GPU.
CORE_TITLE = "CI (core)"
ACTIVE_STATUSES = ("in_progress", "queued", "pending", "waiting", "requested")
# Appended (with &&) to the ``if`` of every job that can reach the NVIDIA runner.
RERUN_ADMISSION = (
    "github.run_attempt == '1' || vars.FORGE3D_RELEASE_RESERVATION == '' || "
    "(fromJSON(vars.FORGE3D_RELEASE_RESERVATION).sha == github.sha && "
    "github.run_id > fromJSON(vars.FORGE3D_RELEASE_RESERVATION).after_run_id && "
    "(fromJSON(vars.FORGE3D_RELEASE_RESERVATION).run_id == 0 || "
    "fromJSON(vars.FORGE3D_RELEASE_RESERVATION).run_id == github.run_id))")


def rerun_admitted(run_attempt: int, raw_reservation: str | None, sha: str, run_id: int) -> bool:
    """What ``RERUN_ADMISSION`` decides, for tests and operators (no expiry: GitHub has no clock)."""
    if run_attempt == 1 or not raw_reservation:
        return True
    data = json.loads(raw_reservation)  # GitHub fails the job on malformed JSON as well
    pinned = int(data.get("run_id") or 0)  # GitHub reads a missing field as null, equal to 0
    return (data.get("sha") == sha and run_id > int(data.get("after_run_id") or 0)
            and pinned in (0, run_id))


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _fmt(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_reservation(raw: str | None, now: datetime) -> tuple[dict[str, Any] | None, str]:
    """Return (active reservation or None, explanation). Malformed data is inactive but loud."""
    if not raw or not raw.strip():
        return None, "no reservation"
    try:
        data = json.loads(raw)
        sha, owner = data["sha"], data["owner"]
        created, expires = _parse_time(data["created_at"]), _parse_time(data["expires_at"])
    except (ValueError, KeyError, TypeError) as exc:
        return None, f"malformed reservation ignored: {type(exc).__name__}"
    if not SHA_PATTERN.match(str(sha)) or not owner:
        return None, "malformed reservation ignored: sha/owner"
    pinned = data.get("run_id", 0)
    if pinned is not None and (isinstance(pinned, bool) or not isinstance(pinned, int) or pinned < 0):
        return None, "malformed reservation ignored: run_id"
    if expires - created > timedelta(hours=MAX_HOURS):
        return None, f"reservation longer than {MAX_HOURS}h ignored"
    if now >= expires:
        return None, f"reservation for {sha} by {owner} expired at {_fmt(expires)}"
    return data, f"reservation for {sha} by {owner} active until {_fmt(expires)}"


def _lease(repository: str, run: dict[str, Any]) -> str:
    """``granted``, ``denied`` or ``undecided`` for an active run."""
    from scripts.require_full_ci import API_PAGE_SIZE, api_items

    jobs = api_items(f"repos/{repository}/actions/runs/{run['id']}/jobs"
                     f"?filter=latest&per_page={API_PAGE_SIZE}", "jobs")
    # A job inside a reusable workflow is listed as "<caller job> / <job>".
    lease = next((job for job in jobs if str(job.get("name")).split(" / ")[0] == LEASE_JOB), None)
    if lease is None or lease.get("status") != "completed":
        return "undecided"
    return "granted" if lease.get("conclusion") == "success" else "denied"


def competing_runs(repository: str, reservation: dict[str, Any],
                   run_id: int | None = None) -> list[dict[str, Any]]:
    """Active runs that hold the NVIDIA runner, or were first in line for it."""
    from scripts.require_full_ci import API_PAGE_SIZE, api_items

    active: dict[int, dict[str, Any]] = {}
    for workflow in GPU_WORKFLOWS:
        for status in ACTIVE_STATUSES:
            for run in api_items(f"repos/{repository}/actions/workflows/{workflow}/runs"
                                 f"?status={status}&per_page={API_PAGE_SIZE}", "workflow_runs"):
                if run.get("event") in {"schedule", "workflow_dispatch"} and run.get("display_title") != CORE_TITLE:
                    active[run["id"]] = run
    active.pop(run_id, None)
    competing = []
    for other in sorted(active, key=int):
        run = active[other]
        # An undecided run on another commit that started under this reservation
        # will defer itself, and a newer one on this commit yields to us.
        contender = ((run_id is None or other < run_id)
                     and (run.get("head_sha") == reservation["sha"]
                          or _parse_time(run["created_at"]) < _parse_time(reservation["created_at"])))
        lease = _lease(repository, run)
        if lease == "granted" or (lease == "undecided" and contender):
            competing.append(run)
    return competing


def stale_reservation(raw_reservation: str | None, now: datetime) -> bool:
    """A variable that is still set although it no longer reserves anything."""
    return bool(raw_reservation and raw_reservation.strip()) and parse_reservation(raw_reservation, now)[0] is None


def evaluate(event: str, scope: str, sha: str, raw_reservation: str | None, now: datetime,
             find_green: Callable[[str], dict | None] | None = None,
             find_competing: Callable[[dict[str, Any]], list[dict]] | None = None,
             run_attempt: int = 1, run_id: int | None = None) -> dict[str, str]:
    """Decide whether this run may consume the NVIDIA runner."""
    gpu_run = event == "schedule" or (event == "workflow_dispatch" and scope != "core")
    reservation, why = parse_reservation(raw_reservation, now)
    stale = stale_reservation(raw_reservation, now)
    if stale:
        why += "; the variable is still set: clear it with `python -m scripts.gpu_reservation release`"
    decision = {"decision": "run", "reason": why, "reserved_sha": "", "reused_run": "",
                "gpu": "true" if gpu_run else "false", "stale": "true" if stale else "false"}
    if reservation:
        decision["reserved_sha"] = reservation["sha"]
    if not gpu_run:
        return decision
    if run_attempt > 1:
        # The rule every GPU job's ``if`` applied before assignment. A rerun the
        # expression refused never reached the runner; refuse it here as well,
        # expired or not, so the two decisions cannot disagree.
        try:
            admitted = rerun_admitted(run_attempt, raw_reservation, sha, int(run_id or 0))
        except (ValueError, TypeError, AttributeError):
            admitted = False  # GitHub fails the job on a malformed variable as well
        if not admitted:
            decision.update(decision="defer", reason=f"deferred: rerun refused before assignment ({why})")
            return decision
    if reservation and reservation["sha"] != sha:
        decision.update(decision="defer", reason=f"deferred: {why}; this run is on {sha}")
        return decision
    pinned = int((reservation or {}).get("run_id") or 0)
    if pinned and run_id is not None and int(run_id) != pinned:
        decision.update(decision="defer", reason=f"deferred: {why}; the reservation is pinned to run {pinned}")
        return decision
    if event == "schedule" and find_green is not None:
        existing = find_green(sha)
        if existing:
            decision.update(decision="defer", reused_run=str(existing.get("html_url", existing.get("id"))),
                            reason=f"duplicate: eligible full evidence for {sha} already exists")
            return decision
    if reservation and find_competing is not None:
        holders = find_competing(reservation)
        if holders:
            names = ", ".join(str(run.get("html_url", run["id"])) for run in holders)
            decision.update(decision="defer", reason=f"deferred: the NVIDIA runner is held by {names}")
    return decision


def make_reservation(sha: str, owner: str, version: str, hours: float, now: datetime,
                     after_run_id: int = 0, run_id: int = 0) -> dict[str, Any]:
    if not SHA_PATTERN.match(sha):
        raise SystemExit(f"reservation SHA must be 40 lowercase hex characters: {sha!r}")
    if not 0 < hours <= MAX_HOURS:
        raise SystemExit(f"reservation length must be within (0, {MAX_HOURS}] hours")
    if after_run_id < 0:
        raise SystemExit("after_run_id must not be negative")
    if run_id < 0:
        raise SystemExit("run_id must not be negative")
    return {"sha": sha, "owner": owner, "version": version, "created_at": _fmt(now),
            "expires_at": _fmt(now + timedelta(hours=hours)), "after_run_id": int(after_run_id),
            "run_id": int(run_id)}


def bind_reservation(raw: str | None, run: dict[str, Any], now: datetime) -> dict[str, Any]:
    """Pin the active reservation to ``run``: the reserved commit, created after it."""
    reservation, why = parse_reservation(raw, now)
    if reservation is None:
        raise SystemExit(f"nothing to bind: {why}")
    run_id = int(run["id"])
    pinned = int(reservation.get("run_id") or 0)
    if pinned and pinned != run_id:
        raise SystemExit(f"the reservation is already pinned to run {pinned}; release and reserve again to move it")
    if run.get("head_sha") != reservation["sha"]:
        raise SystemExit(f"run {run_id} is on {run.get('head_sha')}, not the reserved {reservation['sha']}")
    if run_id <= int(reservation.get("after_run_id") or 0):
        raise SystemExit(f"run {run_id} was created before the reservation (after run {reservation['after_run_id']})")
    return {**reservation, "run_id": run_id}


def newest_run_id(repository: str) -> int:
    """The newest Actions run in the repository; later runs have larger IDs."""
    out = _gh("api", f"repos/{repository}/actions/runs?per_page=1", "--jq",
              ".workflow_runs[0].id // 0").stdout.strip()
    return int(out or 0)


def current_reservation(repository: str) -> str:
    """The variable's value, or "" when it is not set."""
    found = _gh("variable", "get", VARIABLE, "--repo", repository, check=False)
    return found.stdout.strip() if found.returncode == 0 else ""


def _gh(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], text=True, capture_output=True, check=check)


def _write_outputs(values: dict[str, str]) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            for key, value in values.items():
                handle.write(f"{key}={value}\n")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(f"GPU reservation: {values['decision']} ({values['reason']})\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--event", required=True)
    ev.add_argument("--scope", default="")
    ev.add_argument("--sha", required=True)
    ev.add_argument("--repository")
    ev.add_argument("--run-id", type=int, help="This run; required with --repository")
    ev.add_argument("--require-run", action="store_true", help="Fail instead of reporting a deferral")
    ev.add_argument("--run-attempt", type=int, default=int(os.environ.get("GITHUB_RUN_ATTEMPT") or 1),
                    help="This attempt (default: GITHUB_RUN_ATTEMPT)")
    ev.add_argument("--now")
    res = sub.add_parser("reserve")
    res.add_argument("--repository", required=True)
    res.add_argument("--sha", required=True)
    res.add_argument("--owner", required=True)
    res.add_argument("--version", required=True)
    res.add_argument("--hours", type=float, default=12)
    bind = sub.add_parser("bind")
    bind.add_argument("--repository", required=True)
    bind.add_argument("--run-id", type=int, required=True, help="The dispatched release acceptance run")
    bind.add_argument("--now")
    rel = sub.add_parser("release")
    rel.add_argument("--repository", required=True)
    resume = sub.add_parser("resume")
    resume.add_argument("--repository", required=True)
    resume.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    now = _parse_time(args.now) if getattr(args, "now", None) else datetime.now(timezone.utc)

    if args.command == "evaluate":
        finder = competing = None
        if args.repository:
            if args.run_id is None:
                parser.error("--repository needs --run-id")

            def competing(reservation: dict[str, Any]) -> list[dict]:
                return competing_runs(args.repository, reservation, args.run_id)

        if args.repository and args.event == "schedule":
            from scripts.require_full_ci import find_green_full_run

            def finder(sha: str) -> dict | None:
                try:
                    return find_green_full_run(args.repository, sha)
                except (subprocess.SubprocessError, OSError, ValueError, KeyError):
                    return None  # Without evidence, run normally rather than skip coverage.
        result = evaluate(args.event, args.scope, args.sha, os.environ.get(VARIABLE), now, finder,
                          competing, args.run_attempt, args.run_id)
        if result["stale"] == "true":
            print(f"::warning::{VARIABLE} has expired but is still set; it refuses other reruns until cleared.")
        _write_outputs(result)
        print(json.dumps(result, sort_keys=True))
        if result["decision"] == "defer":
            print(f"::{'error' if args.require_run else 'notice'}::GPU work deferred: {result['reason']}")
            return 1 if args.require_run else 0
        return 0
    if args.command == "reserve":
        data = make_reservation(args.sha, args.owner, args.version, args.hours, now,
                                newest_run_id(args.repository))
        _gh("variable", "set", VARIABLE, "--repo", args.repository, "--body", json.dumps(data))
        print(f"Reserved the NVIDIA runner: {json.dumps(data)}")
        for run in competing_runs(args.repository, data):
            print(f"::warning::{run.get('html_url', run['id'])} still holds the runner. The release run is deferred "
                  f"until it finishes or you cancel it: gh run cancel {run['id']} --repo {args.repository}")
        return 0
    if args.command == "bind":
        run = json.loads(_gh("api", f"repos/{args.repository}/actions/runs/{args.run_id}").stdout)
        data = bind_reservation(current_reservation(args.repository), run, now)
        _gh("variable", "set", VARIABLE, "--repo", args.repository, "--body", json.dumps(data))
        print(f"Pinned the reservation to run {args.run_id}: {json.dumps(data)}")
        return 0
    if args.command == "release":
        _gh("variable", "delete", VARIABLE, "--repo", args.repository, check=False)
        print("Reservation cleared.")
        return 0
    raw = current_reservation(args.repository)
    active, why = parse_reservation(raw, now)
    if active:
        print(f"Not resuming: {why}. Release it first: python -m scripts.gpu_reservation release "
              f"--repository {args.repository}")
        return 1
    if stale_reservation(raw, now):
        if args.dry_run:
            print(f"Would clear the stale reservation ({why}).")
        else:
            _gh("variable", "delete", VARIABLE, "--repo", args.repository, check=False)
            print(f"Cleared the stale reservation ({why}).")
    head = _gh("api", f"repos/{args.repository}/commits/main", "--jq", ".sha").stdout.strip()
    from scripts.require_full_ci import find_green_full_run

    if find_green_full_run(args.repository, head):
        print(f"main {head} already has eligible full evidence; nothing to resume.")
        return 0
    if args.dry_run:
        print(f"Would dispatch full acceptance on main {head}.")
        return 0
    _gh("workflow", "run", "ci.yml", "--repo", args.repository, "--ref", "main", "-f", "scope=full")
    print(f"Dispatched full acceptance on main {head} to restore deferred nightly coverage.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
