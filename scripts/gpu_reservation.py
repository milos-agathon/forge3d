"""Release reservation for the single NVIDIA runner.

GPU-consuming runs of ``ci.yml`` and ``certificate-refresh.yml`` share one
repository-wide concurrency group with an unbounded queue, so they execute one
at a time and a later run never evicts a pending one. A shared group alone gives
no priority, so a release also takes a reservation: the repository variable
``FORGE3D_RELEASE_RESERVATION`` holding JSON

    {"sha": "<40 hex>", "owner": "<login>", "version": "1.54.0",
     "created_at": "...Z", "expires_at": "...Z"}

Only repository administrators can write variables, which makes the reservation
protected. It expires after at most ``MAX_HOURS``. While it is active a scheduled
run on any other commit is *deferred*: it records the deferral, consumes no GPU
time and cannot emit a passing Full Acceptance Summary. A scheduled run on a
commit that already has an eligible green full summary is a duplicate: it reuses
that evidence (found through ``scripts/require_full_ci.py``) and is deferred the
same way. Manual acceptance dispatches are never deferred; the reserved SHA is
the release candidate.

Subcommands:

* ``evaluate`` (CI): decide ``run`` or ``defer`` and write job outputs.
* ``reserve`` / ``release`` (operator): set or clear the variable with ``gh``.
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
    if expires - created > timedelta(hours=MAX_HOURS):
        return None, f"reservation longer than {MAX_HOURS}h ignored"
    if now >= expires:
        return None, f"reservation for {sha} by {owner} expired at {_fmt(expires)}"
    return data, f"reservation for {sha} by {owner} active until {_fmt(expires)}"


def evaluate(event: str, scope: str, sha: str, raw_reservation: str | None, now: datetime,
             find_green: Callable[[str], dict | None] | None = None) -> dict[str, str]:
    """Decide whether this run may consume the NVIDIA runner."""
    gpu_run = event == "schedule" or (event == "workflow_dispatch" and scope != "core")
    reservation, why = parse_reservation(raw_reservation, now)
    decision = {"decision": "run", "reason": why, "reserved_sha": "", "reused_run": "",
                "gpu": "true" if gpu_run else "false"}
    if reservation:
        decision["reserved_sha"] = reservation["sha"]
    if event != "schedule":
        # Manual acceptance (including the release candidate itself) is never deferred.
        return decision
    if reservation and reservation["sha"] != sha:
        decision.update(decision="defer", reason=f"deferred: {why}; this scheduled run is on {sha}")
        return decision
    if find_green is not None:
        existing = find_green(sha)
        if existing:
            decision.update(decision="defer", reused_run=str(existing.get("html_url", existing.get("id"))),
                            reason=f"duplicate: eligible full evidence for {sha} already exists")
    return decision


def make_reservation(sha: str, owner: str, version: str, hours: float, now: datetime) -> dict[str, str]:
    if not SHA_PATTERN.match(sha):
        raise SystemExit(f"reservation SHA must be 40 lowercase hex characters: {sha!r}")
    if not 0 < hours <= MAX_HOURS:
        raise SystemExit(f"reservation length must be within (0, {MAX_HOURS}] hours")
    return {"sha": sha, "owner": owner, "version": version, "created_at": _fmt(now),
            "expires_at": _fmt(now + timedelta(hours=hours))}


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
    ev.add_argument("--now")
    res = sub.add_parser("reserve")
    res.add_argument("--repository", required=True)
    res.add_argument("--sha", required=True)
    res.add_argument("--owner", required=True)
    res.add_argument("--version", required=True)
    res.add_argument("--hours", type=float, default=12)
    rel = sub.add_parser("release")
    rel.add_argument("--repository", required=True)
    resume = sub.add_parser("resume")
    resume.add_argument("--repository", required=True)
    resume.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    now = _parse_time(args.now) if getattr(args, "now", None) else datetime.now(timezone.utc)

    if args.command == "evaluate":
        finder = None
        if args.repository and args.event == "schedule":
            from scripts.require_full_ci import find_green_full_run

            def finder(sha: str) -> dict | None:
                try:
                    return find_green_full_run(args.repository, sha)
                except (subprocess.SubprocessError, OSError, ValueError, KeyError):
                    return None  # Without evidence, run normally rather than skip coverage.
        result = evaluate(args.event, args.scope, args.sha, os.environ.get(VARIABLE), now, finder)
        _write_outputs(result)
        print(json.dumps(result, sort_keys=True))
        if result["decision"] == "defer":
            print(f"::notice::GPU work deferred: {result['reason']}")
        return 0
    if args.command == "reserve":
        data = make_reservation(args.sha, args.owner, args.version, args.hours, now)
        _gh("variable", "set", VARIABLE, "--repo", args.repository, "--body", json.dumps(data))
        print(f"Reserved the NVIDIA runner: {json.dumps(data)}")
        return 0
    if args.command == "release":
        _gh("variable", "delete", VARIABLE, "--repo", args.repository, check=False)
        print("Reservation cleared.")
        return 0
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
