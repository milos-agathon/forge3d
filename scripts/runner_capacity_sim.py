#!/usr/bin/env python3
"""Simulate the physical-runner queue of a full CI run with 1..N runners (P2).

    python scripts/runner_capacity_sim.py fetch --run-id 49004640038 --output jobs.json
    python scripts/runner_capacity_sim.py simulate jobs.json --runners 1 2

``fetch`` records every job of a run: when it became ready (``created_at``),
when it started and finished, and whether it ran on the self-hosted runner.
``simulate`` replays the self-hosted jobs with their measured durations on
``k`` identical runners, first come first served as Actions assigns them.
A job that became ready when another self-hosted job finished (within
``--dependency-gap`` seconds) is treated as depending on it, so dependency
chains keep their order. Jobs matching ``--pinned`` (signing) may only use
runner 1: signing stays on approved infrastructure.

The replay with one runner must reproduce the measured span; the difference
is the model error reported next to every prediction.
"""
from __future__ import annotations

import argparse
import fnmatch
import heapq
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SELF_HOSTED = "self-hosted"


def _time(value: str | None) -> float | None:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() if value else None


def fetch(repository: str, run_id: int) -> list[dict[str, Any]]:
    raw = subprocess.run(["gh", "api", f"repos/{repository}/actions/runs/{run_id}/jobs?per_page=100&filter=latest",
                          "--paginate"], check=True, capture_output=True, text=True).stdout
    decoder, index, jobs = json.JSONDecoder(), 0, []
    while index < len(raw):
        rest = raw[index:].lstrip()
        if not rest:
            break
        page, consumed = decoder.raw_decode(rest)
        jobs += page["jobs"]
        index = len(raw) - len(rest) + consumed
    return [{"name": job["name"], "conclusion": job["conclusion"], "created": job["created_at"],
             "started": job["started_at"], "completed": job["completed_at"],
             "self_hosted": SELF_HOSTED in (job.get("labels") or []), "runner": job.get("runner_name")}
            for job in jobs]


def physical_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Self-hosted jobs that occupied a runner, with ready time and duration."""
    selected = []
    for job in jobs:
        start, end, ready = _time(job["started"]), _time(job["completed"]), _time(job["created"])
        if not job["self_hosted"] or job["conclusion"] == "skipped" or start is None or end is None or end <= start:
            continue
        selected.append({"name": job["name"], "ready": ready, "start": start, "end": end,
                         "duration": end - start, "conclusion": job["conclusion"]})
    return sorted(selected, key=lambda job: (job["ready"], job["start"], job["name"]))


def infer_dependencies(jobs: list[dict[str, Any]], gap: float) -> dict[str, tuple[str, float]]:
    """name -> (predecessor, delay) when a job became ready right after another finished."""
    dependencies = {}
    for job in jobs:
        candidates = [other for other in jobs
                      if other is not job and 0 <= job["ready"] - other["end"] <= gap]
        if candidates:
            predecessor = max(candidates, key=lambda other: other["end"])
            dependencies[job["name"]] = (predecessor["name"], job["ready"] - predecessor["end"])
    return dependencies


def simulate(jobs: list[dict[str, Any]], runners: int, *, gap: float = 90.0,
             pinned: tuple[str, ...] = ()) -> dict[str, Any]:
    if not jobs:
        return {"runners": runners, "jobs": 0, "span_minutes": 0.0}
    dependencies = infer_dependencies(jobs, gap)
    origin = min(job["ready"] for job in jobs)
    finish: dict[str, float] = {}
    free = [(origin, index) for index in range(runners)]
    heapq.heapify(free)
    pending = list(jobs)
    waits = []
    assignments = {}
    while pending:
        # The next job to start is the earliest-ready one whose predecessor finished.
        def ready_at(job):
            dependency = dependencies.get(job["name"])
            if dependency is None:
                return job["ready"]
            predecessor, delay = dependency
            return finish[predecessor] + delay if predecessor in finish else None

        available = [(ready_at(job), job) for job in pending if ready_at(job) is not None]
        ready, job = min(available, key=lambda item: (item[0], item[1]["ready"], item[1]["name"]))
        is_pinned = any(fnmatch.fnmatch(job["name"], pattern) for pattern in pinned)
        if is_pinned:
            runner_free = next(time for time, index in free if index == 0)
            index = 0
        else:
            runner_free, index = min(free)
        free.remove((runner_free, index))
        start = max(ready, runner_free)
        finish[job["name"]] = start + job["duration"]
        heapq.heappush(free, (finish[job["name"]], index))
        heapq.heapify(free)
        waits.append(start - ready)
        assignments[job["name"]] = index + 1
        pending.remove(job)
    longest = max(jobs, key=lambda job: job["duration"])
    return {"runners": runners, "jobs": len(jobs),
            "span_minutes": round((max(finish.values()) - origin) / 60, 1),
            "queue_wait_minutes": round(sum(waits) / 60, 1),
            "busy_minutes": round(sum(job["duration"] for job in jobs) / 60, 1),
            "longest_job": {"name": longest["name"], "minutes": round(longest["duration"] / 60, 1)},
            "dependencies": {name: predecessor for name, (predecessor, _) in dependencies.items()},
            "assignments": assignments}


def measured_span(jobs: list[dict[str, Any]]) -> float:
    return round((max(job["end"] for job in jobs) - min(job["ready"] for job in jobs)) / 60, 1) if jobs else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    get = sub.add_parser("fetch")
    get.add_argument("--repository", default="milos-agathon/forge3d")
    get.add_argument("--run-id", type=int, required=True)
    get.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("simulate")
    run.add_argument("jobs", type=Path)
    run.add_argument("--runners", type=int, nargs="+", default=[1, 2])
    run.add_argument("--dependency-gap", type=float, default=90.0)
    run.add_argument("--pinned", action="append", default=["*Certificate*", "*certificate*"])
    run.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        args.output.write_text(json.dumps(fetch(args.repository, args.run_id), indent=1) + "\n", encoding="utf-8")
        return 0
    jobs = physical_jobs(json.loads(args.jobs.read_text(encoding="utf-8")))
    report = {"measured_span_minutes": measured_span(jobs),
              "truncated_jobs": [job["name"] for job in jobs if job["conclusion"] in ("cancelled", "failure")],
              "simulations": [simulate(jobs, k, gap=args.dependency_gap, pinned=tuple(args.pinned))
                              for k in args.runners]}
    for result in report["simulations"]:
        print(f"{result['runners']} runner(s): span {result['span_minutes']} min, "
              f"queue wait {result['queue_wait_minutes']} min, busy {result['busy_minutes']} min, "
              f"longest {result['longest_job']['minutes']} min ({result['longest_job']['name']})")
    print(f"measured span {report['measured_span_minutes']} min; "
          f"{len(report['truncated_jobs'])} job(s) failed or were cancelled, so their durations are lower bounds")
    if args.output:
        args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
