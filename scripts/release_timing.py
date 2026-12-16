"""Read-only timing report for one Forge3D release candidate and its publication.

The report measures both release clocks from the release plan:

* Target A starts when the operator requests release of a version and stops when
  the remote tag, the GitHub release assets and the PyPI files are all verified.
* Target B starts at the first push of the versioned candidate and stops at the
  same verified publication.

Collection only reads the GitHub Actions API (25-item pages, every attempt), the
public PyPI JSON endpoint and Git tag objects. ``--save-raw`` stores the exact
collected records so a report can be replayed offline with ``--from-raw``.

Copied jobs from a rerun carry new IDs but identical runner, start and finish
times. They are deduplicated by (run, name, runner, start, finish) so a copy adds
zero time. Runner occupancy uses interval unions per runner. Unknown inputs, such
as a request timestamp that was never recorded, are reported as ``unknown``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlencode

API_PAGE_SIZE = 25
SUMMARY_JOB = "Full Acceptance Summary"
READY_JOB = "Release Bundle Ready"
GPU_LABEL = "gpu-nvidia"
HOSTED_GROUP = "GitHub-hosted (all)"
FAILED_CONCLUSIONS = frozenset({"failure", "cancelled", "timed_out"})
ALERT_SECONDS = 8 * 60
BUDGET_SECONDS = 10 * 60
UNKNOWN = "unknown"
# Only the operator's final remote check observes verification. An upload
# timestamp is an earlier lower bound: it can prove a miss but never a pass.
OBSERVED_VERIFICATION = "operator-verification"
ESTIMATED_VERIFICATION = "last-upload-estimate"
READY_OBSERVED = "release-bundle-ready"
READY_PROXY = "full-summary-proxy"


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------

def parse_time(value: str | None) -> datetime | None:
    if not value or value == UNKNOWN:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def iso(value: datetime | None) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ") if value else UNKNOWN


def iso_precise(value: datetime | None) -> str:
    """UTC timestamp that keeps microseconds, so a 600.001 s release is not stored as 600 s."""
    if not value:
        return UNKNOWN
    value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value.isoformat(timespec="microseconds" if value.microsecond else "seconds") + "Z"


def hms(seconds: float | None) -> str:
    if seconds is None:
        return UNKNOWN
    total = int(round(seconds))
    sign = "-" if total < 0 else ""
    total = abs(total)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{sign}{hours}h {minutes:02d}m {secs:02d}s"


def elapsed(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None:
        return None
    return (end - start).total_seconds()


def union_seconds(intervals: Iterable[tuple[datetime, datetime]]) -> float:
    """Length of the union of closed intervals; overlaps count once."""
    ordered = sorted((s, e) for s, e in intervals if e > s)
    total = 0.0
    current_start: datetime | None = None
    current_end: datetime | None = None
    for start, end in ordered:
        if current_end is None or start > current_end:
            if current_end is not None and current_start is not None:
                total += (current_end - current_start).total_seconds()
            current_start, current_end = start, end
        elif end > current_end:
            current_end = end
    if current_start is not None and current_end is not None:
        total += (current_end - current_start).total_seconds()
    return total


# ---------------------------------------------------------------------------
# Job normalisation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Job:
    run_id: int
    run_attempt: int
    name: str
    runner: str | None
    labels: tuple[str, ...]
    conclusion: str | None
    created: datetime | None
    started: datetime | None
    completed: datetime | None
    failed_steps: tuple[str, ...]
    reason: str | None

    @property
    def key(self) -> tuple[Any, ...]:
        return (self.run_id, self.name, self.runner, self.started, self.completed)

    @property
    def assigned(self) -> bool:
        return bool(self.runner) and self.started is not None and self.completed is not None

    @property
    def interval(self) -> tuple[datetime, datetime]:
        assert self.started is not None and self.completed is not None
        return self.started, self.completed

    @property
    def gpu(self) -> bool:
        return GPU_LABEL in self.labels


def normalise_job(raw: dict[str, Any], reasons: dict[str, str] | None = None) -> Job:
    failed_steps = tuple(
        step.get("name", "")
        for step in raw.get("steps") or []
        if step.get("conclusion") in FAILED_CONCLUSIONS
    )
    return Job(
        run_id=int(raw["run_id"]),
        run_attempt=int(raw.get("run_attempt") or 1),
        name=raw["name"],
        runner=raw.get("runner_name") or None,
        labels=tuple(raw.get("labels") or ()),
        conclusion=raw.get("conclusion"),
        created=parse_time(raw.get("created_at")),
        started=parse_time(raw.get("started_at")),
        completed=parse_time(raw.get("completed_at")),
        failed_steps=failed_steps,
        reason=(reasons or {}).get(str(raw.get("id"))),
    )


def dedupe(jobs: Iterable[Job]) -> list[Job]:
    """Drop rerun copies: identical run, name, runner, start and finish."""
    seen: dict[tuple[Any, ...], Job] = {}
    for job in sorted(jobs, key=lambda item: (item.run_attempt, item.name)):
        seen.setdefault(job.key, job)
    return list(seen.values())


# ---------------------------------------------------------------------------
# Analysis (pure; driven by collected or replayed raw data)
# ---------------------------------------------------------------------------

def _summary_success(jobs: list[Job], name: str) -> datetime | None:
    finished = [job.completed for job in jobs
                if job.name == name and job.conclusion == "success" and job.completed]
    return min(finished) if finished else None


def analyse_run(run: dict[str, Any], raw_jobs: list[dict[str, Any]],
                reasons: dict[str, str] | None = None) -> dict[str, Any]:
    jobs = dedupe(normalise_job(raw, reasons) for raw in raw_jobs)
    created = parse_time(run.get("created_at"))
    assigned = [job for job in jobs if job.assigned]
    runners: dict[str, list[Job]] = {}
    for job in assigned:
        # Every hosted job gets a fresh "GitHub Actions N" runner; group them.
        name = HOSTED_GROUP if (job.runner or "").startswith("GitHub Actions") else job.runner
        runners.setdefault(name or "", []).append(job)
    per_runner = {
        name: {"jobs": len(items), "assigned": hms(union_seconds(j.interval for j in items)),
               "assigned_seconds": union_seconds(j.interval for j in items)}
        for name, items in sorted(runners.items())
    }
    gpu_jobs = [job for job in assigned if job.gpu]
    failed = [job for job in assigned if job.conclusion in FAILED_CONCLUSIONS]
    failed_gpu = [job for job in failed if job.gpu]
    queue = [(job.created, job.started) for job in assigned
             if job.created and job.started and job.started > job.created]
    summary = _summary_success(jobs, SUMMARY_JOB)
    ready = _summary_success(jobs, READY_JOB)
    return {
        "run_id": run.get("id"),
        "event": run.get("event"),
        "head_sha": run.get("head_sha"),
        "attempts": int(run.get("run_attempt") or 1),
        "run_created": iso(created),
        "full_summary": iso(summary),
        "to_green_summary": hms(elapsed(created, summary)),
        "to_green_summary_seconds": elapsed(created, summary),
        "readiness": iso(ready),
        "jobs_reported": len(raw_jobs),
        "jobs_after_dedupe": len(jobs),
        "copied_jobs_dropped": len(raw_jobs) - len(jobs),
        "queue_union": hms(union_seconds(queue)),
        "gpu_assigned": hms(union_seconds(j.interval for j in gpu_jobs)),
        "gpu_assigned_seconds": union_seconds(j.interval for j in gpu_jobs),
        "failed_or_timed_out": hms(union_seconds(j.interval for j in failed_gpu)),
        "failed_or_timed_out_seconds": union_seconds(j.interval for j in failed_gpu),
        "failed_or_timed_out_all_runners": hms(union_seconds(j.interval for j in failed)),
        "runners": per_runner,
        "failures": [
            {"name": job.name, "attempt": job.run_attempt, "conclusion": job.conclusion,
             "runner": job.runner, "started": iso(job.started), "completed": iso(job.completed),
             "duration": hms(elapsed(job.started, job.completed)),
             "failed_steps": list(job.failed_steps), "reason": job.reason or UNKNOWN}
            for job in sorted(failed, key=lambda item: (item.started, item.name))
        ],
    }


def analyse_publication(raw: dict[str, Any]) -> dict[str, Any]:
    """Upload and remote-verification timestamps from publish runs and registries."""
    uploads: dict[str, datetime | None] = {}
    pushes = [parse_time(run.get("created_at")) for run in raw.get("publish_runs", [])
              if run.get("event") == "push"]
    tag_pushed = parse_time(raw.get("tag_pushed")) or min(filter(None, pushes), default=None)
    for run in raw.get("publish_runs", []):
        for job in dedupe(normalise_job(item) for item in run.get("jobs", [])):
            if job.conclusion != "success" or job.completed is None:
                continue
            if job.name.startswith("Upload Release Assets"):
                uploads["github_assets"] = max(filter(None, [uploads.get("github_assets"), job.completed]))
            elif job.name == "Publish":
                uploads["pypi"] = max(filter(None, [uploads.get("pypi"), job.completed]))
    pypi_files = raw.get("pypi_files") or []
    github_assets = raw.get("github_assets") or []
    last_pypi = max((parse_time(item.get("upload_time")) for item in pypi_files), default=None)
    last_asset = max((parse_time(item.get("updated_at")) for item in github_assets), default=None)
    verified = parse_time(raw.get("verified_at"))
    source = OBSERVED_VERIFICATION if verified else UNKNOWN
    if verified is None and last_pypi and last_asset:
        verified = max(last_pypi, last_asset)
        source = ESTIMATED_VERIFICATION
    return {
        "tag_pushed": iso(tag_pushed),
        "publish_attempts": len(raw.get("publish_runs", [])),
        "github_assets_uploaded": iso(uploads.get("github_assets")),
        "pypi_uploaded": iso(uploads.get("pypi")),
        "last_pypi_file": iso(last_pypi),
        "last_github_asset": iso(last_asset),
        "pypi_files": len(pypi_files),
        "github_assets": len(github_assets),
        "verified": iso(verified),
        "verification_source": source,
        "_verified": verified,
    }


def clocks(request: datetime | None, candidate: datetime | None, ready: datetime | None,
           verified: datetime | None, *, verification_source: str = UNKNOWN,
           ready_source: str = UNKNOWN) -> dict[str, Any]:
    """Both clocks. Only an observed final verification can meet the budget.

    An estimated end (the last upload) precedes the real verification, so an
    estimate above the budget is a miss and one within it stays unverified.
    """
    observed = verification_source == OBSERVED_VERIFICATION
    target_a = elapsed(request, verified)
    status = UNKNOWN
    if target_a is not None:
        status = "missed" if target_a > BUDGET_SECONDS else ("met" if observed else "unverified")
    basis = UNKNOWN if verified is None else ("observed" if observed else "estimated")
    return {
        "request": iso(request),
        "candidate_first_push": iso(candidate),
        "candidate_ready": iso(ready),
        "candidate_ready_source": ready_source if ready else UNKNOWN,
        "verification_source": verification_source if verified else UNKNOWN,
        "target_a": hms(target_a),
        "target_a_seconds": target_a,
        "target_a_status": status,
        "target_a_basis": basis if target_a is not None else UNKNOWN,
        "target_a_alert": target_a is not None and target_a >= ALERT_SECONDS,
        "target_b": hms(elapsed(candidate, verified)),
        "target_b_seconds": elapsed(candidate, verified),
        "target_b_basis": basis if elapsed(candidate, verified) is not None else UNKNOWN,
        "ready_to_request": hms(elapsed(ready, request)),
    }


def analyse(raw: dict[str, Any]) -> dict[str, Any]:
    runs = [analyse_run(item["run"], item["jobs"], item.get("reasons"))
            for item in raw.get("candidate_runs", [])]
    publication = analyse_publication(raw)
    observed_ready = [parse_time(run["readiness"]) for run in runs]
    proxy_ready = [parse_time(run["full_summary"]) for run in runs]
    ready = min(filter(None, observed_ready), default=None)
    ready_source = READY_OBSERVED
    if ready is None:
        # Without the bundle job the green summary is only a readiness proxy.
        ready = min(filter(None, proxy_ready), default=None)
        ready_source = READY_PROXY
    report = {
        "repository": raw.get("repository"),
        "version": raw.get("version") or UNKNOWN,
        "candidate_runs": runs,
        "publication": {k: v for k, v in publication.items() if not k.startswith("_")},
        "clocks": clocks(parse_time(raw.get("request_utc")),
                         parse_time(raw.get("candidate_first_push_utc")),
                         ready, publication["_verified"],
                         verification_source=publication["verification_source"],
                         ready_source=ready_source),
    }
    return report


# ---------------------------------------------------------------------------
# Collection (read-only)
# ---------------------------------------------------------------------------

def gh_api(endpoint: str, *, paginate: bool = False) -> Any:
    command = ["gh", "api", endpoint]
    if paginate:
        command += ["--paginate", "--slurp"]
    result = subprocess.run(command, text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


def collect_jobs(repository: str, run_id: int) -> list[dict[str, Any]]:
    query = urlencode({"filter": "all", "per_page": API_PAGE_SIZE})
    pages = gh_api(f"repos/{repository}/actions/runs/{run_id}/jobs?{query}", paginate=True)
    return [job for page in pages for job in page["jobs"]]


def collect_reasons(repository: str, jobs: list[dict[str, Any]]) -> dict[str, str]:
    """Annotation text (for example 'exceeded the maximum execution time') per failed job."""
    reasons: dict[str, str] = {}
    for job in jobs:
        if job.get("conclusion") not in FAILED_CONCLUSIONS or not job.get("runner_name"):
            continue
        try:
            notes = gh_api(f"repos/{repository}/check-runs/{job['id']}/annotations")
        except subprocess.CalledProcessError:
            continue
        messages = [note.get("message", "").strip() for note in notes
                    if note.get("annotation_level") == "failure" and note.get("message")]
        if messages:
            reasons[str(job["id"])] = " | ".join(messages)[:500]
    return reasons


def collect_pypi(package: str, version: str) -> list[dict[str, Any]]:
    url = f"https://pypi.org/pypi/{package}/{version}/json"
    request = urllib.request.Request(url, headers={"User-Agent": "release-timing/1"})
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - fixed host
        data = json.load(response)
    return [{"filename": item["filename"], "sha256": item["digests"]["sha256"],
             "size": item["size"], "upload_time": item["upload_time_iso_8601"]}
            for item in data.get("urls", [])]


def collect(args: argparse.Namespace) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "repository": args.repository,
        "version": args.version,
        "request_utc": args.request_utc,
        "candidate_first_push_utc": args.candidate_first_push_utc,
        "candidate_runs": [],
        "publish_runs": [],
    }
    for run_id in args.run:
        run = gh_api(f"repos/{args.repository}/actions/runs/{run_id}")
        jobs = collect_jobs(args.repository, run_id)
        raw["candidate_runs"].append({
            "run": {key: run.get(key) for key in ("id", "event", "head_sha", "created_at", "run_attempt")},
            "jobs": [slim_job(job) for job in jobs],
            "reasons": collect_reasons(args.repository, jobs),
        })
    for run_id in args.publish_run:
        run = gh_api(f"repos/{args.repository}/actions/runs/{run_id}")
        jobs = collect_jobs(args.repository, run_id)
        raw["publish_runs"].append({"id": run_id, "event": run.get("event"),
                                    "created_at": run.get("created_at"),
                                    "jobs": [slim_job(job) for job in jobs]})
    if args.version:
        tag = f"v{args.version}"
        try:
            release = gh_api(f"repos/{args.repository}/releases/tags/{tag}")
            raw["github_assets"] = [{"name": a["name"], "size": a["size"],
                                     "updated_at": a["updated_at"]} for a in release.get("assets", [])]
        except subprocess.CalledProcessError:
            raw["github_assets"] = []
        try:
            raw["pypi_files"] = collect_pypi(args.package, args.version)
        except OSError:
            raw["pypi_files"] = []
    return raw


def slim_job(job: dict[str, Any]) -> dict[str, Any]:
    keys = ("id", "run_id", "run_attempt", "name", "runner_name", "labels", "conclusion",
            "created_at", "started_at", "completed_at")
    slim = {key: job.get(key) for key in keys}
    slim["steps"] = [{"name": step.get("name"), "conclusion": step.get("conclusion")}
                     for step in job.get("steps") or []
                     if step.get("conclusion") in FAILED_CONCLUSIONS
                     or step.get("name", "").startswith("Record acceptance scope")]
    return slim


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def render_text(report: dict[str, Any]) -> str:
    lines = [f"Release timing: {report['repository']} version {report['version']}"]
    for run in report["candidate_runs"]:
        lines += [
            f"- run {run['run_id']} ({run['event']}, {run['attempts']} attempt(s), sha {run['head_sha']})",
            f"  created {run['run_created']}; full summary {run['full_summary']}",
            f"  to green summary {run['to_green_summary']}",
            f"  GPU runner assigned {run['gpu_assigned']}; failed or timed out on it {run['failed_or_timed_out']}"
            f" (all runners {run['failed_or_timed_out_all_runners']})",
            f"  jobs {run['jobs_reported']} reported, {run['copied_jobs_dropped']} rerun copies dropped",
        ]
        for name, stats in run["runners"].items():
            lines.append(f"  runner {name}: {stats['jobs']} jobs, {stats['assigned']}")
        for failure in run["failures"]:
            lines.append(f"  FAILED {failure['name']} (attempt {failure['attempt']}, "
                         f"{failure['conclusion']}, {failure['duration']}): {failure['reason']}")
    clock = report["clocks"]
    lines += [
        f"Request {clock['request']}; first candidate push {clock['candidate_first_push']}; "
        f"ready {clock['candidate_ready']} ({clock['candidate_ready_source']})",
        f"Verification {clock['verification_source']}",
        f"Target A (request to verified): {clock['target_a']} [{clock['target_a_status']}, {clock['target_a_basis']}]",
        f"Target B (first push to verified): {clock['target_b']} [{clock['target_b_basis']}]",
        f"Ready to request wait: {clock['ready_to_request']}",
        f"Publication: {json.dumps(report['publication'], sort_keys=True)}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repository", default="milos-agathon/forge3d")
    parser.add_argument("--package", default="forge3d")
    parser.add_argument("--version")
    parser.add_argument("--run", type=int, action="append", default=[],
                        help="Candidate ci.yml run ID (repeatable)")
    parser.add_argument("--publish-run", type=int, action="append", default=[],
                        help="publish.yml run ID (repeatable)")
    parser.add_argument("--request-utc", help="Operator release request time; unknown if omitted")
    parser.add_argument("--candidate-first-push-utc", help="First push of the versioned candidate")
    parser.add_argument("--from-raw", type=Path, help="Replay previously saved raw records")
    parser.add_argument("--save-raw", type=Path, help="Write collected raw records here")
    parser.add_argument("--json", type=Path, help="Write the report as JSON here")
    args = parser.parse_args(argv)

    if args.from_raw:
        raw = json.loads(args.from_raw.read_text(encoding="utf-8"))
    else:
        if not args.run and not args.publish_run and not args.version:
            parser.error("give --run, --publish-run, --version or --from-raw")
        raw = collect(args)
        if args.save_raw:
            args.save_raw.write_text(json.dumps(raw, indent=1, sort_keys=True), encoding="utf-8")
    report = analyse(raw)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(render_text(report))
    clock = report["clocks"]
    if clock["target_a_alert"]:
        print(f"::warning::Target A reached {clock['target_a']} (alert at 8 minutes).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
