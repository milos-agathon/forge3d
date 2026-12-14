#!/usr/bin/env python3
"""Tag once and publish the prepared, verified release bundle.

    python scripts/release.py --version 1.54.0 --check   # no writes
    python scripts/release.py --version 1.54.0           # tag, watch, verify

The request clock starts before anything else. The command then:

1. asks ``release_bundle.readiness`` for the bundle prepared for the version
   and prints every blocker of an incomplete candidate (no tag is created);
2. checks the remote tag: an existing annotated tag on the verified commit
   resumes, anything else stops;
3. checks both destinations: a file already published with a different
   digest stops before any write;
4. creates the annotated tag on the verified commit (skipped by ``--check``
   and when resuming), which starts ``publish.yml`` through its tag trigger;
5. watches that publish run, warning at eight minutes and recording a breach
   at ten without interrupting it;
6. requires GitHub and PyPI to hold every file with matching SHA-256 values
   and writes the timing record.

Repository, package, PyPI base and workflow file can be overridden for
rehearsals against a disposable repository and a staging package index.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import release_bundle as rb  # noqa: E402
from scripts import release_timing as rt  # noqa: E402

POLL_SECONDS = 15


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def gh_json(endpoint: str) -> Any:
    return rb.gh_json(endpoint)


def gh_write(endpoint: str, fields: dict[str, str]) -> Any:
    command = ["gh", "api", "-X", "POST", endpoint]
    for key, value in fields.items():
        command += ["-f", f"{key}={value}"]
    return json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)


def _not_found(exc: subprocess.CalledProcessError) -> bool:
    return "404" in f"{exc.stdout or ''}{exc.stderr or ''}"


# ---------------------------------------------------------------------------
# Tag
# ---------------------------------------------------------------------------

def remote_tag(repository: str, tag: str) -> dict[str, Any] | None:
    """Return {object, commit, annotated} for an existing tag, else None."""
    try:
        ref = gh_json(f"repos/{repository}/git/ref/tags/{tag}")
    except subprocess.CalledProcessError as exc:
        if _not_found(exc):
            return None
        raise
    obj = ref["object"]
    if obj["type"] != "tag":
        return {"object": obj["sha"], "commit": obj["sha"], "annotated": False}
    tag_object = gh_json(f"repos/{repository}/git/tags/{obj['sha']}")
    target = tag_object["object"]
    return {"object": obj["sha"], "commit": target["sha"] if target["type"] == "commit" else None,
            "annotated": True}


def tag_blockers(existing: dict[str, Any] | None, sha: str, tag: str) -> list[str]:
    if existing is None:
        return []
    if not existing["annotated"]:
        return [f"{tag} exists as a lightweight tag; releases need an annotated tag"]
    if existing["commit"] != sha:
        return [f"{tag} already points to {existing['commit']}, not the verified {sha}"]
    return []


def create_tag(repository: str, tag: str, sha: str) -> str:
    created = gh_write(f"repos/{repository}/git/tags",
                       {"tag": tag, "message": f"forge3d {tag}", "object": sha, "type": "commit"})
    gh_write(f"repos/{repository}/git/refs", {"ref": f"refs/tags/{tag}", "sha": created["sha"]})
    return created["sha"]


# ---------------------------------------------------------------------------
# Watch and verify
# ---------------------------------------------------------------------------

class Clock:
    """Elapsed time since the request, with one alert and one breach record."""

    def __init__(self, request: datetime, say: Callable[[str], None]):
        self.request = request
        self.say = say
        self.alerted = False
        self.breached = False

    def tick(self) -> float:
        seconds = (_now() - self.request).total_seconds()
        if seconds >= rt.ALERT_SECONDS and not self.alerted:
            self.alerted = True
            self.say(f"::warning::Release has taken {rt.hms(seconds)}; the budget is {rt.hms(rt.BUDGET_SECONDS)}.")
        if seconds > rt.BUDGET_SECONDS and not self.breached:
            self.breached = True
            self.say(f"::error::Release budget breached at {rt.hms(seconds)}; continuing without interruption.")
        return seconds


def find_publish_run(repository: str, workflow: str, tag: str, sha: str) -> dict[str, Any] | None:
    runs = gh_json(f"repos/{repository}/actions/workflows/{workflow}/runs"
                   f"?event=push&head_sha={sha}&per_page={rt.API_PAGE_SIZE}").get("workflow_runs", [])
    runs = [run for run in runs if run.get("head_branch") == tag]
    return max(runs, key=lambda run: run.get("created_at") or "", default=None)


def watch_publish(repository: str, workflow: str, tag: str, sha: str, clock: Clock,
                  timeout: float) -> dict[str, Any] | None:
    deadline = _now() + timedelta(seconds=timeout)
    announced = None
    while True:
        clock.tick()
        run = find_publish_run(repository, workflow, tag, sha)
        if run and run["id"] != announced:
            announced = run["id"]
            clock.say(f"Publish run: {run.get('html_url', run['id'])}")
        if run and run.get("status") == "completed":
            return run
        if _now() >= deadline:
            return run
        _sleep(POLL_SECONDS)


def verify_destinations(repository: str, ready: dict[str, Any], package: str, pypi_base: str,
                        clock: Clock, wait: float) -> tuple[dict[str, Any], datetime | None]:
    manifest = {"files": ready["files"]}
    deadline = _now() + timedelta(seconds=wait)
    while True:
        clock.tick()
        remote = rb.remote_inventory(repository, f"v{ready['version']}", package, ready["version"], pypi_base)
        report = rb.compare_destinations(manifest, remote)
        complete = not report["conflicts"] and not any(report["missing"].values())
        if complete:
            return report, _now()
        if report["conflicts"] or _now() >= deadline:
            return report, None
        _sleep(POLL_SECONDS)


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace, say: Callable[[str], None] = print) -> tuple[int, dict[str, Any]]:
    request = _now()
    clock = Clock(request, say)
    tag = f"v{args.version}"
    record: dict[str, Any] = {"repository": args.repository, "version": args.version, "tag": tag,
                              "request_utc": rt.iso(request), "check": args.check, "blockers": []}

    def finish(code: int, verified: datetime | None = None) -> tuple[int, dict[str, Any]]:
        record["clocks"] = rt.clocks(request, rt.parse_time(args.candidate_first_push_utc),
                                     rt.parse_time(record.get("candidate_ready_utc")), verified)
        record["alerted"] = clock.alerted
        record["breached"] = clock.breached or record["clocks"]["target_a_status"] == "missed"
        for blocker in record["blockers"]:
            say(f"::error::{blocker}")
        if args.record:
            args.record.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return code, record

    ready = rb.readiness(args.repository, version=args.version)
    record["readiness"] = {k: v for k, v in ready.items() if k != "files"}
    if ready["blockers"]:
        record["blockers"] = [f"not ready: {b}" for b in ready["blockers"]]
        return finish(2)
    sha = ready["sha"]
    say(f"Ready: v{ready['version']} at {sha} from {ready['source_run']} (bundle expires {ready['expires_at']})")

    existing = remote_tag(args.repository, tag)
    record["blockers"] = tag_blockers(existing, sha, tag)
    if record["blockers"]:
        return finish(3)
    remote = rb.remote_inventory(args.repository, tag, args.package, args.version, args.pypi_base)
    destinations = rb.compare_destinations({"files": ready["files"]}, remote)
    record["destinations_before"] = destinations
    if destinations["conflicts"]:
        record["blockers"] = [f"destination conflict: {c}" for c in destinations["conflicts"]]
        return finish(3)

    if args.check:
        record["would"] = "resume" if existing else "create tag"
        say(f"Check only: would {record['would']} {tag} on {sha}; no changes made.")
        return finish(0)

    if existing:
        record["tag_action"] = "resumed"
        say(f"{tag} already marks {sha}; resuming.")
    else:
        record["tag_object"] = create_tag(args.repository, tag, sha)
        record["tag_action"] = "created"
        say(f"Created annotated {tag} on {sha}.")

    publish = watch_publish(args.repository, args.workflow, tag, sha, clock, args.timeout)
    record["publish_run"] = publish and {k: publish.get(k) for k in ("id", "html_url", "status", "conclusion")}
    if not publish or publish.get("conclusion") != "success":
        state = "not found" if not publish else f"{publish.get('status')}/{publish.get('conclusion')}"
        record["blockers"] = [f"publish run {state}"]
        return finish(4)

    report, verified = verify_destinations(args.repository, ready, args.package, args.pypi_base,
                                           clock, args.verify_wait)
    record["destinations_after"] = report
    if verified is None:
        record["blockers"] = ([f"destination conflict: {c}" for c in report["conflicts"]]
                              + [f"{d} missing {n}" for d, names in report["missing"].items() for n in names])
        return finish(5)
    record["verified_utc"] = rt.iso(verified)
    code, record = finish(0, verified)
    say(f"Published and verified {tag}: Target A {record['clocks']['target_a']} "
        f"({record['clocks']['target_a_status']}).")
    return code, record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", required=True, help="Version to release, without the leading v")
    parser.add_argument("--repository", default="milos-agathon/forge3d")
    parser.add_argument("--package", default="forge3d")
    parser.add_argument("--pypi-base", default="https://pypi.org",
                        help="Package index base URL (a staging index for rehearsals)")
    parser.add_argument("--workflow", default="publish.yml", help="Publish workflow file name")
    parser.add_argument("--check", action="store_true", help="Report readiness and blockers; make no changes")
    parser.add_argument("--timeout", type=float, default=3600, help="Seconds to watch the publish run")
    parser.add_argument("--verify-wait", type=float, default=600,
                        help="Seconds to wait for both destinations to list every file")
    parser.add_argument("--candidate-first-push-utc", help="For the Target B clock")
    parser.add_argument("--record", type=Path, help="Write the timing record here")
    args = parser.parse_args(argv)
    args.version = args.version.removeprefix("v")
    return args


def main(argv: list[str] | None = None) -> int:
    code, _ = run(parse_args(argv))
    return code


if __name__ == "__main__":
    sys.exit(main())
