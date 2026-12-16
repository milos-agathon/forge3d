#!/usr/bin/env python3
"""Tag once and publish the prepared, verified release bundle.

    python scripts/release.py --version 1.54.0 --check   # no writes
    python scripts/release.py --version 1.54.0           # tag, watch, verify

The request clock starts before anything else. Running the same command again
with the same ``--record`` file keeps the first request time, so blocked and
failed attempts stay inside the measured wait. The command then:

1. asks ``release_bundle.readiness`` for the bundle prepared for the version
   and prints every blocker of an incomplete candidate (no tag is created);
2. checks the remote tag: an existing annotated tag on the verified commit
   resumes, anything else stops;
3. checks both destinations: a file already published with a different
   digest stops before any write;
4. creates the annotated tag on the verified commit (skipped by ``--check``
   and when resuming), which starts ``publish.yml`` through its tag trigger.
   When resuming after a failed publish run it reruns that run's failed jobs,
   which recheck every digest and upload only missing files. An existing tag
   without a tag-push run resumes the protected recovery run dispatched for
   it; with no such run it only verifies when every file is published, and
   otherwise stops with the recovery dispatch to run (the tag never moves);
5. watches that publish run, warning at eight minutes and recording a breach
   at ten without interrupting it;
6. requires GitHub and PyPI to hold every file with matching SHA-256 values,
   confirms the tag is still the one released, and writes the timing record.
   The release finishes when that last check succeeds, and its time is kept
   to the microsecond.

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
    return json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout or "{}")


def _not_found(exc: subprocess.CalledProcessError) -> bool:
    return "HTTP 404" in f"{exc.stdout or ''}{exc.stderr or ''}"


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
        return self.observe((_now() - self.request).total_seconds())

    def observe(self, seconds: float) -> float:
        """Record the alert and breach for ``seconds`` elapsed since the request."""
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
    runs = [run for run in runs if run.get("head_branch") == tag and run.get("event") == "push"]
    return max(runs, key=lambda run: run.get("created_at") or "", default=None)


def recovery_title(tag: str) -> str:
    """``run-name`` that ``publish.yml`` gives a protected recovery dispatch for ``tag``."""
    return f"Publish {tag}"


def find_recovery_run(repository: str, workflow: str, tag: str) -> dict[str, Any] | None:
    """The newest publishing (not dry-run) recovery dispatch for ``tag`` on protected main."""
    runs = gh_json(f"repos/{repository}/actions/workflows/{workflow}/runs"
                   f"?event=workflow_dispatch&branch=main&per_page={rt.API_PAGE_SIZE}").get("workflow_runs", [])
    runs = [run for run in runs if run.get("head_branch") == "main" and run.get("event") == "workflow_dispatch"
            and run.get("display_title") == recovery_title(tag)]
    return max(runs, key=lambda run: run.get("created_at") or "", default=None)


def run_identity(run: dict[str, Any] | None) -> dict[str, Any] | None:
    """The fields that identify a publish run and when it started."""
    keys = ("id", "run_attempt", "html_url", "event", "status", "conclusion", "created_at", "run_started_at")
    return {k: run.get(k) for k in keys} if run else None


def failed_publish(run: dict[str, Any] | None) -> bool:
    return bool(run) and run.get("status") == "completed" and run.get("conclusion") != "success"


def rerun_publish(repository: str, run: dict[str, Any]) -> int:
    """Rerun a failed publish run's failed jobs; return the attempt to wait for."""
    gh_write(f"repos/{repository}/actions/runs/{run['id']}/rerun-failed-jobs", {})
    return run.get("run_attempt", 1) + 1


def watch_publish(find: Callable[[], dict[str, Any] | None], clock: Clock,
                  timeout: float, min_attempt: int = 1) -> dict[str, Any] | None:
    deadline = _now() + timedelta(seconds=timeout)
    announced = None
    while True:
        clock.tick()
        run = find()
        if run and run.get("run_attempt", 1) < min_attempt:
            run = None  # GitHub still reports the attempt that failed
        if run and run["id"] != announced:
            announced = run["id"]
            clock.say(f"Publish run: {run.get('html_url', run['id'])}")
        if run and run.get("status") == "completed":
            return run
        if _now() >= deadline:
            return run
        _sleep(POLL_SECONDS)


def published(report: dict[str, Any]) -> bool:
    return not (report["conflicts"] or report.get("lookup_failed") or any(report["missing"].values()))


def verify_destinations(repository: str, ready: dict[str, Any], package: str, pypi_base: str,
                        clock: Clock, wait: float) -> tuple[dict[str, Any], datetime | None]:
    manifest = {"files": ready["files"]}
    deadline = _now() + timedelta(seconds=wait)
    while True:
        clock.tick()
        try:
            remote = rb.remote_inventory(repository, f"v{ready['version']}", package, ready["version"], pypi_base)
        except rb.LookupFailed as exc:
            report = {"conflicts": [], "missing": {}, "lookup_failed": str(exc)}
        else:
            report = rb.compare_destinations(manifest, remote)
        if published(report):
            return report, _now()
        if report["conflicts"] or _now() >= deadline:
            return report, None
        _sleep(POLL_SECONDS)


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------

def prior_attempt(args: argparse.Namespace) -> dict[str, Any]:
    """The unfinished live attempt already in the record file, if there is one."""
    if not args.record or not args.record.exists():
        return {}
    try:
        prior = json.loads(args.record.read_text(encoding="utf-8"))
        same = (prior["repository"], prior["version"]) == (args.repository, args.version)
        if prior["check"]:
            return {}
        rt.parse_time(prior["request_utc"])
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SystemExit(f"{args.record} is not a release record; use another --record path") from exc
    if not same:
        raise SystemExit(f"{args.record} records {prior['repository']} v{prior['version']}; use another --record path")
    if prior.get("verified_utc"):
        raise SystemExit(f"{args.record} already records a verified release; use another --record path")
    return prior


def run(args: argparse.Namespace, say: Callable[[str], None] = print) -> tuple[int, dict[str, Any]]:
    now = _now()
    prior = prior_attempt(args)
    request = rt.parse_time(prior.get("request_utc")) or now
    # Target B starts at the first recorded push; a retry cannot move it.
    first_push = prior.get("candidate_first_push_utc") or args.candidate_first_push_utc
    clock = Clock(request, say)
    tag = f"v{args.version}"
    record: dict[str, Any] = {"repository": args.repository, "version": args.version, "tag": tag,
                              "request_utc": rt.iso_precise(request), "check": args.check, "blockers": [],
                              "attempt": prior.get("attempt", 0) + 1, "candidate_first_push_utc": first_push,
                              "history": list(prior.get("history") or [])}
    # What existed when the release was first requested, kept across retries: a
    # recheck of a release finished before this request is not a new publication.
    for key in ("initial", "tag_created_utc", "first_publish_run"):
        if prior.get(key):
            record[key] = prior[key]

    def save() -> None:
        if args.record and not (args.check and prior):  # a check never replaces a live request
            args.record.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def finish(code: int, verified: datetime | None = None) -> tuple[int, dict[str, Any]]:
        # Every exit, blocked or verified, records how long the request has waited:
        # a blocked attempt that is already past the budget is already a miss.
        observed = verified or _now()
        waited = (observed - request).total_seconds()
        clock.observe(waited)
        record["last_observed_utc"] = rt.iso_precise(observed)
        record["elapsed_seconds"] = waited
        record["elapsed"] = rt.hms(waited)
        record["clocks"] = rt.clocks(request, rt.parse_time(first_push),
                                     rt.parse_time(record.get("candidate_ready_utc")), verified,
                                     verification_source=rt.OBSERVED_VERIFICATION if verified else rt.UNKNOWN,
                                     ready_source=rt.READY_OBSERVED)
        if verified is None and waited > rt.BUDGET_SECONDS:
            record["clocks"]["target_a_status"] = "missed"
        record["alerted"] = clock.alerted
        record["breached"] = clock.breached or record["clocks"]["target_a_status"] == "missed"
        if not args.check:
            # Every attempt stays in the record, so a retry cannot hide an earlier wait or failure.
            record["history"].append({"attempt": record["attempt"], "started_utc": rt.iso_precise(now),
                                      "observed_utc": record["last_observed_utc"], "exit": code,
                                      "elapsed_seconds": waited, "blockers": list(record["blockers"])})
        for blocker in record["blockers"]:
            say(f"::error::{blocker}")
        save()
        return code, record

    if not args.check:
        save()  # the request time survives a crash or a lost connection
    def steps() -> tuple[int, dict[str, Any]]:
        ready = rb.readiness(args.repository, version=args.version)
        record["readiness"] = {k: v for k, v in ready.items() if k != "files"}
        if ready["blockers"]:
            record["blockers"] = [f"not ready: {b}" for b in ready["blockers"]]
            return finish(2)
        record["candidate_ready_utc"] = ready.get("created_at")
        sha = record["sha"] = ready["sha"]
        say(f"Ready: v{ready['version']} at {sha} from {ready['source_run']} (bundle expires {ready['expires_at']})")

        existing = remote_tag(args.repository, tag)
        record["blockers"] = tag_blockers(existing, sha, tag)
        if record["blockers"]:
            return finish(3)
        try:
            remote = rb.remote_inventory(args.repository, tag, args.package, args.version, args.pypi_base)
        except rb.LookupFailed as exc:
            record["blockers"] = [str(exc)]
            return finish(3)
        destinations = rb.compare_destinations({"files": ready["files"]}, remote)
        record["destinations_before"] = destinations
        if destinations["conflicts"]:
            record["blockers"] = [f"destination conflict: {c}" for c in destinations["conflicts"]]
            return finish(3)

        def find_push() -> dict[str, Any] | None:
            return find_publish_run(args.repository, args.workflow, tag, sha)

        def find_recovery() -> dict[str, Any] | None:
            return find_recovery_run(args.repository, args.workflow, tag)

        find = find_push
        found = find_push() if existing else None
        if existing and found is None:
            # The tag exists but its push never started publish.yml (or the run is gone):
            # only a protected recovery dispatch for this tag can publish now.
            find = find_recovery
            found = find_recovery()
        if "initial" not in record:
            record["initial"] = {
                "observed_utc": rt.iso_precise(_now()), "tag": "present" if existing else "absent",
                "tag_object": existing["object"] if existing else None,
                "published": {d: sorted({f["name"] for f in ready["files"]} - set(names))
                              for d, names in destinations["missing"].items()},
                "publish_run": run_identity(found)}
            if not args.check:
                save()  # before any write, so a crash cannot turn a fresh release into a resumed one
        failed = found if failed_publish(found) else None
        no_run = bool(existing) and found is None
        already_published = published(destinations)
        verify_only = already_published and (failed is not None or no_run)

        if args.check:
            record["would"] = ("create tag" if not existing else "verify" if verify_only
                               else "request protected recovery for" if no_run
                               else "rerun failed publish jobs for" if failed else "resume")
            say(f"Check only: would {record['would']} {tag} on {sha}; no changes made.")
            return finish(0)

        if existing:
            tag_object = existing["object"]
            record["tag_action"] = "resumed"
            say(f"{tag} already marks {sha}; resuming.")
            if no_run and not already_published:
                missing = sorted(n for names in destinations["missing"].values() for n in names)
                record["blockers"] = [
                    f"{tag} exists but no publish run was found for it and {len(missing)} file entries are missing; "
                    f"dispatch the protected recovery, then run this command again with the same --record: "
                    f"gh workflow run {args.workflow} --repo {args.repository} --ref main "
                    f"-f release_tag={tag} -f dry_run=false (add -f rebuild=true only if the bundle has expired)"]
                say("The tag stays where it is; the record keeps the original request time.")
                return finish(4)
        else:
            tag_object = record["tag_object"] = create_tag(args.repository, tag, sha)
            record["tag_action"] = "created"
            record["tag_created_utc"] = rt.iso_precise(_now())
            save()
            say(f"Created annotated {tag} on {sha}.")

        if verify_only:
            # Nothing left to upload, for example after a manual recovery dispatch.
            if failed:
                say(f"Publish run {failed['id']} failed, but every file is already published; verifying only.")
            else:
                record["publish_action"] = "verified an existing publication; no publish run was found"
                say(f"No publish run was found for {tag}, but every file is already published; verifying only.")
            publish = failed
        else:
            min_attempt = 1
            if find is find_recovery:
                record["publish_action"] = f"resumed recovery run {found['id']}"
                say(f"Following protected recovery run {found.get('html_url', found['id'])}.")
            if failed:
                min_attempt = rerun_publish(args.repository, failed)
                record["publish_action"] = f"reran failed jobs of {failed['id']}"
                say(f"Rerunning the failed jobs of publish run {failed['id']}.")
            publish = watch_publish(find, clock, args.timeout, min_attempt)
        record["publish_run"] = run_identity(publish)
        if publish and not record.get("first_publish_run"):
            record["first_publish_run"] = run_identity(publish)
        if not verify_only and (not publish or publish.get("conclusion") != "success"):
            state = "not found" if not publish else f"{publish.get('status')}/{publish.get('conclusion')}"
            record["blockers"] = [f"publish run {state}"]
            say("Run the same command again to resume; it keeps the original request time.")
            return finish(4)

        report, listed = verify_destinations(args.repository, ready, args.package, args.pypi_base,
                                               clock, args.verify_wait)
        record["destinations_after"] = report
        if listed is None:
            record["blockers"] = ([report["lookup_failed"]] if report.get("lookup_failed") else []) + (
                                 [f"destination conflict: {c}" for c in report["conflicts"]]
                                  + [f"{d} missing {n}" for d, names in report["missing"].items() for n in names])
            return finish(5)
        # The inventory check can take minutes: the tag must still be the one released.
        try:
            final = remote_tag(args.repository, tag)
        except subprocess.CalledProcessError as exc:
            record["blockers"] = [f"cannot confirm {tag} after publication: {(exc.stderr or str(exc)).strip()}"]
            return finish(5)
        record["blockers"] = [f"{tag} disappeared during publication"] if final is None else tag_blockers(final, sha, tag)
        if final and not record["blockers"] and final["object"] != tag_object:
            record["blockers"] = [f"{tag} was replaced during publication: {tag_object} is now {final['object']}"]
        if record["blockers"]:
            return finish(5)
        # Publication is verified only now: the clock stops after the last successful check.
        verified = _now()
        record["tag_object"] = tag_object
        record["verified_utc"] = rt.iso_precise(verified)
        code, _ = finish(0, verified)  # finish() updates this same record
        say(f"Published and verified {tag}: Target A {record['clocks']['target_a']} "
            f"({record['clocks']['target_a_status']}).")
        return code, record

    try:
        return steps()
    except Exception as exc:  # noqa: BLE001 - a failed lookup is a recorded blocker, never a silent exit
        record["blockers"] = [f"release step failed: {type(exc).__name__}: {exc}"]
        say("Run the same command again to resume; it keeps the original request time.")
        return finish(6)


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
    parser.add_argument("--record", type=Path, help="Timing record; reuse the same file when retrying to keep the request time")
    args = parser.parse_args(argv)
    args.version = args.version.removeprefix("v")
    return args


def live_request_errors(args: argparse.Namespace) -> list[str]:
    """What a live request needs so retries keep both clocks (``--check`` needs neither)."""
    if args.check:
        return []
    if not args.record:
        return ["a live release needs --record: run the same command with the same file on every retry, "
                "so blocked and failed attempts stay inside the measured wait"]
    prior = prior_attempt(args)
    if not (args.candidate_first_push_utc or prior.get("candidate_first_push_utc")):
        return ["a live release needs --candidate-first-push-utc (the first push of the versioned "
                "candidate) for the Target B clock"]
    value = args.candidate_first_push_utc
    if value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            parsed = None
        if parsed is None or parsed.tzinfo is None:
            return [f"--candidate-first-push-utc must be a UTC time such as 2026-12-12T12:00:00Z: {value!r}"]
        recorded = rt.parse_time(prior.get("candidate_first_push_utc"))
        if recorded is not None and recorded != parsed:
            return [f"{args.record} fixes the Target B start at {prior['candidate_first_push_utc']}; a retry "
                    f"cannot move it to {value} (omit --candidate-first-push-utc or pass the recorded time)"]
    return []


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    errors = live_request_errors(args)
    if errors:
        for error in errors:
            print(f"::error::{error}", file=sys.stderr)
        return 2
    code, _ = run(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
