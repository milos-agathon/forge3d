#!/usr/bin/env python3
"""Rehearse the ten-minute release against a disposable repository.

``workflow`` rewrites ``publish.yml`` for a staging copy: every PyPI upload
goes to the staging index, the environment is renamed, and every destination
check queries the staging index instead of pypi.org. Each substitution must
apply exactly once, so drift in ``publish.yml`` fails loudly instead of
silently publishing to production.

``report`` evaluates the timing records written by ``scripts/release.py
--record`` for the rehearsal acceptance rule: three consecutive attempts of
at most 600 seconds each. Attempts are ordered by request time and listed with
both clocks; a missed budget stays a miss even when that release finished. An
attempt counts only as its own release: a version, request and publish run no
other attempt used, both clocks known, and both destinations verified complete.
Durations are recomputed from the recorded timestamps, which keep subsecond
precision; a record whose stated duration disagrees with them by more than a
microsecond is rejected, and so is a record that itself reports a breach or a
missed Target A. Exactly 600 seconds passes; 600.001 seconds does not.

An attempt must also be a publication made for that request: the record must
show the tag absent and nothing published when the release was first
requested (kept across retries of the same request), and a successful publish
run that did not exist then and was created during the request (GitHub's
second-resolution run clock may differ from the operator's by up to a minute).
Both ends of every interval are checked, in order: request, initial
observation, tag creation, publish run creation and verification. That run
must be the tag-push run that the tag itself started, kept as the first
publish run across reruns of its failed jobs; a recovery dispatch can publish
a release but is not the measured path. Rechecking a release that was already
finished verifies it, but never counts as a rehearsal.

``corrupt`` takes the bundle of one rehearsal release, proves it verifies, then
changes one byte and proves the verifier rejects it. ``report`` needs that
receipt, for one of the counted releases.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import release_bundle as rb  # noqa: E402
from scripts import release_timing as rt  # noqa: E402

BUDGET_SECONDS = 600
# The stated durations and the timestamps come from the same clock readings.
CLOCK_TOLERANCE_SECONDS = 1e-6
# GitHub stores run times to the second, on its own clock. The tag and earlier
# runs must still be absent when the request was made, so this cannot admit a
# release finished before it.
RUN_CLOCK_SKEW_SECONDS = 60
REQUIRED_CONSECUTIVE = 3
PRODUCTION_INDEX = "https://pypi.org"


def staging_workflow(text: str, *, upload_url: str, index_base: str, environment: str) -> str:
    if index_base.rstrip("/") == PRODUCTION_INDEX:
        raise ValueError("a rehearsal must not use the production index")
    replacements = [
        ("      name: pypi\n      url: https://pypi.org/project/forge3d/\n",
         f"      name: {environment}\n      url: {index_base.rstrip('/')}/project/forge3d/\n", 1),
        ("          packages-dir: pypi/\n",
         f"          packages-dir: pypi/\n          repository-url: {upload_url}\n", 2),
        ('            --sha "$RELEASE_SHA" --pypi-dir pypi\n',
         f'            --sha "$RELEASE_SHA" --pypi-dir pypi --pypi-base {index_base}\n', 1),
        ('            --sha "$RELEASE_SHA" --upload-dir upload\n',
         f'            --sha "$RELEASE_SHA" --upload-dir upload --pypi-base {index_base}\n', 1),
        ('            --sha "$RELEASE_SHA" --require-complete --wait 600\n',
         f'            --sha "$RELEASE_SHA" --require-complete --wait 600 --pypi-base {index_base}\n', 1),
    ]
    for old, new, count in replacements:
        found = text.count(old)
        if found != count:
            raise ValueError(f"expected {count} occurrence(s) of {old.strip()!r}, found {found}")
        text = text.replace(old, new)
    if "https://pypi.org" in text:
        raise ValueError("the staging workflow still references pypi.org")
    return text


def measured(record: dict[str, Any]) -> tuple[float | None, float | None, list[str]]:
    """Both durations recomputed from the recorded times, and what is wrong with them."""
    names = ("candidate_first_push_utc", "candidate_ready_utc", "request_utc", "verified_utc")
    try:
        times = {name: rt.parse_time(record.get(name)) for name in names}
    except (ValueError, TypeError, AttributeError):
        return None, None, ["unreadable timestamp"]
    problems = [f"no {name}" for name in names if times[name] is None]
    push, ready, request, verified = (times[name] for name in names)
    target_a, target_b = rt.elapsed(request, verified), rt.elapsed(push, verified)
    for label, start, end in (("request to verification", request, verified), ("push to readiness", push, ready),
                              ("push to request", push, request), ("readiness to verification", ready, verified)):
        if start and end and end < start:
            problems.append(f"negative {label}")
    clocks = record.get("clocks") or {}
    for label, stated, actual in (("target A", clocks.get("target_a_seconds"), target_a),
                                  ("target B", clocks.get("target_b_seconds"), target_b)):
        if (not isinstance(stated, (int, float)) or isinstance(stated, bool)
                or (actual is not None and abs(stated - actual) > CLOCK_TOLERANCE_SECONDS)):
            problems.append(f"stated {label} {stated} contradicts the timestamps ({actual})")
    return target_a, target_b, problems


def publication_problems(record: dict[str, Any]) -> list[str]:
    """Why a record does not show a publication made within its own request."""
    problems = []
    try:
        request = rt.parse_time(record.get("request_utc"))
    except (ValueError, TypeError, AttributeError):
        request = None
    initial = record.get("initial")
    if not isinstance(initial, dict):
        return ["no record of the tag and destinations when the release was requested"]
    if initial.get("tag") != "absent":
        problems.append("the tag already existed when the release was requested")
    published = initial.get("published")
    if not isinstance(published, dict) or set(published) != {"github", "pypi"}:
        problems.append("no record of the files published when the release was requested")
    elif any(published.values()):
        problems.append("files were already published when the release was requested")
    run = record.get("publish_run") or {}
    first = record.get("first_publish_run") or {}

    def when(value: Any) -> Any:
        try:
            return rt.parse_time(value)
        except (ValueError, TypeError, AttributeError):
            return None

    started, observed = when(run.get("created_at")), when(initial.get("observed_utc"))
    tagged, verified = when(record.get("tag_created_utc")), when(record.get("verified_utc"))
    skew = timedelta(seconds=RUN_CLOCK_SKEW_SECONDS)
    if initial.get("publish_run"):
        problems.append("a publish run already existed when the release was requested")
    # GitHub's run clock may differ by the skew at either end, never by more.
    if (request is None or started is None or started < request - skew
            or (verified is not None and started > verified + skew)
            or (tagged is not None and started < tagged - skew)):
        problems.append("the publish run did not start within this request")
    if (observed is None or (request is not None and observed < request)
            or (verified is not None and observed > verified)
            or (tagged is not None and observed > tagged)):
        problems.append("the initial state was not observed within this request")
    if (tagged is None or (request is not None and tagged < request)
            or (verified is not None and tagged > verified)):
        problems.append("the tag was not created within this request")
    if run.get("conclusion") != "success":
        problems.append("the publish run did not succeed")
    if run.get("event") != "push":
        problems.append("the publication did not come from the tag-push run")
    if first.get("event") != "push" or first.get("id") is None or first.get("id") != run.get("id"):
        problems.append("the original tag-push run is not the run that published")
    return problems


def evidence_problems(record: dict[str, Any], seen: set[tuple[str, Any]]) -> list[str]:
    """Why a record is not evidence of a distinct, completed, timely release."""
    seconds, _, timing = measured(record)
    problems = list(record.get("blockers") or []) + timing + publication_problems(record)
    if record.get("check", True):
        problems.append("check only")
    stated = (record.get("clocks") or {}).get("target_a_seconds")
    if any(isinstance(value, (int, float)) and value > BUDGET_SECONDS for value in (seconds, stated)):
        problems.append("over budget")
    if record.get("breached"):
        problems.append("the record reports a budget breach")
    if (record.get("clocks") or {}).get("target_a_status") != "met":
        problems.append("Target A is not recorded as met")
    after = record.get("destinations_after") or {}
    missing = after.get("missing") or {}
    if (set(missing) != {"github", "pypi"} or any(missing.values()) or after.get("conflicts")
            or after.get("lookup_failed") or not record.get("verified_utc")):
        problems.append("destinations not verified complete")
    for label, value in (("version", record.get("version")), ("request time", record.get("request_utc")),
                         ("publish run", (record.get("publish_run") or {}).get("id"))):
        if not value:
            problems.append(f"no {label}")
        elif (label, value) in seen:
            problems.append(f"{label} {value} already used by another attempt")
        seen.add((label, value))
    return problems


def corruption_receipt(dist: Path, repository: str) -> dict[str, Any]:
    """Verify a bundle, change one byte of a copy, and record both verdicts."""
    manifest = json.loads((dist / rb.MANIFEST).read_text(encoding="utf-8"))
    intact = rb.verify_manifest(manifest, dist, repository=repository)
    victim = next(f["name"] for f in manifest["files"] if f["platform"] in rb.WHEEL_PLATFORMS)
    with tempfile.TemporaryDirectory(prefix="release-corrupt-") as scratch:
        copy = Path(shutil.copytree(dist, Path(scratch) / "dist"))
        data = bytearray((copy / victim).read_bytes())
        data[len(data) // 2] ^= 0xFF
        (copy / victim).write_bytes(bytes(data))
        corrupt = rb.verify_manifest(manifest, copy, repository=repository)
    return {"kind": "corrupt-bundle-rejection", "repository": repository, "version": manifest["version"],
            "commit": manifest["commit"], "file": victim, "intact_blockers": intact, "corrupt_blockers": corrupt}


def corruption_problems(receipt: dict[str, Any] | None, counted: list[dict[str, Any]]) -> list[str]:
    if receipt is None:
        return ["no corrupt-bundle rejection receipt"]
    problems = []
    if receipt.get("kind") != "corrupt-bundle-rejection" or receipt.get("intact_blockers") != []:
        problems.append("the intact bundle was not shown to verify")
    if not any(str(receipt.get("file")) in b and "differs from the manifest" in b
               for b in receipt.get("corrupt_blockers") or []):
        problems.append("the corrupted bundle was not rejected")
    if not any((r.get("repository"), r.get("version"), r.get("sha"))
               == (receipt.get("repository"), receipt.get("version"), receipt.get("commit")) for r in counted):
        problems.append("the corruption receipt is not for a counted release")
    return problems


def _request_order(record: dict[str, Any]) -> tuple[int, Any]:
    """Chronological order; text order is wrong once some times carry fractions."""
    try:
        when = rt.parse_time(record.get("request_utc"))
    except (ValueError, TypeError, AttributeError):
        when = None
    return (0, when) if when else (1, str(record.get("request_utc") or ""))


def evaluate(records: list[dict[str, Any]], corrupt: dict[str, Any] | None = None) -> dict[str, Any]:
    attempts = []
    counted = []
    streak = best = 0
    seen: set[tuple[str, Any]] = set()
    for record in sorted(records, key=_request_order):
        target_a, target_b, _ = measured(record)
        problems = evidence_problems(record, seen)
        ok = not problems
        if ok:
            counted.append(record)
        streak = streak + 1 if ok else 0
        best = max(best, streak)
        attempts.append({"version": record.get("version"), "request": record.get("request_utc"),
                         "target_a": rt.hms(target_a), "target_b": rt.hms(target_b),
                         "status": "met" if ok else "missed", "blockers": problems})
    problems = corruption_problems(corrupt, counted)
    if len({record.get("repository") for record in records}) != 1:
        problems.append("the attempts come from different repositories")
    return {"attempts": attempts, "best_consecutive": best, "problems": problems,
            "passed": best >= REQUIRED_CONSECUTIVE and not problems}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    flow = sub.add_parser("workflow")
    flow.add_argument("--source", type=Path, default=Path(".github/workflows/publish.yml"))
    flow.add_argument("--output", type=Path, required=True)
    flow.add_argument("--upload-url", default="https://test.pypi.org/legacy/")
    flow.add_argument("--index-base", default="https://test.pypi.org")
    flow.add_argument("--environment", default="testpypi")
    rep = sub.add_parser("report")
    rep.add_argument("records", type=Path, nargs="+")
    rep.add_argument("--corrupt-receipt", type=Path, help="Receipt written by the corrupt command")
    cor = sub.add_parser("corrupt")
    cor.add_argument("--dist", type=Path, required=True, help="Bundle from release_bundle.py readiness --download")
    cor.add_argument("--repository", required=True)
    cor.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "corrupt":
        receipt = corruption_receipt(args.dist, args.repository)
        args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        ok = not receipt["intact_blockers"] and bool(receipt["corrupt_blockers"])
        print(f"Corrupted {receipt['file']}: {'rejected' if ok else 'NOT PROVEN'}")
        return 0 if ok else 1
    if args.command == "workflow":
        text = staging_workflow(args.source.read_text(encoding="utf-8"), upload_url=args.upload_url,
                                index_base=args.index_base, environment=args.environment)
        args.output.write_text(text, encoding="utf-8")
        print(f"Staging publish workflow written to {args.output}")
        return 0
    corrupt = json.loads(args.corrupt_receipt.read_text(encoding="utf-8")) if args.corrupt_receipt else None
    result = evaluate([json.loads(path.read_text(encoding="utf-8")) for path in args.records], corrupt)
    for attempt in result["attempts"]:
        print(f"{attempt['request']}  v{attempt['version']}  A={attempt['target_a']}  "
              f"B={attempt['target_b']}  {attempt['status']}  {'; '.join(attempt['blockers'])}")
    for problem in result["problems"]:
        print(f"Not met: {problem}")
    print(f"Best consecutive within {BUDGET_SECONDS}s: {result['best_consecutive']} "
          f"(need {REQUIRED_CONSECUTIVE}) -> {'PASS' if result['passed'] else 'NOT MET'}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
