#!/usr/bin/env python3
"""Rehearse the ten-minute release against a disposable repository.

``workflow`` rewrites ``publish.yml`` for a staging copy: every PyPI upload
goes to the staging index, the environment is renamed, and every destination
check queries the staging index instead of pypi.org. Each substitution must
apply exactly once, so drift in ``publish.yml`` fails loudly instead of
silently publishing to production.

``report`` evaluates the timing records written by ``scripts/release.py
--record`` for the rehearsal acceptance rule: three consecutive attempts of
at most 600 seconds each. Every attempt is listed with both clocks; a missed
budget stays a miss even when that release finished.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

BUDGET_SECONDS = 600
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


def evaluate(records: list[dict[str, Any]]) -> dict[str, Any]:
    attempts = []
    streak = best = 0
    for record in records:
        clocks = record.get("clocks", {})
        seconds = clocks.get("target_a_seconds")
        ok = (not record.get("blockers") and seconds is not None and seconds <= BUDGET_SECONDS
              and not record.get("check"))
        streak = streak + 1 if ok else 0
        best = max(best, streak)
        attempts.append({"version": record.get("version"), "request": record.get("request_utc"),
                         "target_a": clocks.get("target_a"), "target_b": clocks.get("target_b"),
                         "status": "met" if ok else "missed", "blockers": record.get("blockers", [])})
    return {"attempts": attempts, "best_consecutive": best,
            "passed": best >= REQUIRED_CONSECUTIVE}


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
    args = parser.parse_args(argv)
    if args.command == "workflow":
        text = staging_workflow(args.source.read_text(encoding="utf-8"), upload_url=args.upload_url,
                                index_base=args.index_base, environment=args.environment)
        args.output.write_text(text, encoding="utf-8")
        print(f"Staging publish workflow written to {args.output}")
        return 0
    result = evaluate([json.loads(path.read_text(encoding="utf-8")) for path in args.records])
    for attempt in result["attempts"]:
        print(f"{attempt['request']}  v{attempt['version']}  A={attempt['target_a']}  "
              f"B={attempt['target_b']}  {attempt['status']}  {'; '.join(attempt['blockers'])}")
    print(f"Best consecutive within {BUDGET_SECONDS}s: {result['best_consecutive']} "
          f"(need {REQUIRED_CONSECUTIVE}) -> {'PASS' if result['passed'] else 'NOT MET'}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
