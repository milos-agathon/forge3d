"""Report the first failed job in a GitHub Actions run without stopping the run.

Exit 0 for a successful workflow, 1 for another terminal conclusion, 2 for
a read or usage error and 3 for an early job failure while CI continues.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time


def _view(repository: str, run_id: int, attempt: int | None = None) -> dict:
    command = ["gh", "run", "view", str(run_id), "--repo", repository]
    fields = "attempt,status,conclusion,url"
    if attempt is not None:
        command.extend(["--attempt", str(attempt)])
        fields += ",jobs"
    # gh handles pagination, including full runs with more than 100 jobs.
    output = subprocess.check_output([*command, "--json", fields], timeout=90)
    return json.loads(output)


def watch(repository: str, run_id: int, interval: int) -> int:
    # Select once. A later rerun must never change which attempt we're watching.
    initial = _view(repository, run_id)
    attempt = initial["attempt"]
    if initial["status"] == "completed" and initial["conclusion"] == "success":
        print(f"Workflow finished with success {initial['url']} (attempt {attempt})")
        return 0
    print(f"Watching {initial['url']} (attempt {attempt})", flush=True)
    while True:
        run = _view(repository, run_id, attempt)
        if run["attempt"] != attempt:
            raise ValueError("GitHub returned a different run attempt")

        failed = min(
            (job for job in (run["jobs"] or []) if job["status"] == "completed"
             and job["conclusion"] in {"failure", "timed_out"}),
            key=lambda job: job["completedAt"],
            default=None,
        )
        if failed:
            print(f"Job {failed['name']!a} ended with {failed['conclusion']} {failed['url']}")
        if run["status"] == "completed":
            print(f"Workflow finished with {run['conclusion']} {run['url']}")
            return 0 if run["conclusion"] == "success" else 1
        if failed:
            print("CI is still running. Check the final workflow result separately.")
            return 3
        time.sleep(interval)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=int)
    parser.add_argument("--repository", default="milos-agathon/forge3d")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between reads (default 60)")
    args = parser.parse_args(argv)
    if args.run_id <= 0 or args.interval <= 0:
        parser.error("run_id and --interval must be positive")
    try:
        return watch(args.repository, args.run_id, args.interval)
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError) as exc:
        print(f"Cannot read CI results for run {args.run_id} ({exc})", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
