#!/usr/bin/env python3
"""Is the physical NVIDIA runner ready to take release work?

``status`` (operator side, read-only GitHub API):

    READY    exactly one runner carries every required label, online, idle
    BUSY     online but assigned; the current job is named
    OFFLINE  registered but not connected
    MISSING  no runner carries every required label
    AMBIGUOUS more than one runner carries them (the plan assumes one)

Busy and offline are different problems: a busy runner drains on its own; an
offline one needs the host.

``host`` (on the runner machine, read-only): exports the runner's scheduled
task XML and reports what decides unattended recovery after a restart:
triggers, duplicate-instance policy, whether it needs an interactive logon,
auto-logon, the AC sleep timeout, and the measured delay between each recent
boot and the first user logon.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# Exactly the labels every physical job requests (runs-on in the workflows).
REQUIRED_LABELS = ("self-hosted", "Windows", "X64", "forge3d-gpu", "gpu-nvidia")
# Every run state that can hold a job already assigned to the runner. A run
# whose later jobs wait on concurrency reports itself as pending or waiting.
ACTIVE_RUN_STATES = ("in_progress", "queued", "pending", "waiting", "requested")
TASK_NAME = "GitHub Actions Runner (forge3d-rtx3070)"
RECOVERY_BUDGET_MINUTES = 5
EXIT = {"READY": 0, "BUSY": 10, "OFFLINE": 20, "MISSING": 21, "AMBIGUOUS": 22}
TASK_NS = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}


def gh_json(endpoint: str) -> Any:
    out = subprocess.run(["gh", "api", endpoint], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


# ---------------------------------------------------------------------------
# Operator-side status
# ---------------------------------------------------------------------------

def current_assignment(repository: str, runner: str, get: Callable[[str], Any]) -> dict[str, Any] | None:
    # A run whose later jobs still wait reports itself as queued, pending or
    # waiting while one of its jobs runs here: search every non-final state.
    runs: dict[int, dict[str, Any]] = {}
    for state in ACTIVE_RUN_STATES:
        for run in get(f"repos/{repository}/actions/runs?status={state}&per_page=25").get("workflow_runs", []):
            runs.setdefault(run["id"], run)
    for run in runs.values():
        jobs: list[dict[str, Any]] = []
        for page in range(1, 41):  # the full run has a few hundred jobs; 25-item pages are reliable
            batch = get(f"repos/{repository}/actions/runs/{run['id']}/jobs"
                        f"?filter=latest&per_page=25&page={page}").get("jobs", [])
            jobs += batch
            if len(batch) < 25:
                break
        for job in jobs:
            if job.get("runner_name") == runner and job.get("status") == "in_progress":
                return {"run": run["id"], "workflow": run.get("name"), "head_sha": run.get("head_sha"),
                        "job": job.get("name"), "started_at": job.get("started_at"),
                        "url": job.get("html_url")}
    return None


def status(repository: str, labels: tuple[str, ...] = REQUIRED_LABELS,
           get: Callable[[str], Any] = gh_json) -> dict[str, Any]:
    runners = get(f"repos/{repository}/actions/runners?per_page=100").get("runners", [])
    matching = [r for r in runners if set(labels) <= {item["name"] for item in r.get("labels", [])}]
    report: dict[str, Any] = {"required_labels": list(labels),
                              "runners": [{"name": r["name"], "status": r["status"], "busy": r["busy"]}
                                          for r in matching]}
    if not matching:
        report["state"] = "MISSING"
    elif len(matching) > 1:
        report["state"] = "AMBIGUOUS"
    elif matching[0]["status"] != "online":
        report["state"] = "OFFLINE"
    elif matching[0]["busy"]:
        report["state"] = "BUSY"
        report["assignment"] = current_assignment(repository, matching[0]["name"], get)
    else:
        report["state"] = "READY"
    return report


# ---------------------------------------------------------------------------
# Host diagnosis (pure analysis + thin Windows collectors)
# ---------------------------------------------------------------------------

def analyse_task(xml_text: str) -> dict[str, Any]:
    root = ET.fromstring(xml_text)

    def find(path: str) -> str | None:
        node = root.find(path, TASK_NS)
        return node.text if node is not None else None

    trigger_root = root.find("t:Triggers", TASK_NS)
    triggers = [] if trigger_root is None else [child.tag.split("}")[-1] for child in trigger_root]
    logon_type = find("t:Principals/t:Principal/t:LogonType")
    command = " ".join(filter(None, (find("t:Actions/t:Exec/t:Command"), find("t:Actions/t:Exec/t:Arguments"))))
    findings = []
    if find("t:Settings/t:MultipleInstancesPolicy") != "IgnoreNew":
        findings.append("a second trigger can start a second listener (MultipleInstancesPolicy is not IgnoreNew)")
    if logon_type == "InteractiveToken" and "BootTrigger" not in triggers:
        findings.append("the runner starts only inside an interactive logon; without one after a restart "
                        "it stays offline")
    return {"triggers": triggers, "logon_type": logon_type,
            "multiple_instances": find("t:Settings/t:MultipleInstancesPolicy"),
            "restart_on_failure": find("t:Settings/t:RestartOnFailure/t:Count"),
            "command": command, "findings": findings}


def boot_logon_delays(events: list[tuple[datetime, int]]) -> list[dict[str, Any]]:
    """Pair each boot (6005) with the first later user logon (7001)."""
    events = sorted(events)
    rows = []
    for index, (when, event_id) in enumerate(events):
        if event_id != 6005:
            continue
        logon = next((t for t, e in events[index + 1:] if e == 7001), None)
        rows.append({"boot": when.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "first_logon": logon and logon.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "minutes": None if logon is None else round((logon - when).total_seconds() / 60)})
    return rows


def analyse_host(task: dict[str, Any], auto_logon: bool, ac_sleep_seconds: int | None,
                 delays: list[dict[str, Any]]) -> dict[str, Any]:
    findings = list(task["findings"])
    if task["logon_type"] == "InteractiveToken" and not auto_logon:
        findings.append("auto-logon is off, so no restart can recover the runner unattended")
    if ac_sleep_seconds:
        findings.append(f"the host sleeps after {ac_sleep_seconds // 60} idle minutes on AC power, "
                        "including while nobody is logged on")
    slow = [row for row in delays if row["minutes"] is None or row["minutes"] > RECOVERY_BUDGET_MINUTES]
    if slow:
        findings.append(f"{len(slow)} of {len(delays)} recent boots waited longer than "
                        f"{RECOVERY_BUDGET_MINUTES} minutes for a logon")
    return {"task": task, "auto_logon": auto_logon, "ac_sleep_seconds": ac_sleep_seconds,
            "boots": delays, "slow_boots": len(slow), "findings": findings,
            "unattended_recovery": "unproven" if findings else "no blocker found; prove with a controlled restart"}


def _collect_events(days: int) -> list[tuple[datetime, int]]:
    query = ("*[System[(EventID=6005 or EventID=7001) and "
             f"TimeCreated[timediff(@SystemTime) <= {days * 86400000}]]]")
    out = subprocess.run(["wevtutil", "qe", "System", f"/q:{query}", "/f:xml"],
                         check=True, capture_output=True, text=True).stdout
    events = []
    for match in re.finditer(r"<EventID[^>]*>(\d+)</EventID>.*?SystemTime='([^']+)'", out, re.S):
        stamp = match.group(2).rstrip("Z")[:26]
        events.append((datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc), int(match.group(1))))
    return events


def _collect_ac_sleep() -> int | None:
    out = subprocess.run(["powercfg", "/query", "SCHEME_CURRENT", "SUB_SLEEP", "STANDBYIDLE"],
                         check=True, capture_output=True, text=True).stdout
    match = re.search(r"Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)", out)
    return int(match.group(1), 16) if match else None


def _collect_auto_logon() -> bool:
    import winreg  # Windows only

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon") as key:
        try:
            return str(winreg.QueryValueEx(key, "AutoAdminLogon")[0]) == "1"
        except FileNotFoundError:
            return False


def host(task_name: str, export: Path | None, days: int) -> dict[str, Any]:
    xml_text = subprocess.run(["schtasks", "/query", "/tn", task_name, "/xml"],
                              check=True, capture_output=True, text=True).stdout
    if export:
        export.write_text(xml_text, encoding="utf-8")
    return analyse_host(analyse_task(xml_text), _collect_auto_logon(), _collect_ac_sleep(),
                        boot_logon_delays(_collect_events(days)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    st = sub.add_parser("status")
    st.add_argument("--repository", default="milos-agathon/forge3d")
    st.add_argument("--label", action="append", help="Required label (repeatable)")
    hs = sub.add_parser("host")
    hs.add_argument("--task", default=TASK_NAME)
    hs.add_argument("--export", type=Path, help="Write the scheduled task XML here before anything else")
    hs.add_argument("--days", type=int, default=30)
    args = parser.parse_args(argv)
    if args.command == "status":
        report = status(args.repository, tuple(args.label) if args.label else REQUIRED_LABELS)
        print(json.dumps(report, indent=2))
        return EXIT[report["state"]]
    report = host(args.task, args.export, args.days)
    print(json.dumps(report, indent=2))
    return 0 if not report["findings"] else 1


if __name__ == "__main__":
    sys.exit(main())
