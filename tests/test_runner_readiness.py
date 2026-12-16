"""Runner readiness: operator status states and host recovery diagnosis."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts import runner_readiness as rr

REPO = "owner/repo"
LABELS = [{"name": n} for n in ("self-hosted", "Windows", "X64", "forge3d-gpu", "gpu-nvidia")]


def fake_get(runners, runs=(), jobs=None):
    def get(endpoint):
        if endpoint.startswith(f"repos/{REPO}/actions/runners"):
            return {"runners": runners}
        if "/actions/runs?status=" in endpoint:
            state = endpoint.split("status=")[1].split("&")[0]
            return {"workflow_runs": [r for r in runs if r["status"] == state]}
        page = int(endpoint.split("page=")[-1])
        all_jobs = (jobs or {}).get(int(endpoint.split("/runs/")[1].split("/")[0]), [])
        return {"jobs": all_jobs[(page - 1) * 25: page * 25]}
    return get


def runner(status="online", busy=False, labels=LABELS, name="gpu-1"):
    return {"name": name, "status": status, "busy": busy, "labels": labels}


@pytest.mark.parametrize(("runners", "state"), [
    ([runner()], "READY"),
    ([runner(status="offline")], "OFFLINE"),
    ([runner(status="offline", busy=True)], "OFFLINE"),
    ([runner(labels=LABELS[:2])], "MISSING"),
    ([], "MISSING"),
    ([runner(), runner(name="gpu-2")], "AMBIGUOUS"),
])
def test_status_states(runners, state):
    assert rr.status(REPO, get=fake_get(runners))["state"] == state
    assert state in rr.EXIT


@pytest.mark.parametrize("parent", ["pending", "waiting", "requested", "queued", "in_progress"])
def test_busy_finds_a_job_whose_parent_run_is_in_any_unfinished_state(parent):
    jobs = [{"name": "Windows 3.11 shard", "status": "in_progress", "runner_name": "gpu-1",
             "started_at": "2026-12-16T09:01:00Z", "html_url": "u"}]
    runs = [{"id": 7, "status": parent, "name": "CI", "head_sha": "b" * 40}]
    report = rr.status(REPO, get=fake_get([runner(busy=True)], runs, {7: jobs}))
    assert report["assignment"]["job"] == "Windows 3.11 shard"


def test_required_labels_are_exactly_what_physical_jobs_request():
    import yaml

    root = Path(__file__).resolve().parents[1] / ".github/workflows"
    requested = {tuple(job["runs-on"]) for path in root.glob("*.yml")
                 for job in (yaml.safe_load(path.read_text(encoding="utf-8")).get("jobs") or {}).values()
                 if isinstance(job.get("runs-on"), list) and "self-hosted" in job["runs-on"]}
    assert requested == {rr.REQUIRED_LABELS}
    # A runner missing any one requested label never matches.
    for missing in rr.REQUIRED_LABELS:
        labels = [{"name": n} for n in rr.REQUIRED_LABELS if n != missing]
        assert rr.status(REPO, get=fake_get([runner(labels=labels)]))["state"] == "MISSING"


def test_busy_names_the_current_assignment_beyond_the_first_page():
    # The run is "queued" overall while one job runs; the job is on page 2.
    jobs = [{"name": f"job {i}", "status": "queued", "runner_name": None} for i in range(30)]
    jobs[27] = {"name": "TESSELLA", "status": "in_progress", "runner_name": "gpu-1",
                "started_at": "2026-12-13T17:07:40Z", "html_url": "u"}
    runs = [{"id": 5, "status": "queued", "name": "CI", "head_sha": "a" * 40}]
    report = rr.status(REPO, get=fake_get([runner(busy=True)], runs, {5: jobs}))
    assert report["state"] == "BUSY"
    assert report["assignment"]["job"] == "TESSELLA" and report["assignment"]["run"] == 5


TASK = """<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.3" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Principals><Principal id="Author"><LogonType>{logon}</LogonType></Principal></Principals>
  <Settings><MultipleInstancesPolicy>{policy}</MultipleInstancesPolicy>
    <RestartOnFailure><Count>3</Count><Interval>PT1M</Interval></RestartOnFailure></Settings>
  <Triggers>{triggers}</Triggers>
  <Actions Context="Author"><Exec><Command>cmd.exe</Command><Arguments>/c run.cmd</Arguments></Exec></Actions>
</Task>"""


def task(logon="InteractiveToken", policy="IgnoreNew", triggers="<LogonTrigger/><TimeTrigger/>"):
    return TASK.format(logon=logon, policy=policy, triggers=triggers)


def test_task_analysis_flags_interactive_only_start_and_duplicate_listeners():
    current = rr.analyse_task(task())
    assert current["triggers"] == ["LogonTrigger", "TimeTrigger"]
    assert current["multiple_instances"] == "IgnoreNew" and current["command"] == "cmd.exe /c run.cmd"
    assert current["findings"] == ["the runner starts only inside an interactive logon; without one "
                                   "after a restart it stays offline"]
    duplicate = rr.analyse_task(task(policy="Parallel"))
    assert any("second listener" in f for f in duplicate["findings"])
    assert rr.analyse_task(task(logon="Password", triggers="<BootTrigger/>"))["findings"] == []


def test_boot_logon_delays_pair_each_boot_with_the_next_logon():
    t = datetime(2026, 12, 13, 2, 31, tzinfo=timezone.utc)
    events = [(t, 6005), (t + timedelta(hours=5, minutes=30), 7001),
              (t + timedelta(hours=6), 6005), (t + timedelta(hours=6, seconds=20), 7001),
              (t + timedelta(hours=9), 6005)]
    rows = rr.boot_logon_delays(events)
    assert [r["minutes"] for r in rows] == [330, 0, None]
    assert rows[0]["boot"] == "2026-12-13T02:31:00Z" and rows[2]["first_logon"] is None


def test_host_analysis_keeps_unattended_recovery_unproven_until_blockers_clear():
    slow = [{"boot": "b", "first_logon": "l", "minutes": 329}, {"boot": "b", "first_logon": None, "minutes": None},
            {"boot": "b", "first_logon": "l", "minutes": 0}]
    report = rr.analyse_host(rr.analyse_task(task()), True, 18000, slow)
    assert report["unattended_recovery"] == "unproven" and report["slow_boots"] == 2
    assert any("300 idle minutes" in f for f in report["findings"])
    assert not any("auto-logon is off" in f for f in report["findings"])
    assert any("auto-logon is off" in f for f in rr.analyse_host(rr.analyse_task(task()), False, 0, [])["findings"])
    clean = rr.analyse_host(rr.analyse_task(task(logon="Password", triggers="<BootTrigger/>")), True, 0,
                            [{"boot": "b", "first_logon": "l", "minutes": 1}])
    assert clean["findings"] == [] and "controlled restart" in clean["unattended_recovery"]
