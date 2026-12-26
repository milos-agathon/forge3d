"""The local diagnostic must never turn a partial result into CI success."""

from __future__ import annotations

import json
import subprocess

import pytest

from scripts import watch_ci


def run(status="in_progress", conclusion="", jobs=(), attempt=2):
    return {
        "attempt": attempt, "status": status, "conclusion": conclusion,
        "url": "https://example.test/runs/42", "jobs": list(jobs),
    }


def job(name, conclusion, second, status="completed"):
    return {
        "name": name, "status": status, "conclusion": conclusion,
        "url": f"https://example.test/job/{second}",
        "completedAt": f"2026-01-01T10:00:{second:02}Z",
    }


def replay(monkeypatch, *snapshots):
    pending = iter(snapshots)
    calls, sleeps = [], []

    def invoke(command, **kwargs):
        calls.append(command)
        assert command[:4] == ["gh", "run", "view", "42"]
        assert "--repo" in command and command[command.index("--repo") + 1] == "owner/repo"
        assert kwargs["timeout"] > 0
        result = next(pending)
        if isinstance(result, Exception):
            raise result
        return json.dumps(result).encode()

    monkeypatch.setattr(watch_ci.subprocess, "check_output", invoke)
    monkeypatch.setattr(watch_ci.time, "sleep", sleeps.append)
    code = watch_ci.main(["42", "--repository", "owner/repo", "--interval", "60"])
    return code, calls, sleeps


def test_reports_first_finished_failure_even_beyond_one_page(monkeypatch, capsys):
    green = job("ok", "success", 1)
    jobs = [green] * 100 + [job("later", "failure", 9), job("first", "failure", 4)]
    code, calls, sleeps = replay(monkeypatch, run(), run(jobs=jobs))
    assert code == 3 and not sleeps
    output = capsys.readouterr().out
    assert "first" in output and "https://example.test/job/4" in output
    assert "later" not in output and "still running" in output
    assert "--attempt" not in calls[0]
    assert calls[1][calls[1].index("--attempt") + 1] == "2"


def test_waits_for_terminal_result_even_if_all_visible_checks_pass(monkeypatch):
    jobs = [job("ok", "success", 1), job("skipped", "skipped", 2),
            job("old", "cancelled", 3), job("pending", "", 4, status="queued")]
    code, calls, sleeps = replay(
        monkeypatch, run(), {**run("queued"), "jobs": None}, run(jobs=jobs), run("completed", "success"),
    )
    assert code == 0 and sleeps == [60, 60]
    for command in calls[1:]:
        assert command[command.index("--attempt") + 1] == "2"


def test_timeout_is_an_early_signal(monkeypatch):
    code, _, sleeps = replay(monkeypatch, run(), run(jobs=[job("limit", "timed_out", 2)]))
    assert code == 3 and not sleeps


def test_already_successful_run_needs_no_job_download(monkeypatch):
    code, calls, sleeps = replay(monkeypatch, run("completed", "success"))
    assert code == 0 and not sleeps and len(calls) == 1
    assert "jobs" not in calls[0][-1]


@pytest.mark.parametrize(("conclusion", "expected"), [
    ("success", 0), ("failure", 1), ("cancelled", 1), ("action_required", 1),
])
def test_completed_run_uses_workflow_conclusion(monkeypatch, conclusion, expected):
    # A job can fail without blocking the workflow.
    complete = run("completed", conclusion, jobs=[job("optional", "failure", 3)])
    code, _, sleeps = replay(monkeypatch, run(), complete)
    assert code == expected and not sleeps


@pytest.mark.parametrize("bad_read", [
    subprocess.CalledProcessError(1, ["gh"]), subprocess.TimeoutExpired(["gh"], 90),
    FileNotFoundError("gh"), {}, run(attempt=3),
])
def test_bad_read_or_changed_attempt_is_not_a_verdict(monkeypatch, bad_read, capsys):
    code, _, sleeps = replay(monkeypatch, run(), bad_read)
    assert code == 2 and not sleeps
    assert capsys.readouterr().err


@pytest.mark.parametrize("args", [["0"], ["42", "--interval", "0"], ["-1"]])
def test_rejects_nonpositive_parameters(args):
    with pytest.raises(SystemExit) as exc:
        watch_ci.main(args)
    assert exc.value.code == 2
