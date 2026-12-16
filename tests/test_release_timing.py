"""Release timing report: replay of recorded GitHub records and fixture checks."""
from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts import release_timing as timing

FIXTURE = Path(__file__).parent / "fixtures" / "release_timing" / "v1.53.1.json"


@pytest.fixture(scope="module")
def raw():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_replay_of_run_47614653527_matches_the_release_audit(raw):
    report = timing.analyse(raw)
    (run,) = report["candidate_runs"]
    assert run["run_id"] == 47614653527
    assert run["to_green_summary"] == "15h 04m 22s"
    assert run["gpu_assigned"] == "14h 11m 36s"
    assert run["failed_or_timed_out"] == "2h 39m 06s"
    assert run["attempts"] == 4
    # Two 50-minute timeouts and one TESSELLA allocation failure, reasons retained.
    gpu_failures = [item for item in run["failures"] if item["runner"] == "forge3d-rtx3070"]
    assert [item["name"].split(" (")[0] for item in gpu_failures] == [
        "ANAMNESIS 600-frame Production", "TESSELLA Out-of-Core Terrain",
        "ANAMNESIS 600-frame Production"]
    assert all("maximum execution time" in item["reason"]
               for item in gpu_failures if item["conclusion"] == "cancelled")
    assert all(item["reason"] != timing.UNKNOWN for item in gpu_failures)


def test_replay_reports_both_clocks_and_unknown_request(raw):
    report = timing.analyse(raw)
    clocks = report["clocks"]
    assert clocks["request"] == timing.UNKNOWN
    assert clocks["target_a"] == timing.UNKNOWN
    assert clocks["target_a_status"] == timing.UNKNOWN
    assert clocks["ready_to_request"] == timing.UNKNOWN
    assert clocks["candidate_ready"] == "2026-12-06T20:50:34Z"
    # 1.53.1 predates the bundle job: readiness is the green-summary proxy and
    # the end is the last upload, so Target B is an estimate, not an observation.
    assert clocks["candidate_ready_source"] == timing.READY_PROXY
    assert clocks["verification_source"] == timing.ESTIMATED_VERIFICATION
    assert clocks["target_b"] == "31h 26m 43s"
    assert clocks["target_b_basis"] == "estimated"
    publication = report["publication"]
    assert publication["pypi_files"] == 5 and publication["github_assets"] == 5
    assert publication["tag_pushed"] == "2026-12-06T20:54:37Z"
    assert publication["publish_attempts"] == 2


def test_a_copied_rerun_job_adds_zero_time(raw):
    baseline = timing.analyse(raw)["candidate_runs"][0]
    doubled = copy.deepcopy(raw)
    jobs = doubled["candidate_runs"][0]["jobs"]
    for job in list(jobs):
        clone = dict(job, id=job["id"] + 10**9, run_attempt=job["run_attempt"] + 4)
        jobs.append(clone)
    replay = timing.analyse(doubled)["candidate_runs"][0]
    for key in ("to_green_summary", "gpu_assigned", "failed_or_timed_out", "queue_union"):
        assert replay[key] == baseline[key]
    assert replay["jobs_after_dedupe"] == baseline["jobs_after_dedupe"]
    assert replay["copied_jobs_dropped"] == baseline["copied_jobs_dropped"] + len(raw["candidate_runs"][0]["jobs"])


def _t(minutes: float) -> datetime:
    return datetime(2026, 12, 1, tzinfo=timezone.utc) + timedelta(minutes=minutes)


def test_interval_union_counts_overlap_once():
    assert timing.union_seconds([(_t(0), _t(10)), (_t(5), _t(15)), (_t(20), _t(25))]) == 20 * 60
    assert timing.union_seconds([(_t(0), _t(10)), (_t(0), _t(10))]) == 10 * 60
    assert timing.union_seconds([]) == 0
    # Zero-length and reversed intervals contribute nothing.
    assert timing.union_seconds([(_t(5), _t(5)), (_t(9), _t(1))]) == 0


@pytest.mark.parametrize(("minutes", "status", "alert"), [
    (7.9, "met", False), (8.0, "met", True), (10.0, "met", True), (10.02, "missed", True)])
def test_target_a_budget_status(minutes, status, alert):
    result = timing.clocks(_t(0), _t(-600), _t(-30), _t(minutes),
                           verification_source=timing.OBSERVED_VERIFICATION)
    assert result["target_a_status"] == status
    assert result["target_a_basis"] == "observed"
    assert result["target_a_alert"] is alert
    assert result["ready_to_request"] == "0h 30m 00s"


@pytest.mark.parametrize(("minutes", "status"), [(1.0, "unverified"), (10.0, "unverified"),
                                                 (10.02, "missed")])
def test_an_estimated_end_never_meets_target_a(minutes, status):
    # The last upload precedes the final remote check: it can only prove a miss.
    result = timing.clocks(_t(0), _t(-600), _t(-30), _t(minutes),
                           verification_source=timing.ESTIMATED_VERIFICATION)
    assert result["target_a_status"] == status
    assert result["target_a_basis"] == "estimated"
    assert timing.clocks(_t(0), None, None, _t(1))["target_a_status"] == "unverified"


def test_historical_uploads_without_verification_cannot_report_a_pass(raw):
    quick = copy.deepcopy(raw)
    quick["request_utc"] = "2026-12-06T20:54:00Z"
    report = timing.analyse(quick)
    assert report["publication"]["verification_source"] == timing.ESTIMATED_VERIFICATION
    assert report["clocks"]["target_a_status"] in {"unverified", "missed"}
    observed = copy.deepcopy(quick)
    observed["verified_at"] = "2026-12-06T20:55:00Z"
    report = timing.analyse(observed)
    assert report["clocks"]["verification_source"] == timing.OBSERVED_VERIFICATION
    assert report["clocks"]["target_a_status"] == "met"


def test_collection_reads_every_attempt_in_25_item_pages(monkeypatch):
    calls = []

    def api(endpoint, *, paginate=False):
        calls.append((endpoint, paginate))
        return [{"jobs": [{"id": 1}]}, {"jobs": [{"id": 2}]}]

    monkeypatch.setattr(timing, "gh_api", api)
    assert [job["id"] for job in timing.collect_jobs("o/r", 9)] == [1, 2]
    assert calls == [("repos/o/r/actions/runs/9/jobs?filter=all&per_page=25", True)]


def test_cli_replays_saved_records_without_network(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(timing, "gh_api", lambda *a, **k: pytest.fail("network used"))
    out = tmp_path / "report.json"
    assert timing.main(["--from-raw", str(FIXTURE), "--json", str(out)]) == 0
    assert "15h 04m 22s" in capsys.readouterr().out
    assert json.loads(out.read_text())["candidate_runs"][0]["gpu_assigned"] == "14h 11m 36s"
