"""Rehearsal tooling for the ten-minute release (no network)."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from scripts import release_rehearsal as rr
from scripts import release_timing as rt
from tests._release_contract_migration import ACCEPT_LEGACY_RELEASE_WORKFLOW
from tests.test_release_bundle import REPO, SHA, dist, produce  # noqa: F401

ROOT = Path(os.environ.get("FORGE3D_CI_CONTRACT_ROOT", Path(__file__).resolve().parents[1]))
PUBLISH = ROOT / ".github/workflows/publish.yml"


def _staging(**kwargs):
    options = dict(upload_url="https://test.pypi.org/legacy/", index_base="https://test.pypi.org",
                   environment="testpypi") | kwargs
    return rr.staging_workflow(PUBLISH.read_text(encoding="utf-8"), **options)


def test_staging_workflow_targets_only_the_staging_index():
    if "prepared-bundle" not in yaml.safe_load(PUBLISH.read_text(encoding="utf-8"))["jobs"]:
        assert ACCEPT_LEGACY_RELEASE_WORKFLOW, "publish.yml must publish the prepared bundle"
        with pytest.raises(ValueError, match="expected"):  # never a half-rewritten production workflow
            _staging()
        pytest.skip("legacy workflow: only the bundle publisher can be rehearsed")
    text = _staging()
    assert "https://pypi.org" not in text
    jobs = yaml.load(text, Loader=yaml.BaseLoader)["jobs"]
    assert jobs["publish"]["environment"]["name"] == "testpypi"
    uploads = [s for s in jobs["publish"]["steps"] if s.get("uses", "").startswith("pypa/gh-action-pypi-publish@")]
    assert len(uploads) == 2
    assert all(s["with"]["repository-url"] == "https://test.pypi.org/legacy/" for s in uploads)
    checks = [s["run"] for job in jobs.values() for s in job.get("steps", [])
              if "release_bundle.py destinations" in s.get("run", "")]
    assert len(checks) == 3 and all("--pypi-base https://test.pypi.org" in c for c in checks)


def test_staging_workflow_refuses_production_or_drift():
    with pytest.raises(ValueError, match="production"):
        _staging(index_base="https://pypi.org")

    workflow = (
        "      name: pypi\n      url: https://pypi.org/project/forge3d/\n"
        "          packages-dir: pypi/\n"
        "          packages-dir: pypi/\n"
        '        --sha "$RELEASE_SHA" --pypi-dir pypi\n'
        '        --sha "$RELEASE_SHA" --upload-dir upload\n'
        '        --sha "$RELEASE_SHA" --require-complete --wait 600\n'
    )
    options = dict(upload_url="u", index_base="https://test.pypi.org", environment="t")
    assert rr.staging_workflow(workflow, **options).count("repository-url: u") == 2
    drifted = workflow.replace("packages-dir: pypi/", "packages-dir: x/", 1)
    with pytest.raises(ValueError, match="expected 2.*packages-dir"):
        rr.staging_workflow(drifted, **options)


REPOSITORY = "owner/staging"


def _record(number, seconds, **changes):
    request = datetime(2026, 12, 13, number, tzinfo=timezone.utc)
    push, verified = request - timedelta(hours=25), request + timedelta(seconds=seconds)
    return {"repository": REPOSITORY, "version": f"0.0.{number}", "sha": "c" * 40, "check": False, "blockers": [],
            "candidate_first_push_utc": rt.iso_precise(push),
            "candidate_ready_utc": rt.iso_precise(request - timedelta(hours=1)),
            "request_utc": rt.iso_precise(request), "verified_utc": rt.iso_precise(verified),
            "tag_created_utc": rt.iso_precise(request),
            "publish_run": {"id": 70 + number, "conclusion": "success", "event": "push",
                            "created_at": rt.iso(request + timedelta(seconds=2))},
            "first_publish_run": {"id": 70 + number, "conclusion": "success", "event": "push",
                                  "created_at": rt.iso(request + timedelta(seconds=2))},
            "initial": {"tag": "absent", "observed_utc": rt.iso_precise(request), "publish_run": None,
                        "published": {"github": [], "pypi": []}},
            "destinations_after": {"conflicts": [], "missing": {"github": [], "pypi": []}},
            "clocks": rt.clocks(request, push, None, verified,
                                verification_source=rt.OBSERVED_VERIFICATION)} | changes


def _corrupt(**changes):
    return {"kind": "corrupt-bundle-rejection", "repository": REPOSITORY, "version": "0.0.1", "commit": "c" * 40,
            "file": "w.whl", "intact_blockers": [],
            "corrupt_blockers": ["w.whl differs from the manifest (size or SHA-256)"]} | changes


def test_report_needs_three_consecutive_attempts_within_budget():
    assert rr.evaluate([_record(1, 500), _record(2, 590), _record(3, 600)], _corrupt())["passed"]
    broken = rr.evaluate([_record(1, 500), _record(2, 601), _record(3, 500), _record(4, 500)], _corrupt())
    assert not broken["passed"] and broken["best_consecutive"] == 2
    assert broken["attempts"][1]["status"] == "missed"
    # Listing a miss last does not make the others consecutive.
    assert rr.evaluate([_record(1, 500), _record(3, 500), _record(4, 500), _record(2, 601)],
                       _corrupt())["best_consecutive"] == 2


def test_eleven_minute_releases_claiming_500_seconds_are_rejected():
    records = [_record(n, 660) for n in (1, 2, 3)]
    for record in records:
        record["clocks"]["target_a_seconds"] = 500
    result = rr.evaluate(records, _corrupt())
    assert result["best_consecutive"] == 0
    assert all(any("contradicts the timestamps (660" in b for b in a["blockers"]) for a in result["attempts"])
    assert result["attempts"][0]["target_a"] == rt.hms(660)


@pytest.mark.parametrize("changes", [
    {"blockers": ["x"]}, {"check": True}, {"publish_run": None}, {"destinations_after": None},
    {"destinations_after": {"conflicts": [], "missing": {"github": []}}},
    {"destinations_after": {"conflicts": [], "missing": {"github": [], "pypi": ["f"]}}},
    {"verified_utc": None}, {"candidate_first_push_utc": None}, {"candidate_ready_utc": None}, {"clocks": None},
    {"verified_utc": "yesterday"},
    # Negative intervals: verified before the request, pushed or ready after publication.
    {"verified_utc": "2026-12-13T01:59:00Z"}, {"candidate_first_push_utc": "2026-12-13T03:00:00Z"},
    {"candidate_ready_utc": "2026-12-13T03:00:00Z"}, {"candidate_ready_utc": "2026-12-01T00:00:00Z"},
    # Each of these repeats one identity of attempt 1.
    {"version": "0.0.1"}, {"publish_run": {"id": 71}}])
def test_incomplete_or_repeated_evidence_never_counts(changes):
    records = [_record(1, 100), _record(2, 100, **changes), _record(3, 100)]
    result = rr.evaluate(records, _corrupt())
    assert not result["passed"] and any(a["blockers"] for a in result["attempts"])


def test_one_record_given_three_times_is_one_attempt():
    result = rr.evaluate([_record(1, 50)] * 3, _corrupt())
    assert not result["passed"] and result["best_consecutive"] == 1


@pytest.mark.parametrize("receipt", [
    None, _corrupt(corrupt_blockers=[]), _corrupt(intact_blockers=["x"]), _corrupt(version="9.9.9"),
    _corrupt(repository="owner/other"), _corrupt(commit="d" * 40), _corrupt(kind="x")])
def test_rehearsal_needs_a_corruption_rejection_for_a_counted_release(receipt):
    result = rr.evaluate([_record(n, 100) for n in (1, 2, 3)], receipt)
    assert result["best_consecutive"] == 3 and result["problems"] and not result["passed"]


def test_attempts_must_share_one_repository():
    records = [_record(1, 100), _record(2, 100), _record(3, 100, repository="owner/other")]
    assert not rr.evaluate(records, _corrupt())["passed"]


def test_corrupt_command_proves_both_verdicts(dist, tmp_path):  # noqa: F811
    produce(dist, created=rr.rb._now())
    before = {p.name: p.read_bytes() for p in dist.iterdir()}
    out = tmp_path / "corrupt.json"
    argv = ["corrupt", "--dist", str(dist), "--repository", REPO, "--output", str(out)]
    assert rr.main(argv) == 0
    receipt = json.loads(out.read_text())
    assert {p.name: p.read_bytes() for p in dist.iterdir()} == before
    record = _record(1, 100, repository=REPO, version=receipt["version"], sha=SHA)
    assert rr.corruption_problems(receipt, [record]) == []
    # A bundle that was already broken proves nothing.
    next(dist.glob("*.tar.gz")).write_bytes(b"x")
    assert rr.main(argv) == 1


@pytest.mark.parametrize("seconds", [600.001, 600.75])
def test_any_fraction_over_600_seconds_fails(seconds):
    records = [_record(n, seconds) for n in (1, 2, 3)]
    assert all(r["clocks"]["target_a_status"] == "missed" for r in records)
    result = rr.evaluate(records, _corrupt())
    assert not result["passed"] and result["best_consecutive"] == 0
    assert all("over budget" in a["blockers"] for a in result["attempts"])
    # Exactly 600 seconds is within the budget.
    assert rr.evaluate([_record(n, 600) for n in (1, 2, 3)], _corrupt())["passed"]


@pytest.mark.parametrize("seconds", [600.001, 600.75])
def test_whole_second_timestamps_cannot_hide_a_fractional_overrun(seconds):
    # The old recorder truncated timestamps: 600.75 s stored as 600 s of timestamps.
    records = []
    for n in (1, 2, 3):
        record = _record(n, 600)
        record["clocks"] = {**record["clocks"], "target_a_seconds": seconds, "target_a_status": "missed"}
        record["breached"] = True
        records.append(record)
    result = rr.evaluate(records, _corrupt())
    assert not result["passed"] and result["best_consecutive"] == 0
    for attempt in result["attempts"]:
        assert "over budget" in attempt["blockers"]
        assert "the record reports a budget breach" in attempt["blockers"]
        assert any("contradicts the timestamps" in b for b in attempt["blockers"])


@pytest.mark.parametrize("changes", [{"breached": True}, {"clocks": {"target_a_status": "missed"}},
                                     {"clocks": {"target_a_status": "unknown"}}])
def test_a_recorded_breach_or_miss_never_counts(changes):
    records = [_record(n, 500) for n in (1, 2, 3)]
    if "clocks" in changes:
        records[1]["clocks"] = {**records[1]["clocks"], **changes["clocks"]}
    else:
        records[1].update(changes)
    result = rr.evaluate(records, _corrupt())
    assert not result["passed"] and result["best_consecutive"] == 1


def test_clock_disagreement_over_a_microsecond_is_rejected():
    record = _record(1, 500)
    record["clocks"]["target_b_seconds"] += 0.00001
    assert any("target B" in p for p in rr.measured(record)[2])
    record["clocks"]["target_b_seconds"] -= 0.00001
    assert rr.measured(record)[2] == []


@pytest.mark.parametrize("changes,reason", [
    ({"initial": None}, "no record of the tag and destinations"),
    ({"initial": {"tag": "present"}}, "the tag already existed"),
    ({"initial": {"published": {"github": [], "pypi": ["f.whl"]}}}, "files were already published"),
    ({"initial": {"published": {"github": []}}}, "no record of the files published"),
    ({"initial": {"publish_run": {"id": 1}}}, "a publish run already existed"),
    ({"initial": {"observed_utc": "2026-12-13T01:00:00Z"}}, "initial state was not observed within"),
    ({"publish_run": {"created_at": "2026-12-10T00:00:00Z"}}, "did not start within this request"),
    ({"publish_run": {"created_at": None}}, "did not start within this request"),
    ({"publish_run": {"created_at": "x"}}, "did not start within this request"),
    ({"publish_run": {"conclusion": "failure"}}, "the publish run did not succeed")])
def test_only_a_publication_made_within_the_request_counts(changes, reason):
    record = _record(2, 100)
    for key, value in changes.items():
        record[key] = None if value is None else {**(record[key] or {}), **value}
    result = rr.evaluate([_record(1, 100), record, _record(3, 100)], _corrupt())
    assert not result["passed"] and result["best_consecutive"] == 1
    assert any(reason in b for b in result["attempts"][1]["blockers"]), result["attempts"][1]["blockers"]


def test_run_clock_skew_is_bounded():
    record = _record(1, 100)
    request = rt.parse_time(record["request_utc"])
    record["publish_run"]["created_at"] = rt.iso(request - timedelta(seconds=rr.RUN_CLOCK_SKEW_SECONDS))
    assert rr.publication_problems(record) == []
    record["publish_run"]["created_at"] = rt.iso(request - timedelta(seconds=rr.RUN_CLOCK_SKEW_SECONDS + 1))
    assert rr.publication_problems(record) == ["the publish run did not start within this request"]


def test_attempts_are_ordered_by_time_not_text():
    # "...00Z" sorts after "...00.5Z" as text; a miss between them must break the streak.
    first, miss, last = _record(1, 100), _record(2, 700), _record(3, 100)
    base = rt.parse_time(first["request_utc"])
    for record, offset in ((first, 0), (miss, 0.5), (last, 1)):
        request = base + timedelta(seconds=offset)
        verified = request + timedelta(seconds=700 if record is miss else 100)
        push = request - timedelta(hours=25)
        record.update(request_utc=rt.iso_precise(request), verified_utc=rt.iso_precise(verified),
                      candidate_first_push_utc=rt.iso_precise(push),
                      candidate_ready_utc=rt.iso_precise(request - timedelta(hours=1)),
                      clocks=rt.clocks(request, push, None, verified,
                                       verification_source=rt.OBSERVED_VERIFICATION))
        record["initial"]["observed_utc"] = record["tag_created_utc"] = record["request_utc"]
        record["publish_run"]["created_at"] = rt.iso(request + timedelta(seconds=2))
    result = rr.evaluate([last, miss, first, _record(4, 100), _record(5, 100)], _corrupt())
    assert [a["version"] for a in result["attempts"]][:3] == ["0.0.1", "0.0.2", "0.0.3"]
    assert result["best_consecutive"] == 3  # 0.0.3, 0.0.4, 0.0.5 only


def _shifted(record, **times):
    """Move named timestamps of ``record`` by the given timedeltas."""
    record = json.loads(json.dumps(record))
    for path, delta in times.items():
        target = record
        *parents, leaf = path.split("__")
        for parent in parents:
            target = target[parent]
        target[leaf] = rt.iso_precise(rt.parse_time(target[leaf]) + delta)
    return record


DAY = timedelta(days=1)


@pytest.mark.parametrize("times,reason", [
    # Runs created a day after verification cannot have published it.
    ({"publish_run__created_at": DAY, "first_publish_run__created_at": DAY}, "did not start within this request"),
    ({"publish_run__created_at": timedelta(seconds=100 + rr.RUN_CLOCK_SKEW_SECONDS + 1)},
     "did not start within this request"),
    # The initial state is observed before any write, so never after the tag or verification.
    ({"initial__observed_utc": DAY}, "initial state was not observed within"),
    ({"initial__observed_utc": timedelta(seconds=1)}, "initial state was not observed within"),
    ({"tag_created_utc": DAY}, "the tag was not created within this request"),
    ({"tag_created_utc": -timedelta(seconds=1)}, "the tag was not created within this request"),
    # The run is triggered by the tag, so it cannot predate it beyond the run clock skew.
    ({"tag_created_utc": timedelta(seconds=90)}, "did not start within this request")])
def test_impossible_timelines_never_count(times, reason):
    records = [_record(1, 100), _shifted(_record(2, 100), **times), _record(3, 100)]
    result = rr.evaluate(records, _corrupt())
    assert not result["passed"] and result["best_consecutive"] == 1
    assert any(reason in b for b in result["attempts"][1]["blockers"]), result["attempts"][1]["blockers"]


@pytest.mark.parametrize("changes,reason", [
    ({"publish_run": {"event": "workflow_dispatch"}, "first_publish_run": {"event": "workflow_dispatch"}},
     "did not come from the tag-push run"),
    ({"publish_run": {"event": None}}, "did not come from the tag-push run"),
    ({"first_publish_run": None}, "original tag-push run is not the run that published"),
    ({"first_publish_run": {"id": 999}}, "original tag-push run is not the run that published"),
    ({"first_publish_run": {"event": "workflow_dispatch"}}, "original tag-push run is not the run that published")])
def test_dispatch_only_or_lost_tag_runs_never_count(changes, reason):
    record = _record(2, 100)
    for key, value in changes.items():
        record[key] = None if value is None else {**(record[key] or {}), **value}
    result = rr.evaluate([_record(1, 100), record, _record(3, 100)], _corrupt())
    assert not result["passed"] and result["best_consecutive"] == 1
    assert any(reason in b for b in result["attempts"][1]["blockers"]), result["attempts"][1]["blockers"]


def test_three_fresh_tag_push_releases_still_pass():
    assert rr.evaluate([_record(n, 500) for n in (1, 2, 3)], _corrupt())["passed"]
