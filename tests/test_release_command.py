"""The release operator command: tag once, watch publish, verify, time."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta, timezone

import pytest

from scripts import release as rel

REPO = "milos-agathon/forge3d"
SHA = "c" * 40
OTHER = "d" * 40
VERSION = "1.54.0"
TAG = f"v{VERSION}"
START = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
FILES = [{"name": f"forge3d-{VERSION}-{i}.whl", "platform": p, "size": 1, "sha256": f"{i}" * 64}
         for i, p in enumerate(("windows-x64", "linux-x64", "linux-arm64", "macos-universal2", "sdist"))]
DIGESTS = {f["name"]: f["sha256"] for f in FILES}


class Fake:
    """GitHub, PyPI and wall clock for one release attempt."""

    def __init__(self, monkeypatch, *, blockers=(), tag=None, before=None, runs=None,
                 after=None, step=timedelta(seconds=30), recovery=None):
        self.now = START
        self.step = step
        self.writes: list[tuple[str, dict]] = []
        self.tag = tag
        self.inventories = [before or {"github": {}, "pypi": {}}] + list(after or [{"github": DIGESTS,
                                                                                    "pypi": DIGESTS}])
        self.runs = list(runs if runs is not None else [[{"id": 7, "head_branch": TAG, "status": "completed",
                                                         "conclusion": "success",
                                                         "created_at": "2026-12-13T12:00:05Z"}]])
        self.recovery = list(recovery or [[]])
        self.tag_reads = 0
        self.tag_delay = timedelta(0)
        ready = {"version": VERSION, "sha": SHA, "source_run": "run/1", "run_attempt": 1,
                 "artifact_id": 3, "created_at": "2026-12-12T18:00:00Z", "expires_at": "2026-12-19T00:00:00Z", "files": FILES,
                 "blockers": list(blockers)}
        monkeypatch.setattr(rel.rb, "readiness", lambda repository, version: dict(ready))
        monkeypatch.setattr(rel.rb, "remote_inventory", self.inventory)
        monkeypatch.setattr(rel, "gh_json", self.get)
        monkeypatch.setattr(rel, "gh_write", self.post)
        monkeypatch.setattr(rel, "_now", lambda: self.now)
        monkeypatch.setattr(rel, "_sleep", self.sleep)

    def sleep(self, seconds):
        self.now += self.step

    def inventory(self, *args):
        found = self.inventories.pop(0) if len(self.inventories) > 1 else self.inventories[0]
        if isinstance(found, Exception):
            raise found
        return found

    def get(self, endpoint):
        if endpoint.endswith(f"git/ref/tags/{TAG}"):
            self.tag_reads += 1
            self.now += self.tag_delay
            if self.tag is None:
                raise subprocess.CalledProcessError(1, "gh", stderr="HTTP 404: Not Found")
            return {"object": {"type": "tag" if self.tag["annotated"] else "commit", "sha": self.tag.get("object", "t" * 40)}}
        if "/git/tags/" in endpoint:
            return {"object": {"type": "commit", "sha": self.tag["commit"]}}
        if "/actions/workflows/" in endpoint and "event=workflow_dispatch" in endpoint:
            assert "branch=main" in endpoint
            runs = self.recovery.pop(0) if len(self.recovery) > 1 else self.recovery[0]
            return {"workflow_runs": [{"event": "workflow_dispatch", **run} for run in runs]}
        if "/actions/workflows/" in endpoint:
            assert f"head_sha={SHA}" in endpoint and "event=push" in endpoint
            if not self.runs:
                return {"workflow_runs": []}
            runs = self.runs.pop(0) if len(self.runs) > 1 else self.runs[0]
            return {"workflow_runs": [{"event": "push", **run} for run in runs]}
        raise AssertionError(endpoint)

    def post(self, endpoint, fields):
        self.writes.append((endpoint, fields))
        if endpoint.endswith("/git/refs"):
            self.tag = {"annotated": True, "commit": SHA, "object": fields["sha"]}
        return {"sha": "a" * 40}


def release(*extra, record=None):
    argv = ["--version", VERSION, "--repository", REPO, "--timeout", "3600", "--verify-wait", "600", *extra]
    if record:
        argv += ["--record", str(record)]
    return rel.run(rel.parse_args(argv), say=lambda line: None)


def test_incomplete_candidate_reports_blockers_before_any_tag(monkeypatch, tmp_path):
    fake = Fake(monkeypatch, blockers=["run 5 has no green full-scope summary"])
    code, record = release(record=tmp_path / "timing.json")
    assert code == 2 and fake.writes == []
    assert record["blockers"] == ["not ready: run 5 has no green full-scope summary"]
    assert (tmp_path / "timing.json").exists()
    assert record["request_utc"] == "2026-12-13T12:00:00Z"


def test_check_mode_makes_no_changes(monkeypatch, tmp_path):
    fake = Fake(monkeypatch)
    code, record = release("--check")
    assert code == 0 and record["would"] == "create tag"
    assert fake.writes == []
    # Not even a local record: a check with a new --record path writes nothing.
    for blockers in ([], ["bundle expired"]):
        fake = Fake(monkeypatch, blockers=blockers)
        path = tmp_path / f"check-{len(blockers)}.json"
        release("--check", record=path)
        assert not path.exists() and fake.writes == []


def test_authorized_release_tags_the_verified_commit_and_records_both_clocks(monkeypatch):
    fake = Fake(monkeypatch)
    code, record = release("--candidate-first-push-utc", "2026-12-12T12:00:00Z")
    assert code == 0, record["blockers"]
    assert fake.writes == [
        (f"repos/{REPO}/git/tags", {"tag": TAG, "message": f"forge3d {TAG}", "object": SHA, "type": "commit"}),
        (f"repos/{REPO}/git/refs", {"ref": f"refs/tags/{TAG}", "sha": "a" * 40}),
    ]
    assert record["tag_action"] == "created" and record["publish_run"]["id"] == 7
    assert record["clocks"]["target_a_status"] == "met"
    assert record["clocks"]["target_b"] == "24h 00m 00s"


def test_existing_matching_tag_resumes_without_writing(monkeypatch):
    fake = Fake(monkeypatch, tag={"annotated": True, "commit": SHA},
                before={"github": {FILES[0]["name"]: FILES[0]["sha256"]}, "pypi": {}})
    code, record = release()
    assert code == 0 and record["tag_action"] == "resumed"
    assert fake.writes == []


@pytest.mark.parametrize("tag", [{"annotated": True, "commit": OTHER}, {"annotated": False, "commit": SHA}])
def test_conflicting_tag_stops_before_any_write(monkeypatch, tag):
    fake = Fake(monkeypatch, tag=tag)
    code, record = release()
    assert code == 3 and fake.writes == []
    assert record["blockers"]


def test_different_published_digest_stops_before_tagging(monkeypatch):
    fake = Fake(monkeypatch, before={"github": {}, "pypi": {FILES[1]["name"]: "f" * 64}})
    code, record = release()
    assert code == 3 and fake.writes == []
    assert record["blockers"][0].startswith("destination conflict: pypi")


def test_slow_release_alerts_records_a_breach_and_still_finishes(monkeypatch):
    pending = [{"id": 7, "head_branch": TAG, "status": "in_progress", "created_at": "x"}]
    done = [{**pending[0], "status": "completed", "conclusion": "success"}]
    messages = []
    fake = Fake(monkeypatch, runs=[pending] * 30 + [done], step=timedelta(seconds=30))
    code, record = rel.run(rel.parse_args(["--version", VERSION]), say=messages.append)
    assert code == 0
    assert record["alerted"] and record["breached"]
    assert record["clocks"]["target_a_status"] == "missed"
    assert sum("::warning::" in m for m in messages) == 1
    assert sum("budget breached" in m for m in messages) == 1
    assert fake.writes


def test_failed_publish_or_incomplete_destinations_fail(monkeypatch):
    Fake(monkeypatch, runs=[[{"id": 7, "head_branch": TAG, "status": "completed", "conclusion": "failure"}]])
    code, record = release()
    assert code == 4 and record["blockers"] == ["publish run completed/failure"]
    partial = {"github": DIGESTS, "pypi": {}}
    Fake(monkeypatch, after=[partial], step=timedelta(minutes=5))
    code, record = release()
    assert code == 5
    assert all(b.startswith("pypi missing") for b in record["blockers"]) and len(record["blockers"]) == 5
    assert "verified_utc" not in record


def test_publish_run_for_another_tag_is_ignored(monkeypatch):
    other = [{"id": 8, "head_branch": "v9.9.9", "status": "completed", "conclusion": "success"}]
    Fake(monkeypatch, runs=[other], step=timedelta(minutes=30))
    code, record = release("--timeout", "0")
    assert code == 4 and record["blockers"] == ["publish run not found"]


MATCHING = {"annotated": True, "commit": SHA}
FAILED = {"id": 7, "run_attempt": 1, "head_branch": TAG, "status": "completed", "conclusion": "failure",
          "created_at": "x"}
RERUN = (f"repos/{REPO}/actions/runs/7/rerun-failed-jobs", {})


def test_failed_publish_run_is_rerun_and_the_old_attempt_is_not_mistaken_for_it(monkeypatch):
    running = {**FAILED, "run_attempt": 2, "status": "in_progress", "conclusion": None}
    done = {**running, "status": "completed", "conclusion": "success"}
    # GitHub keeps reporting attempt 1 for a moment after the rerun request.
    fake = Fake(monkeypatch, tag=MATCHING, runs=[[FAILED], [FAILED], [running], [done]],
                before={"github": DIGESTS, "pypi": {}})
    code, record = release()
    assert code == 0, record["blockers"]
    assert fake.writes == [RERUN]
    assert record["publish_run"]["run_attempt"] == 2 and record["publish_action"] == "reran failed jobs of 7"


@pytest.mark.parametrize("change,reason", [
    (None, "disappeared"), ({"annotated": True, "commit": OTHER}, "already points to"),
    ({"annotated": True, "commit": SHA, "object": "b" * 40}, "was replaced"),
    ({"annotated": False, "commit": SHA}, "lightweight")])
def test_tag_changed_during_publication_is_not_a_success(monkeypatch, change, reason):
    verify = rel.verify_destinations
    for start in (None, MATCHING):
        fake = Fake(monkeypatch, tag=start)

        def changed(*args, fake=fake):
            fake.tag = change
            return verify(*args)

        monkeypatch.setattr(rel, "verify_destinations", changed)
        code, record = release()
        assert code == 5 and reason in record["blockers"][0] and "verified_utc" not in record


def test_rerun_that_fails_again_still_fails(monkeypatch):
    fake = Fake(monkeypatch, tag=MATCHING, runs=[[FAILED], [{**FAILED, "run_attempt": 2}]])
    code, record = release()
    assert code == 4 and record["blockers"] == ["publish run completed/failure"]
    assert fake.writes == [RERUN]


def test_failed_run_with_every_file_published_is_only_verified(monkeypatch):
    fake = Fake(monkeypatch, tag=MATCHING, runs=[[FAILED]], before={"github": DIGESTS, "pypi": DIGESTS})
    code, record = release()
    assert code == 0 and fake.writes == [] and record["verified_utc"]


@pytest.mark.parametrize("before", [
    {"github": {}, "pypi": {FILES[1]["name"]: "f" * 64}}, rel.rb.LookupFailed("GitHub release lookup failed: HTTP 502")])
def test_conflict_or_unreadable_destination_never_reruns_or_tags(monkeypatch, before):
    for tag in (MATCHING, None):
        fake = Fake(monkeypatch, tag=tag, runs=[[FAILED]], before=before)
        code, record = release()
        assert code == 3 and fake.writes == [] and record["blockers"]


def test_check_reports_the_rerun_without_writing(monkeypatch):
    fake = Fake(monkeypatch, tag=MATCHING, runs=[[FAILED]])
    code, record = release("--check")
    assert code == 0 and record["would"] == "rerun failed publish jobs for" and fake.writes == []


def test_lookup_failure_while_verifying_is_retried_until_the_deadline(monkeypatch):
    down = rel.rb.LookupFailed("index down")
    Fake(monkeypatch, after=[down, {"github": DIGESTS, "pypi": DIGESTS}])
    assert release()[0] == 0
    Fake(monkeypatch, after=[down], step=timedelta(minutes=5))
    code, record = release()
    assert code == 5 and record["blockers"] == ["index down"]


def test_retries_keep_the_first_request_time_and_candidate_push(monkeypatch, tmp_path):
    path = tmp_path / "timing.json"
    Fake(monkeypatch, blockers=["bundle expired"])
    assert release("--candidate-first-push-utc", "2026-12-12T12:00:00Z", record=path)[0] == 2
    # A check in between neither restarts the clock nor replaces the live record.
    Fake(monkeypatch).now = START + timedelta(minutes=5)
    release("--check", record=path)
    assert json.loads(path.read_text())["blockers"] == ["not ready: bundle expired"]
    Fake(monkeypatch).now = START + timedelta(minutes=11)
    code, record = release(record=path)
    assert code == 0 and record["attempt"] == 2
    assert record["request_utc"] == "2026-12-13T12:00:00Z"
    assert record["clocks"]["target_a_status"] == "missed" and record["breached"]
    assert record["clocks"]["target_b_seconds"] == 24 * 3600 + 11 * 60
    assert record["clocks"]["candidate_ready"] == "2026-12-12T18:00:00Z"
    # A finished record is evidence and is never overwritten.
    with pytest.raises(SystemExit, match="already records a verified release"):
        release(record=path)


def test_request_time_survives_a_crash_and_foreign_records_are_refused(monkeypatch, tmp_path):
    path = tmp_path / "timing.json"
    Fake(monkeypatch)

    def crash(*args, **kwargs):
        raise OSError("connection lost")

    monkeypatch.setattr(rel.rb, "readiness", crash)
    code, record = release(record=path)
    # A failed lookup is a recorded blocker with its wait, never an unrecorded exit.
    saved = json.loads(path.read_text())
    assert code == 6 and saved["request_utc"] == "2026-12-13T12:00:00Z"
    assert saved["blockers"] == ["release step failed: OSError: connection lost"]
    assert saved["elapsed_seconds"] == 0 and saved["clocks"]["target_a_status"] == "unknown"
    assert [entry["exit"] for entry in saved["history"]] == [6]
    path.write_text(json.dumps({"repository": REPO, "version": "1.0.0", "check": False,
                                "request_utc": "2026-12-13T12:00:00Z"}))
    with pytest.raises(SystemExit, match="use another --record path"):
        release(record=path)


def test_a_real_record_is_accepted_as_rehearsal_evidence(monkeypatch):
    from scripts import release_rehearsal

    Fake(monkeypatch)
    _, record = release("--candidate-first-push-utc", "2026-12-12T12:00:00Z")
    assert release_rehearsal.evidence_problems(record, set()) == []


# ---------------------------------------------------------------------------
# The clock stops after the last successful check, to the microsecond.
# ---------------------------------------------------------------------------

def _slow_final_check(monkeypatch, listed_at, tag_seconds):
    fake = Fake(monkeypatch)
    inventory = fake.inventory

    def listed(*args):
        found = inventory(*args)
        if found == {"github": DIGESTS, "pypi": DIGESTS}:
            fake.now = START + listed_at
            fake.tag_delay = timedelta(seconds=tag_seconds)  # the final tag read is slow
        return found

    monkeypatch.setattr(rel.rb, "remote_inventory", listed)
    return fake


def test_final_tag_check_counts_towards_the_release_time(monkeypatch):
    fake = _slow_final_check(monkeypatch, timedelta(seconds=598), 5)
    messages = []
    code, record = rel.run(rel.parse_args(["--version", VERSION]), say=messages.append)
    assert code == 0 and fake.tag_reads == 2  # publication itself still succeeded
    assert record["clocks"]["target_a_seconds"] == 603
    assert record["clocks"]["target_a_status"] == "missed" and record["breached"]
    assert record["verified_utc"] == "2026-12-13T12:10:03Z"
    assert sum("budget breached" in m for m in messages) == 1
    # Control: a quick final check inside the budget is met.
    _slow_final_check(monkeypatch, timedelta(seconds=590), 5)
    code, record = release()
    assert code == 0 and record["clocks"]["target_a_seconds"] == 595
    assert record["clocks"]["target_a_status"] == "met" and not record["breached"]


@pytest.mark.parametrize("extra,status", [(timedelta(0), "met"), (timedelta(milliseconds=1), "missed"),
                                          (timedelta(milliseconds=750), "missed")])
def test_subsecond_release_time_is_kept(monkeypatch, extra, status):
    from scripts import release_rehearsal

    _slow_final_check(monkeypatch, timedelta(seconds=600) + extra, 0)
    code, record = release("--candidate-first-push-utc", "2026-12-12T12:00:00Z")
    assert code == 0 and record["clocks"]["target_a_status"] == status
    assert rel.rt.parse_time(record["verified_utc"]) == START + timedelta(seconds=600) + extra
    assert record["clocks"]["target_a_seconds"] == (timedelta(seconds=600) + extra).total_seconds()
    problems = release_rehearsal.evidence_problems(record, set())
    assert (problems == []) == (status == "met"), problems


# ---------------------------------------------------------------------------
# A matching tag whose tag-push publish run cannot be found
# ---------------------------------------------------------------------------

RECOVERY = {"id": 90, "run_attempt": 1, "head_branch": "main", "display_title": f"Publish {TAG}",
            "status": "in_progress", "conclusion": None, "created_at": "y"}


def test_missing_run_with_everything_published_rechecks_the_tag_and_finishes(monkeypatch):
    fake = Fake(monkeypatch, tag=MATCHING, runs=[], before={"github": DIGESTS, "pypi": DIGESTS})
    code, record = release()
    assert code == 0, record["blockers"]
    assert fake.writes == [] and fake.tag_reads == 2 and record["verified_utc"]
    assert record["publish_run"] is None and "no publish run" in record["publish_action"]


def test_missing_run_with_missing_files_names_the_recovery_and_keeps_the_request(monkeypatch, tmp_path):
    path = tmp_path / "timing.json"
    partial = {"github": DIGESTS, "pypi": {FILES[0]["name"]: FILES[0]["sha256"]}}
    for recovery in ([], [{**RECOVERY, "display_title": f"Publish {TAG} (dry run)"}],
                     [{**RECOVERY, "display_title": "Publish v9.9.9"}], [{**RECOVERY, "head_branch": "feature"}]):
        fake = Fake(monkeypatch, tag=MATCHING, runs=[], before=partial, recovery=[recovery])
        code, record = release(record=path)
        assert code == 4 and fake.writes == []  # never retags, never waits for a run that cannot come
        assert "-f release_tag=v1.54.0 -f dry_run=false" in record["blockers"][0]
        assert "4 file entries are missing" in record["blockers"][0]
        assert record["request_utc"] == "2026-12-13T12:00:00Z"
        assert fake.now == START  # it stopped at once
    assert json.loads(path.read_text())["attempt"] == 4
    Fake(monkeypatch, tag=MATCHING, runs=[], before=partial)
    assert release("--check")[1]["would"] == "request protected recovery for"


def test_missing_run_follows_the_protected_recovery_dispatch(monkeypatch, tmp_path):
    path = tmp_path / "timing.json"
    partial = {"github": DIGESTS, "pypi": {}}
    Fake(monkeypatch, tag=MATCHING, runs=[], before=partial)
    assert release(record=path)[0] == 4
    done = {**RECOVERY, "status": "completed", "conclusion": "success"}
    fake = Fake(monkeypatch, tag=MATCHING, runs=[], before=partial, recovery=[[RECOVERY], [RECOVERY], [done]])
    fake.now = START + timedelta(minutes=3)
    code, record = release(record=path)
    assert code == 0, record["blockers"]
    assert fake.writes == [] and record["publish_run"]["id"] == 90
    assert record["publish_action"] == "resumed recovery run 90"
    assert record["request_utc"] == "2026-12-13T12:00:00Z" and record["attempt"] == 2
    # A failed recovery run is rerun like a failed tag-push run.
    failed = {**RECOVERY, "status": "completed", "conclusion": "failure"}
    again = {**failed, "run_attempt": 2, "conclusion": "success"}
    fake = Fake(monkeypatch, tag=MATCHING, runs=[], before=partial, recovery=[[failed], [failed], [again]])
    code, record = release()
    assert code == 0 and fake.writes == [(f"repos/{REPO}/actions/runs/90/rerun-failed-jobs", {})]


# ---------------------------------------------------------------------------
# Rehearsal evidence needs a publication made within the request
# ---------------------------------------------------------------------------

def _rehearsal_report(records):
    from scripts import release_rehearsal

    receipt = {"kind": "corrupt-bundle-rejection", "repository": REPO, "version": records[0]["version"],
               "commit": SHA, "file": "w.whl", "intact_blockers": [],
               "corrupt_blockers": ["w.whl differs from the manifest (size or SHA-256)"]}
    return release_rehearsal.evaluate(records, receipt)


def test_rechecking_finished_releases_never_counts_as_rehearsals(monkeypatch):
    # Already published before the request: tag, completed push run, every file.
    old_run = {"id": 7, "head_branch": TAG, "status": "completed", "conclusion": "success",
               "created_at": "2026-12-10T09:00:00Z"}
    records = []
    for n in range(3):
        fake = Fake(monkeypatch, tag=MATCHING, runs=[[{**old_run, "id": 7 + n}]],
                    before={"github": DIGESTS, "pypi": DIGESTS})
        fake.now = START + timedelta(hours=n)
        code, record = release()
        assert code == 0 and fake.writes == [] and record["tag_action"] == "resumed"  # still verifies
        record = {**record, "version": f"0.0.{n + 1}"}
        records.append(record)
    result = _rehearsal_report(records)
    assert not result["passed"] and result["best_consecutive"] == 0
    for attempt in result["attempts"]:
        assert "the tag already existed when the release was requested" in attempt["blockers"]
        assert "files were already published when the release was requested" in attempt["blockers"]
        assert "the publish run did not start within this request" in attempt["blockers"]
    # Control: fresh tags created and published within their own requests count.
    fresh = []
    for n in range(3):
        fake = Fake(monkeypatch, runs=[[{"id": 20 + n, "head_branch": TAG, "status": "completed",
                                         "conclusion": "success",
                                         "created_at": rel.rt.iso(START + timedelta(hours=n, seconds=5))}]])
        fake.now = START + timedelta(hours=n)
        code, record = release("--candidate-first-push-utc", "2026-12-12T12:00:00Z")
        assert code == 0 and record["tag_action"] == "created" and fake.writes
        fresh.append({**record, "version": f"0.0.{n + 1}"})
    report = _rehearsal_report(fresh)
    assert report["passed"], report


def test_a_retry_within_the_same_request_stays_eligible(monkeypatch, tmp_path):
    from scripts import release_rehearsal

    path = tmp_path / "timing.json"
    failed = {**FAILED, "created_at": "2026-12-13T12:00:05Z"}
    fake = Fake(monkeypatch, runs=[[failed]])
    code, first = release("--candidate-first-push-utc", "2026-12-12T12:00:00Z", record=path)
    assert code == 4 and first["tag_action"] == "created" and first["initial"]["tag"] == "absent"
    # The retry finds the tag it created and the failed run; it reruns that run.
    done = {**failed, "run_attempt": 2, "conclusion": "success"}
    fake = Fake(monkeypatch, tag={**MATCHING, "object": "a" * 40}, runs=[[failed], [failed], [done]],
                before={"github": DIGESTS, "pypi": {}})
    fake.now = START + timedelta(minutes=2)
    code, record = release(record=path)
    assert code == 0 and record["tag_action"] == "resumed" and record["attempt"] == 2
    assert record["initial"] == first["initial"] and record["tag_created_utc"] == first["tag_created_utc"]
    assert record["first_publish_run"]["id"] == 7 and record["publish_run"]["run_attempt"] == 2
    assert release_rehearsal.publication_problems(record) == []


def test_a_crash_after_tagging_keeps_the_fresh_initial_state(monkeypatch, tmp_path):
    path = tmp_path / "timing.json"
    Fake(monkeypatch)

    def lost(*args, **kwargs):
        raise OSError("connection lost")

    monkeypatch.setattr(rel, "watch_publish", lost)
    code, _ = release(record=path)
    saved = json.loads(path.read_text())
    assert code == 6 and saved["blockers"] == ["release step failed: OSError: connection lost"]
    assert saved["initial"]["tag"] == "absent" and saved["tag_created_utc"]
    monkeypatch.undo()
    Fake(monkeypatch, tag={**MATCHING, "object": "a" * 40})
    code, record = release(record=path)
    assert code == 0 and record["tag_action"] == "resumed" and record["initial"]["tag"] == "absent"
    # Both attempts stay in the record, in order, with the first one's failure.
    assert [entry["exit"] for entry in record["history"]] == [6, 0]
    assert record["history"][0]["blockers"] == ["release step failed: OSError: connection lost"]
    assert record["request_utc"] == saved["request_utc"]


def test_blocked_request_records_its_wait_and_the_breach(monkeypatch, tmp_path):
    # The readiness lookup itself takes 611 s before it reports a blocker.
    fake = Fake(monkeypatch)

    def slow_blocked(repository, version):
        fake.now += timedelta(seconds=611)
        return {"blockers": ["no eligible prepared bundle"]}

    monkeypatch.setattr(rel.rb, "readiness", slow_blocked)
    messages = []
    path = tmp_path / "timing.json"
    code, record = rel.run(rel.parse_args(["--version", VERSION, "--record", str(path)]), say=messages.append)
    assert code == 2 and fake.writes == []
    assert record["elapsed_seconds"] == 611
    assert record["last_observed_utc"] == "2026-12-13T12:10:11Z"
    assert record["alerted"] and record["breached"]
    assert record["clocks"]["target_a_status"] == "missed"
    assert sum("budget breached" in m for m in messages) == 1
    saved = json.loads(path.read_text())
    assert saved["breached"] and saved["elapsed_seconds"] == 611


def test_blocked_request_inside_the_budget_is_not_a_breach(monkeypatch):
    Fake(monkeypatch, blockers=["no eligible prepared bundle"])
    code, record = release()
    assert code == 2
    assert record["elapsed_seconds"] == 0 and not record["alerted"] and not record["breached"]
    assert record["clocks"]["target_a_status"] == "unknown"


def test_verified_release_breach_uses_the_verification_time(monkeypatch):
    # The final tag read ends exactly at 600 s: met, even though the clock is read after it.
    fake = Fake(monkeypatch, step=timedelta(seconds=0))
    fake.tag_delay = timedelta(seconds=300)
    code, record = release()
    assert code == 0
    assert record["clocks"]["target_a_seconds"] == record["elapsed_seconds"] <= 600
    assert record["breached"] is (record["elapsed_seconds"] > 600)


@pytest.mark.parametrize(("argv", "message"), [
    ([], "--record"),
    (["--record", "{record}"], "--candidate-first-push-utc"),
    (["--record", "{record}", "--candidate-first-push-utc", "yesterday"], "UTC time"),
    (["--record", "{record}", "--candidate-first-push-utc", "2026-12-12T12:00:00"], "UTC time"),
])
def test_live_command_needs_a_record_and_the_first_push(monkeypatch, tmp_path, capsys, argv, message):
    fake = Fake(monkeypatch)
    argv = [arg.replace("{record}", str(tmp_path / "timing.json")) for arg in argv]
    assert rel.main(["--version", VERSION, "--repository", REPO, *argv]) == 2
    assert message in capsys.readouterr().err
    assert fake.writes == [] and not (tmp_path / "timing.json").exists()


def test_live_retry_reuses_the_recorded_first_push_and_check_needs_neither(monkeypatch, tmp_path):
    path = tmp_path / "timing.json"
    Fake(monkeypatch, blockers=["bundle expired"])
    assert rel.main(["--version", VERSION, "--repository", REPO, "--record", str(path),
                     "--candidate-first-push-utc", "2026-12-12T12:00:00Z"]) == 2
    Fake(monkeypatch, blockers=["bundle expired"])
    assert rel.live_request_errors(rel.parse_args(["--version", VERSION, "--repository", REPO,
                                                   "--record", str(path)])) == []
    assert rel.live_request_errors(rel.parse_args(["--version", VERSION, "--check"])) == []


def test_a_retry_cannot_move_the_target_b_start(monkeypatch, tmp_path):
    path = tmp_path / "timing.json"
    Fake(monkeypatch, blockers=["not yet"])
    first = "2026-12-12T12:00:00Z"
    code, _ = release("--candidate-first-push-utc", first, record=path)
    assert code == 2
    args = rel.parse_args(["--version", VERSION, "--record", str(path),
                           "--candidate-first-push-utc", "2026-12-11T12:00:00Z"])
    errors = rel.live_request_errors(args)
    assert len(errors) == 1 and "cannot move it" in errors[0]
    # The recorded start is reused when the retry omits it, and the same time is accepted.
    for extra in ([], ["--candidate-first-push-utc", first]):
        args = rel.parse_args(["--version", VERSION, "--record", str(path), *extra])
        assert rel.live_request_errors(args) == []
    _, record = release(record=path)
    assert record["candidate_first_push_utc"] == first
    assert [entry["exit"] for entry in record["history"]] == [2, 2]
