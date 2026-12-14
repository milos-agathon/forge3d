"""The release operator command: tag once, watch publish, verify, time."""
from __future__ import annotations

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
                 after=None, step=timedelta(seconds=30)):
        self.now = START
        self.step = step
        self.writes: list[tuple[str, dict]] = []
        self.tag = tag
        self.inventories = [before or {"github": {}, "pypi": {}}] + list(after or [{"github": DIGESTS,
                                                                                    "pypi": DIGESTS}])
        self.runs = list(runs or [[{"id": 7, "head_branch": TAG, "status": "completed",
                                     "conclusion": "success", "created_at": "x"}]])
        ready = {"version": VERSION, "sha": SHA, "source_run": "run/1", "run_attempt": 1,
                 "artifact_id": 3, "expires_at": "2026-12-19T00:00:00Z", "files": FILES,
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
        return self.inventories.pop(0) if len(self.inventories) > 1 else self.inventories[0]

    def get(self, endpoint):
        if endpoint.endswith(f"git/ref/tags/{TAG}"):
            if self.tag is None:
                raise subprocess.CalledProcessError(1, "gh", stderr="HTTP 404: Not Found")
            return {"object": {"type": "tag" if self.tag["annotated"] else "commit", "sha": "t" * 40}}
        if "/git/tags/" in endpoint:
            return {"object": {"type": "commit", "sha": self.tag["commit"]}}
        if "/actions/workflows/" in endpoint:
            assert f"head_sha={SHA}" in endpoint and "event=push" in endpoint
            return {"workflow_runs": self.runs.pop(0) if len(self.runs) > 1 else self.runs[0]}
        raise AssertionError(endpoint)

    def post(self, endpoint, fields):
        self.writes.append((endpoint, fields))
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


def test_check_mode_makes_no_changes(monkeypatch):
    fake = Fake(monkeypatch)
    code, record = release("--check")
    assert code == 0 and record["would"] == "create tag"
    assert fake.writes == []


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
