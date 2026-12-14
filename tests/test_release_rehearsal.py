"""Rehearsal tooling for the ten-minute release (no network)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from scripts import release_rehearsal as rr

ROOT = Path(os.environ.get("FORGE3D_CI_CONTRACT_ROOT", Path(__file__).resolve().parents[1]))
PUBLISH = ROOT / ".github/workflows/publish.yml"


def _staging(**kwargs):
    options = dict(upload_url="https://test.pypi.org/legacy/", index_base="https://test.pypi.org",
                   environment="testpypi") | kwargs
    return rr.staging_workflow(PUBLISH.read_text(encoding="utf-8"), **options)


def test_staging_workflow_targets_only_the_staging_index():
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
    with pytest.raises(ValueError, match="expected 2"):
        rr.staging_workflow(PUBLISH.read_text(encoding="utf-8").replace("packages-dir: pypi/", "packages-dir: x/", 1),
                            upload_url="u", index_base="https://test.pypi.org", environment="t")


def _record(seconds, blockers=(), check=False):
    return {"version": "0.0.1", "request_utc": "2026-12-13T12:00:00Z", "check": check,
            "blockers": list(blockers),
            "clocks": {"target_a_seconds": seconds, "target_a": f"{seconds}s", "target_b": "unknown"}}


def test_report_needs_three_consecutive_attempts_within_budget():
    assert rr.evaluate([_record(500), _record(590), _record(600)])["passed"]
    broken = rr.evaluate([_record(500), _record(601), _record(500), _record(500)])
    assert not broken["passed"] and broken["best_consecutive"] == 2
    assert broken["attempts"][1]["status"] == "missed"
    # A blocked attempt or a check-only run never counts.
    assert not rr.evaluate([_record(100), _record(100, blockers=["x"]), _record(100)])["passed"]
    assert not rr.evaluate([_record(100, check=True)] * 3)["passed"]
    assert not rr.evaluate([_record(None)] * 3)["passed"]
