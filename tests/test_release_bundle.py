"""Prepared release bundle: manifest producer, offline verifier and readiness."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import tarfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts import release_bundle as rb

REPO = "milos-agathon/forge3d"
SHA = "c" * 40
OTHER = "d" * 40
VERSION = "1.54.0"
NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
NAMES = {
    "windows-x64": f"forge3d-{VERSION}-cp310-abi3-win_amd64.whl",
    "linux-x64": f"forge3d-{VERSION}-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    "linux-arm64": f"forge3d-{VERSION}-cp310-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
    "macos-universal2": f"forge3d-{VERSION}-cp310-abi3-macosx_10_12_universal2.whl",
    "sdist": f"forge3d-{VERSION}.tar.gz",
}


def make_wheel(path: Path, version=VERSION, commit=SHA):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"forge3d-{version}.dist-info/METADATA",
                         f"Metadata-Version: 2.1\nName: forge3d\nVersion: {version}\n")
        native = "forge3d/_forge3d.pyd" if "win" in path.name else "forge3d/_forge3d.abi3.so"
        archive.writestr(native, b"\x00ELF" + commit.encode() + b"\x00" * 64)


def make_sdist(path: Path, version=VERSION, cargo_version=VERSION):
    root = path.name[: -len(".tar.gz")]
    with tarfile.open(path, "w:gz") as archive:
        for name, text in ((f"{root}/PKG-INFO", f"Metadata-Version: 2.1\nName: forge3d\nVersion: {version}\n"),
                           (f"{root}/Cargo.toml", f'[package]\nname = "forge3d"\nversion = "{cargo_version}"\n')):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


@pytest.fixture
def dist(tmp_path):
    folder = tmp_path / "dist"
    folder.mkdir()
    for platform, name in NAMES.items():
        (make_sdist if platform == "sdist" else make_wheel)(folder / name)
    return folder


def produce(dist, **overrides):
    records, problems, version = rb.inventory(dist, SHA)
    assert problems == [] and version == VERSION
    kwargs = dict(repository=REPO, sha=SHA, version=VERSION, run_id=500, run_attempt=1,
                  event="workflow_dispatch", ref=rb.TRUSTED_REF, workflow=rb.TRUSTED_WORKFLOW,
                  source_artifacts={p: {"id": 900 + i, "name": f"wheels-{p}"} for i, p in enumerate(rb.PLATFORMS)},
                  smoke={p: SHA for p in rb.WHEEL_PLATFORMS}, created=NOW - timedelta(hours=1))
    kwargs.update(overrides)
    manifest = rb.build_manifest(records, **kwargs)
    (dist / rb.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def verify(manifest, dist, **kwargs):
    return rb.verify_manifest(manifest, dist, repository=REPO, now=NOW, **kwargs)


# ---------------------------------------------------------------------------
# Offline verification
# ---------------------------------------------------------------------------

def test_known_good_bundle_verifies(dist):
    manifest = produce(dist)
    assert verify(manifest, dist, sha=SHA, version=VERSION) == []
    assert [f["platform"] for f in manifest["files"]] == list(rb.PLATFORMS)
    assert manifest["expires_at"] == "2026-12-20T11:00:00Z"
    assert manifest["tag"] == "v1.54.0"
    assert all(f["source_artifact_id"] for f in manifest["files"])


def test_changed_byte_is_rejected(dist):
    manifest = produce(dist)
    path = dist / NAMES["linux-x64"]
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))
    assert any("differs from the manifest" in b for b in verify(manifest, dist))


def test_extra_and_missing_files_are_rejected(dist):
    manifest = produce(dist)
    (dist / "forge3d-1.54.0-cp310-abi3-win32.whl").write_bytes(b"x")
    assert any("extra file" in b for b in verify(manifest, dist))
    (dist / "forge3d-1.54.0-cp310-abi3-win32.whl").unlink()
    (dist / NAMES["sdist"]).unlink()
    assert any("missing file" in b for b in verify(manifest, dist))


def test_wrong_platform_is_rejected(dist):
    (dist / NAMES["linux-x64"]).unlink()
    make_wheel(dist / f"forge3d-{VERSION}-cp310-abi3-linux_x86_64.whl")  # not manylinux
    records, problems, _ = rb.inventory(dist, SHA)
    assert any("unexpected file" in p for p in problems)
    assert any("missing linux-x64" in p for p in problems)
    manifest = produce_unchecked(dist)
    manifest["files"][1]["platform"] = "linux-arm64"
    assert verify(manifest, dist)


def produce_unchecked(dist):
    records, _, _ = rb.inventory(dist, SHA, inspect=False)
    return rb.build_manifest(records, repository=REPO, sha=SHA, version=VERSION, run_id=1, run_attempt=1,
                             event="schedule", ref=rb.TRUSTED_REF, workflow=rb.TRUSTED_WORKFLOW,
                             source_artifacts={}, smoke={}, created=NOW)


def test_mismatched_engine_sha_is_rejected(dist):
    manifest = produce(dist, smoke={**{p: SHA for p in rb.WHEEL_PLATFORMS}, "macos-universal2": OTHER})
    assert any("smoke engine SHA" in b for b in verify(manifest, dist))
    # A wheel whose native module embeds another commit fails inventory and verification.
    make_wheel(dist / NAMES["windows-x64"], commit=OTHER)
    _, problems, _ = rb.inventory(dist, SHA)
    assert any("does not embed engine commit" in p for p in problems)
    manifest = produce_unchecked(dist)
    manifest["files"] = [dict(f, engine_sha=SHA) for f in manifest["files"]]
    manifest["files"][-1]["engine_sha"] = None
    assert any("does not embed engine commit" in b for b in verify(manifest, dist))


@pytest.mark.parametrize("field,value", [
    ("workflow", ".github/workflows/publish.yml"), ("ref", "refs/heads/topic"),
    ("event", "pull_request"), ("repository", "someone/fork")])
def test_untrusted_workflow_identity_is_rejected(dist, field, value):
    manifest = produce(dist, **({field: value} if field != "repository" else {}))
    if field == "repository":
        manifest["repository"] = value
    assert verify(manifest, dist)


def test_expired_bundle_is_rejected(dist):
    manifest = produce(dist, created=NOW - timedelta(days=rb.LIFETIME_DAYS, seconds=1))
    assert any("expired" in b for b in verify(manifest, dist))


def test_other_commit_or_version_is_rejected(dist):
    manifest = produce(dist)
    assert any("not " + OTHER in b for b in verify(manifest, dist, sha=OTHER))
    assert any("not 1.54.1" in b for b in verify(manifest, dist, version="1.54.1"))


def test_versions_must_agree_across_cargo_python_archive_and_tag(dist):
    make_sdist(dist / NAMES["sdist"], cargo_version="1.53.9")
    _, problems, _ = rb.inventory(dist, SHA)
    assert any("sdist Cargo.toml" in p for p in problems)
    make_sdist(dist / NAMES["sdist"])
    _, problems, _ = rb.inventory(dist, SHA, versions={"cargo": VERSION, "pyproject": "1.54.1", "python": VERSION})
    assert any("versions disagree" in p for p in problems)


# ---------------------------------------------------------------------------
# Readiness against a fake GitHub
# ---------------------------------------------------------------------------

def _zip_dir(folder: Path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in sorted(folder.iterdir()):
            archive.write(path, path.name)
    return buffer.getvalue()


class FakeGitHub:
    def __init__(self):
        self.runs: list[dict] = []
        self.artifacts: dict[int, list[dict]] = {}
        self.blobs: dict[int, bytes] = {}

    def add_run(self, run_id, dist=None, *, sha=SHA, attempt=1, path=rb.TRUSTED_WORKFLOW,
                branch="main", event="workflow_dispatch", artifact_id=None, expires=None):
        run = {"id": run_id, "head_sha": sha, "event": event, "path": path, "head_branch": branch,
               "status": "completed", "run_attempt": attempt, "html_url": f"https://example.invalid/runs/{run_id}",
               "repository": {"full_name": REPO}}
        self.runs.append(run)
        if dist is not None:
            blob = _zip_dir(dist)
            artifact = {"id": artifact_id or run_id * 10, "name": f"{rb.BUNDLE_PREFIX}{sha}-attempt-{attempt}",
                        "expired": False, "expires_at": rb._iso(expires or NOW + timedelta(days=6)),
                        "digest": "sha256:" + hashlib.sha256(blob).hexdigest(),
                        "workflow_run": {"id": run_id, "head_sha": sha}}
            self.artifacts.setdefault(run_id, []).append(artifact)
            self.blobs[artifact["id"]] = blob
        return run

    def install(self, monkeypatch):
        def pages(endpoint, key):
            if key == "workflow_runs":
                sha = endpoint.split("head_sha=")[1].split("&")[0]
                return [r for r in self.runs if r["head_sha"] == sha]
            run_id = int(endpoint.split("/runs/")[1].split("/")[0])
            return self.artifacts.get(run_id, [])

        monkeypatch.setattr(rb, "_pages", pages)
        monkeypatch.setattr(rb, "gh_bytes", lambda endpoint: self.blobs[int(endpoint.split("/")[-2])])


def ready(monkeypatch, github, green=lambda repo, run, sha: True, **kwargs):
    github.install(monkeypatch)
    return rb.readiness(REPO, now=NOW, summary_check=green, **{"sha": SHA, **kwargs})


def test_readiness_lists_version_sha_run_expiry_and_downloads(dist, monkeypatch, tmp_path):
    produce(dist, run_id=500)
    github = FakeGitHub()
    github.add_run(500, dist)
    out = tmp_path / "out"
    result = ready(monkeypatch, github, download=out, version=VERSION)
    assert result["blockers"] == []
    assert result["version"] == VERSION and result["sha"] == SHA
    assert result["source_run"].endswith("/500") and result["artifact_id"] == 5000
    assert result["expires_at"] == "2026-12-19T12:00:00Z"  # artifact expiry is earlier than the manifest's
    assert sorted(p.name for p in out.iterdir()) == sorted([*NAMES.values(), rb.MANIFEST])


def test_readiness_rejects_untrusted_runs_and_other_commits(dist, monkeypatch):
    produce(dist, run_id=501)
    github = FakeGitHub()
    github.add_run(501, dist, path=".github/workflows/other.yml")
    assert ready(monkeypatch, github)["blockers"]
    github = FakeGitHub()
    github.add_run(501, dist, branch="feature")
    assert ready(monkeypatch, github)["blockers"]


def test_green_run_for_a_different_commit_is_not_readiness(dist, monkeypatch):
    produce(dist, run_id=502)
    github = FakeGitHub()
    github.add_run(502, dist)  # bundle and run are for SHA
    calls = []
    result = ready(monkeypatch, github, green=lambda repo, run, sha: calls.append(sha) or sha == OTHER)
    assert calls == [SHA] and any("no green full-scope summary" in b for b in result["blockers"])
    # Asking for the other commit finds nothing at all.
    assert ready(monkeypatch, github, sha=OTHER)["blockers"]


def test_bundle_without_green_summary_or_from_failed_run_is_not_ready(dist, monkeypatch):
    produce(dist, run_id=503)
    github = FakeGitHub()
    github.add_run(503, dist)
    result = ready(monkeypatch, github, green=lambda *a: False)
    assert result["blockers"] and result["artifact_id"] is None


def test_expired_artifact_and_tampered_download_are_rejected(dist, monkeypatch):
    produce(dist, run_id=504)
    github = FakeGitHub()
    github.add_run(504, dist, expires=NOW - timedelta(minutes=1))
    assert any("expired" in b for b in ready(monkeypatch, github)["blockers"])
    github = FakeGitHub()
    github.add_run(504, dist)
    blob = bytearray(github.blobs[5040])
    blob[10] ^= 0xFF
    github.blobs[5040] = bytes(blob)
    assert any("digest" in b for b in ready(monkeypatch, github)["blockers"])


def test_conflicting_attempts_are_ambiguous(dist, monkeypatch, tmp_path):
    produce(dist, run_id=505, run_attempt=1)
    second = tmp_path / "attempt2"
    shutil.copytree(dist, second)
    make_wheel(second / NAMES["linux-arm64"])  # rebuilt bytes differ
    (second / NAMES["linux-arm64"]).write_bytes((second / NAMES["linux-arm64"]).read_bytes() + b"")
    with zipfile.ZipFile(second / NAMES["linux-arm64"], "a") as archive:
        archive.writestr("forge3d/extra.txt", "rebuilt")
    (second / rb.MANIFEST).unlink()
    produce(second, run_id=505, run_attempt=2)
    github = FakeGitHub()
    github.add_run(505, dist, attempt=1, artifact_id=1)
    github.artifacts[505].append({**github.artifacts[505][0], "id": 2,
                                  "name": f"{rb.BUNDLE_PREFIX}{SHA}-attempt-2",
                                  "digest": "sha256:" + hashlib.sha256(_zip_dir(second)).hexdigest()})
    github.blobs[2] = _zip_dir(second)
    result = ready(monkeypatch, github)
    assert any("ambiguous" in b for b in result["blockers"])


def test_identical_retry_bundles_resolve_to_the_latest_attempt(dist, monkeypatch):
    produce(dist, run_id=506, run_attempt=1)
    github = FakeGitHub()
    github.add_run(506, dist, attempt=1, artifact_id=1)
    manifest = json.loads((dist / rb.MANIFEST).read_text())
    manifest["run_attempt"] = 2
    (dist / rb.MANIFEST).write_text(json.dumps(manifest))
    blob = _zip_dir(dist)
    github.artifacts[506].append({**github.artifacts[506][0], "id": 2, "name": f"{rb.BUNDLE_PREFIX}{SHA}-attempt-2",
                                  "digest": "sha256:" + hashlib.sha256(blob).hexdigest()})
    github.blobs[2] = blob
    result = ready(monkeypatch, github)
    assert result["blockers"] == [] and result["artifact_id"] == 2 and result["run_attempt"] == 2


# ---------------------------------------------------------------------------
# Destinations
# ---------------------------------------------------------------------------

def test_destinations_resume_only_missing_files_and_stop_on_conflict(dist):
    manifest = produce(dist)
    digests = {f["name"]: f["sha256"] for f in manifest["files"]}
    partial = {"github": {NAMES["sdist"]: digests[NAMES["sdist"]]},
               "pypi": {NAMES["windows-x64"]: digests[NAMES["windows-x64"]]}}
    report = rb.compare_destinations(manifest, partial)
    assert report["conflicts"] == []
    assert NAMES["sdist"] not in report["missing"]["github"] and len(report["missing"]["github"]) == 4
    assert len(report["missing"]["pypi"]) == 4
    conflict = {"github": {}, "pypi": {NAMES["windows-x64"]: "0" * 64}}
    assert rb.compare_destinations(manifest, conflict)["conflicts"]
    unexpected = {"github": {"forge3d-1.54.0-other.whl": "1" * 64}, "pypi": {}}
    assert rb.compare_destinations(manifest, unexpected)["conflicts"]


def test_cli_assemble_produce_verify_round_trip(dist, tmp_path):
    inventory = tmp_path / "inventory.json"
    project = tmp_path / "project"
    (project / "python/forge3d").mkdir(parents=True)
    (project / "Cargo.toml").write_text(f'[package]\nversion = "{VERSION}"\n')
    (project / "pyproject.toml").write_text(f'[project]\nversion = "{VERSION}"\n')
    (project / "python/forge3d/__init__.py").write_text(f'__version__ = "{VERSION}"\n')
    assert rb.main(["assemble", "--dist", str(dist), "--sha", SHA, "--project-root", str(project),
                    "--output", str(inventory)]) == 0
    smoke = tmp_path / "smoke"
    smoke.mkdir()
    for platform in rb.WHEEL_PLATFORMS:
        (smoke / f"smoke-{platform}.json").write_text(json.dumps({"platform": platform, "engine_sha": SHA}))
    sources = tmp_path / "sources.json"
    sources.write_text(json.dumps({p: {"id": 1, "name": p} for p in rb.PLATFORMS}))
    assert rb.main(["produce", "--dist", str(dist), "--inventory", str(inventory), "--smoke-dir", str(smoke),
                    "--source-artifacts", str(sources), "--repository", REPO, "--sha", SHA,
                    "--event", "schedule", "--ref", rb.TRUSTED_REF, "--workflow", rb.TRUSTED_WORKFLOW,
                    "--run-id", "9", "--run-attempt", "1"]) == 0
    assert rb.main(["verify", "--dist", str(dist), "--repository", REPO, "--sha", SHA, "--version", VERSION]) == 0
    # A failed smoke test leaves no engine SHA and therefore no eligible bundle.
    (smoke / "smoke-linux-arm64.json").unlink()
    (dist / rb.MANIFEST).unlink()
    assert rb.main(["produce", "--dist", str(dist), "--inventory", str(inventory), "--smoke-dir", str(smoke),
                    "--source-artifacts", str(sources), "--repository", REPO, "--sha", SHA,
                    "--event", "schedule", "--ref", rb.TRUSTED_REF, "--workflow", rb.TRUSTED_WORKFLOW,
                    "--run-id", "9", "--run-attempt", "1"]) == 1
    assert not (dist / rb.MANIFEST).exists()


def test_source_artifacts_pick_the_newest_live_upload_per_platform(monkeypatch):
    names = list(rb.SOURCE_ARTIFACT_NAMES.values())
    artifacts = [{"id": 10 + i, "name": n, "expired": False, "created_at": "2026-12-13T01:00:00Z"}
                 for i, n in enumerate(names)]
    # A retried Windows build uploaded again; an expired copy never counts.
    artifacts += [{"id": 99, "name": "wheels-windows", "expired": False, "created_at": "2026-12-13T02:00:00Z"},
                  {"id": 98, "name": "wheels-macos", "expired": True, "created_at": "2026-12-13T03:00:00Z"}]
    monkeypatch.setattr(rb, "_pages", lambda endpoint, key: artifacts)
    resolved, problems = rb.source_artifacts(REPO, 7)
    assert problems == []
    assert resolved["windows-x64"]["id"] == 99
    assert resolved["macos-universal2"]["id"] == 10 + names.index("wheels-macos")
    monkeypatch.setattr(rb, "_pages", lambda endpoint, key: [a for a in artifacts if a["name"] != "sdist-candidate"])
    _, problems = rb.source_artifacts(REPO, 7)
    assert problems == ["run 7 has no live sdist-candidate artifact for sdist"]


def _remote(monkeypatch, github, pypi):
    monkeypatch.setattr(rb, "remote_inventory", lambda *args: {"github": dict(github), "pypi": dict(pypi)})


def test_cli_destinations_stage_missing_github_files_and_every_pypi_file(dist, tmp_path, monkeypatch):
    manifest = produce(dist, created=rb._now())
    digests = {f["name"]: f["sha256"] for f in manifest["files"]}
    _remote(monkeypatch, {NAMES["sdist"]: digests[NAMES["sdist"]]}, {})
    output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    upload, pypi = tmp_path / "upload", tmp_path / "pypi"
    assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO,
                    "--upload-dir", str(upload), "--pypi-dir", str(pypi)]) == 0
    assert sorted(p.name for p in upload.iterdir()) == sorted(n for p, n in NAMES.items() if p != "sdist")
    # The manifest itself is never a distribution file.
    assert sorted(p.name for p in pypi.iterdir()) == sorted(NAMES.values())
    assert "github_missing=4\npypi_missing=5\n" in output.read_text()


def test_cli_destinations_stop_before_upload_on_conflict_or_changed_files(dist, tmp_path, monkeypatch):
    manifest = produce(dist, created=rb._now())
    _remote(monkeypatch, {}, {NAMES["linux-x64"]: "0" * 64})
    upload = tmp_path / "upload"
    assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO,
                    "--upload-dir", str(upload)]) == 1
    assert not upload.exists()
    # A byte changed after verification is caught before comparing destinations.
    _remote(monkeypatch, {}, {})
    target = dist / NAMES["sdist"]
    target.write_bytes(target.read_bytes() + b"\x00")
    assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO,
                    "--upload-dir", str(upload)]) == 1
    assert not upload.exists()
    assert manifest["files"]


def test_cli_destinations_require_complete_inventories(dist, monkeypatch):
    manifest = produce(dist, created=rb._now())
    digests = {f["name"]: f["sha256"] for f in manifest["files"]}
    _remote(monkeypatch, digests, {k: v for k, v in digests.items() if k != NAMES["sdist"]})
    assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO, "--require-complete"]) == 1
    _remote(monkeypatch, digests, digests)
    assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO, "--require-complete"]) == 0


def test_cli_destinations_inventory_a_rebuilt_release_by_commit(dist, monkeypatch):
    _remote(monkeypatch, {}, {})
    assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO]) == 1
    assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO, "--sha", SHA]) == 0
    assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO, "--sha", OTHER]) == 1
