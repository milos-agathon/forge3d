"""Prepared release bundle: manifest producer, offline verifier and readiness."""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.error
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


def sources_for(records, attempt=1):
    return {r["platform"]: {"id": 900 + i, "name": rb.SOURCE_ARTIFACT_NAMES[r["platform"]],
                            "digest": "sha256:" + f"{i}" * 64, "run_attempt": attempt, "sha256": r["sha256"]}
            for i, r in enumerate(records)}


def produce(dist, **overrides):
    records, problems, version = rb.inventory(dist, SHA)
    assert problems == [] and version == VERSION
    kwargs = dict(repository=REPO, sha=SHA, version=VERSION, run_id=500, run_attempt=1,
                  event="workflow_dispatch", ref=rb.TRUSTED_REF, workflow=rb.TRUSTED_WORKFLOW,
                  source_artifacts=sources_for(records),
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
                             source_artifacts=sources_for(records), smoke={}, created=NOW)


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


@pytest.mark.parametrize("field,value,reason", [
    ("source_artifact_id", None, "no source artifact ID"), ("source_artifact_id", True, "no source artifact ID"),
    ("source_artifact_id", 901, "same source artifact"), ("source_artifact_name", "wheels-other", "is not"),
    ("source_artifact_digest", None, "no source artifact digest"), ("source_run_attempt", None, "source attempt"),
    ("source_run_attempt", 2, "source attempt"), ("source_sha256", "0" * 64, "differs from the file")])
def test_files_must_name_the_artifact_and_attempt_that_built_them(dist, field, value, reason):
    manifest = produce(dist)
    victim = next(f for f in manifest["files"] if f["source_artifact_id"] != 901)
    victim[field] = value
    assert any(reason in b for b in verify(manifest, dist))


@pytest.mark.parametrize("value", [None, 0, "1"])
def test_manifest_needs_a_run_and_attempt(dist, value):
    for field in ("run_id", "run_attempt"):
        manifest = produce(dist)
        manifest[field] = value
        assert any(f"manifest {field}" in b for b in verify(manifest, dist))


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
            self.keep_sources(run_id, json.loads((dist / rb.MANIFEST).read_text(encoding="utf-8")))
        return run

    def keep_sources(self, run_id, manifest):
        """The assembly job's record, as an honest run would have kept it."""
        record = {f["platform"]: {"id": f["source_artifact_id"], "name": f["source_artifact_name"],
                                  "digest": f["source_artifact_digest"], "run_attempt": f["source_run_attempt"],
                                  "sha256": f["source_sha256"]} for f in manifest["files"]}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(rb.SOURCES_FILE, json.dumps(record))
        artifact = {"id": run_id * 10 + 9, "name": rb.SOURCES_ARTIFACT, "expired": False,
                    "expires_at": rb._iso(NOW + timedelta(days=13)), "workflow_run": {"id": run_id},
                    "digest": "sha256:" + hashlib.sha256(buffer.getvalue()).hexdigest()}
        self.artifacts[run_id].append(artifact)
        self.blobs[artifact["id"]] = buffer.getvalue()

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


def test_altered_attempt_run_or_source_is_rejected_against_github(dist, monkeypatch):
    produce(dist, run_id=507, run_attempt=999)
    github = FakeGitHub()
    github.add_run(507, dist)  # GitHub: one attempt, artifact suffix attempt-1
    blockers = ready(monkeypatch, github)["blockers"]
    assert any("artifact is release-bundle-" in b for b in blockers)
    assert any("has 1" in b for b in blockers)
    manifest = produce(dist, run_id=507)
    source = manifest["files"][0]
    listed = {"id": source["source_artifact_id"], "name": source["source_artifact_name"],
              "digest": source["source_artifact_digest"]}
    for digest, ok in ((listed["digest"], True), ("sha256:" + "f" * 64, False)):
        github = FakeGitHub()
        github.add_run(507, dist)
        github.artifacts[507].append({**listed, "digest": digest})
        assert (ready(monkeypatch, github)["blockers"] == []) is ok


@pytest.mark.parametrize("field,value", [("source_artifact_id", 12345), ("source_run_attempt", 1),
                                         ("source_artifact_digest", "sha256:" + "e" * 64)])
def test_source_claims_must_match_the_assembly_record(dist, monkeypatch, field, value):
    records = rb.inventory(dist, SHA)[0]
    honest = produce(dist, run_id=508, run_attempt=2, source_artifacts=sources_for(records, attempt=2))
    altered = json.loads(json.dumps(honest))
    altered["files"][2][field] = value
    (dist / rb.MANIFEST).write_text(json.dumps(altered), encoding="utf-8")
    assert verify(altered, dist) == []  # plausible on its own; only the record shows it is wrong
    github = FakeGitHub()
    github.add_run(508, dist, attempt=2)
    github.artifacts[508] = github.artifacts[508][:1]
    assert any("no live release-sources record" in b for b in ready(monkeypatch, github)["blockers"])
    github.keep_sources(508, honest)
    assert any("does not match the assembly record" in b for b in ready(monkeypatch, github)["blockers"])


def test_manifest_rows_are_counted_before_they_are_keyed(dist):
    manifest = produce(dist)
    manifest["files"].append({**manifest["files"][0], "source_artifact_id": 77777})
    assert any("6 rows for 5 files" in b for b in verify(manifest, dist))


def test_bundle_without_a_github_digest_is_rejected(dist, monkeypatch):
    produce(dist, run_id=509)
    github = FakeGitHub()
    github.add_run(509, dist)
    github.artifacts[509][0]["digest"] = None
    assert any("no GitHub digest" in b for b in ready(monkeypatch, github)["blockers"])


@pytest.mark.parametrize("command", [["scripts/release_bundle.py"], ["-m", "scripts.release_bundle"]])
def test_readiness_command_runs_as_the_publish_workflow_calls_it(tmp_path, command):
    """The real command in a clean interpreter: an import crash is not a refusal."""
    root = Path(__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "GITHUB_OUTPUT"}} | {"PATH": str(tmp_path)}
    result = subprocess.run([sys.executable, "-B", "-E", "-s", *command, "readiness", "--repository", REPO,
                             "--sha", SHA], cwd=root, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 1 and "Traceback" not in result.stderr, result.stderr
    assert "::error::Not ready: GitHub could not be read" in result.stdout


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


def test_conflicting_runs_are_ambiguous(dist, monkeypatch, tmp_path):
    produce(dist, run_id=505, run_attempt=1)
    second = tmp_path / "attempt2"
    shutil.copytree(dist, second)
    make_wheel(second / NAMES["linux-arm64"])  # rebuilt bytes differ
    (second / NAMES["linux-arm64"]).write_bytes((second / NAMES["linux-arm64"]).read_bytes() + b"")
    with zipfile.ZipFile(second / NAMES["linux-arm64"], "a") as archive:
        archive.writestr("forge3d/extra.txt", "rebuilt")
    (second / rb.MANIFEST).unlink()
    produce(second, run_id=515)
    github = FakeGitHub()
    github.add_run(505, dist)
    github.add_run(515, second)
    result = ready(monkeypatch, github)
    assert any("ambiguous" in b for b in result["blockers"])


def test_identical_retry_bundles_resolve_to_the_latest_attempt(dist, monkeypatch):
    produce(dist, run_id=506, run_attempt=1)
    github = FakeGitHub()
    github.add_run(506, dist, attempt=1, artifact_id=1)["run_attempt"] = 2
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
    sources.write_text(json.dumps(sources_for(rb.inventory(dist, SHA)[0])))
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


@pytest.fixture
def uploads(dist, monkeypatch, tmp_path):
    """Live source artifacts of a run whose second attempt rebuilt Windows."""
    github = FakeGitHub()
    artifacts = []

    def upload(artifact_id, platform, created, path=None, expired=False):
        folder = tmp_path / f"upload-{artifact_id}"
        folder.mkdir()
        shutil.copy2(path or dist / NAMES[platform], folder / NAMES[platform])
        blob = _zip_dir(folder)
        github.blobs[artifact_id] = blob
        artifacts.append({"id": artifact_id, "name": rb.SOURCE_ARTIFACT_NAMES[platform], "expired": expired,
                          "created_at": created, "digest": "sha256:" + hashlib.sha256(blob).hexdigest()})

    for i, platform in enumerate(rb.PLATFORMS):
        upload(10 + i, platform, "2026-12-13T01:00:00Z")
    github.install(monkeypatch)
    monkeypatch.setattr(rb, "_pages", lambda endpoint, key: artifacts)
    starts = {"1": "2026-12-13T00:30:00Z", "2": "2026-12-13T01:30:00Z"}
    monkeypatch.setattr(rb, "gh_json", lambda endpoint: {"run_started_at": starts[endpoint.rsplit("/", 1)[1]]})
    return artifacts, upload


def test_source_artifacts_bind_files_to_the_newest_live_upload_and_attempt(dist, uploads):
    artifacts, upload = uploads
    upload(99, "windows-x64", "2026-12-13T02:00:00Z")
    upload(98, "macos-universal2", "2026-12-13T03:00:00Z", expired=True)
    resolved, problems = rb.source_artifacts(REPO, 7, 2, dist)
    assert problems == []
    assert (resolved["windows-x64"]["id"], resolved["windows-x64"]["run_attempt"]) == (99, 2)
    assert (resolved["macos-universal2"]["id"], resolved["macos-universal2"]["run_attempt"]) == (13, 1)
    manifest = produce(dist, run_attempt=2, source_artifacts=resolved)
    assert verify(manifest, dist) == []
    artifacts[:] = [a for a in artifacts if a["name"] != "sdist-candidate"]
    assert rb.source_artifacts(REPO, 7, 2, dist)[1] == ["run 7 has no live sdist-candidate artifact for sdist"]


def test_source_artifact_with_other_bytes_or_digest_is_rejected(dist, uploads, tmp_path):
    artifacts, upload = uploads
    rebuilt = tmp_path / "rebuilt.whl"
    shutil.copy2(dist / NAMES["windows-x64"], rebuilt)
    with zipfile.ZipFile(rebuilt, "a") as archive:
        archive.writestr("forge3d/extra.txt", "rebuilt after assembly")
    upload(99, "windows-x64", "2026-12-13T02:00:00Z", path=rebuilt)
    resolved, problems = rb.source_artifacts(REPO, 7, 2, dist)
    assert "windows-x64" not in resolved and "is not the file in wheels-windows artifact 99" in problems[0]
    artifacts[-1]["digest"] = "sha256:" + "0" * 64
    assert "does not match GitHub digest" in rb.source_artifacts(REPO, 7, 2, dist)[1][0]
    artifacts[-1]["digest"] = None
    assert "no digest or producing attempt" in rb.source_artifacts(REPO, 7, 2, dist)[1][0]


def test_only_a_missing_release_is_an_empty_inventory(monkeypatch):
    def pypi(code):
        def opener(*args, **kwargs):
            raise urllib.error.HTTPError("u", code, "x", None, None)
        monkeypatch.setattr(rb.urllib.request, "urlopen", opener)

    def github(stderr):
        def fail(endpoint):
            raise subprocess.CalledProcessError(1, "gh", stderr=stderr)
        monkeypatch.setattr(rb, "gh_json", fail)

    pypi(404)
    github("gh: Not Found (HTTP 404)")
    assert rb.remote_inventory(REPO, "v1", "forge3d", "1") == {"github": {}, "pypi": {}}
    for stderr in ("gh: Bad credentials (HTTP 401)", "gh: Server Error (HTTP 502)", "dial tcp: no such host"):
        github(stderr)
        with pytest.raises(rb.LookupFailed):
            rb.remote_inventory(REPO, "v1", "forge3d", "1")
    github("gh: Not Found (HTTP 404)")
    pypi(503)
    with pytest.raises(rb.LookupFailed, match="503"):
        rb.remote_inventory(REPO, "v1", "forge3d", "1")


def _remote(monkeypatch, github, pypi):
    monkeypatch.setattr(rb, "remote_inventory", lambda *args: {"github": dict(github), "pypi": dict(pypi)})


def test_cli_destinations_stage_only_what_each_destination_lacks(dist, tmp_path, monkeypatch):
    manifest = produce(dist, created=rb._now())
    digests = {f["name"]: f["sha256"] for f in manifest["files"]}
    _remote(monkeypatch, {NAMES["sdist"]: digests[NAMES["sdist"]]}, {})
    output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    upload, pypi = tmp_path / "upload", tmp_path / "pypi"
    assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO, "--mode", "prepared",
                    "--upload-dir", str(upload), "--pypi-dir", str(pypi)]) == 0
    assert sorted(p.name for p in upload.iterdir()) == sorted(n for p, n in NAMES.items() if p != "sdist")
    # The manifest itself is never a distribution file.
    assert sorted(p.name for p in pypi.iterdir()) == sorted(NAMES.values())
    assert "github_missing=4\npypi_missing=5\n" in output.read_text()
    # One file missing from each: exactly that file is staged, and nothing when complete.
    partial = {k: v for k, v in digests.items() if k != NAMES["linux-x64"]}
    for inventory, expected in ((partial, [NAMES["linux-x64"]]), (digests, [])):
        _remote(monkeypatch, inventory, inventory)
        folders = [tmp_path / f"{kind}-{len(expected)}" for kind in ("github", "pypi")]
        assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO, "--mode", "prepared",
                        "--upload-dir", str(folders[0]), "--pypi-dir", str(folders[1])]) == 0
        assert [[p.name for p in folder.iterdir()] for folder in folders] == [expected, expected]
    assert output.read_text().count("pypi_missing=0") == 1


def test_cli_destinations_stop_before_upload_on_conflict_or_changed_files(dist, tmp_path, monkeypatch):
    manifest = produce(dist, created=rb._now())
    _remote(monkeypatch, {}, {NAMES["linux-x64"]: "0" * 64})
    upload = tmp_path / "upload"
    assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO, "--mode", "prepared",
                    "--upload-dir", str(upload)]) == 1
    assert not upload.exists()
    # A byte changed after verification is caught before comparing destinations.
    _remote(monkeypatch, {}, {})
    target = dist / NAMES["sdist"]
    target.write_bytes(target.read_bytes() + b"\x00")
    assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO, "--mode", "prepared",
                    "--upload-dir", str(upload)]) == 1
    assert not upload.exists()
    assert manifest["files"]


def test_cli_destinations_require_complete_inventories(dist, monkeypatch):
    manifest = produce(dist, created=rb._now())
    digests = {f["name"]: f["sha256"] for f in manifest["files"]}
    _remote(monkeypatch, digests, {k: v for k, v in digests.items() if k != NAMES["sdist"]})
    assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO, "--mode", "prepared", "--require-complete"]) == 1
    _remote(monkeypatch, digests, digests)
    assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO, "--mode", "prepared", "--require-complete"]) == 0


def test_cli_destinations_inventory_a_rebuilt_release_by_commit(dist, monkeypatch):
    _remote(monkeypatch, {}, {})
    rebuild = ["destinations", "--dist", str(dist), "--repository", REPO, "--mode", "rebuild"]
    assert rb.main(rebuild) == 1
    assert rb.main([*rebuild, "--sha", SHA]) == 0
    assert rb.main([*rebuild, "--sha", OTHER]) == 1


def test_destinations_require_the_mode_to_be_stated(dist):
    with pytest.raises(SystemExit):
        rb.main(["destinations", "--dist", str(dist), "--repository", REPO, "--sha", SHA])


def test_a_lost_manifest_never_passes_as_a_rebuild(dist, monkeypatch):
    """A prepared bundle without its manifest is blocked, not inventoried by commit."""
    _remote(monkeypatch, {}, {})
    manifest = produce(dist, created=rb._now())
    assert rb.destination_files(dist, SHA, REPO, mode="prepared")[1] == []
    (dist / rb.MANIFEST).unlink()
    _, problems = rb.destination_files(dist, SHA, REPO, mode="prepared")
    assert problems and "no release-manifest.json" in problems[0]
    assert rb.main(["destinations", "--dist", str(dist), "--repository", REPO, "--mode", "prepared",
                    "--sha", SHA]) == 1
    # Explicit recovery inventories the same bare files by commit...
    assert rb.destination_files(dist, SHA, REPO, mode="rebuild")[1] == []
    # ...but never a directory that still carries a prepared manifest.
    (dist / rb.MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    _, problems = rb.destination_files(dist, SHA, REPO, mode="rebuild")
    assert problems and "must not mix in a bundle" in problems[0]
    assert rb.destination_files(dist, SHA, REPO, mode="other")[1] == ["unknown destination mode 'other'"]


def _rename_windows_wheel(dist, version):
    renamed = dist / NAMES["windows-x64"].replace(VERSION, version)
    (dist / NAMES["windows-x64"]).rename(renamed)
    return renamed


def test_a_wheel_filename_must_name_the_metadata_version(dist):
    renamed = _rename_windows_wheel(dist, "1.55.0")
    _, problems, version = rb.inventory(dist, SHA)
    assert f"{renamed.name} names version 1.55.0, its metadata declares {VERSION}" in problems
    assert any("versions disagree" in p for p in problems) and version is None
    # Without inspecting archives, the filenames alone still disagree.
    _, problems, _ = rb.inventory(dist, SHA, inspect=False)
    assert any("versions disagree" in p for p in problems)


def test_a_manifest_row_must_name_the_manifest_version(dist):
    manifest = produce(dist)
    renamed = _rename_windows_wheel(dist, "1.55.0")
    row = next(f for f in manifest["files"] if f["platform"] == "windows-x64")
    row["name"] = renamed.name
    blockers = verify(manifest, dist, sha=SHA, version=VERSION)
    assert f"{renamed.name} names version 1.55.0, the manifest declares {VERSION}" in blockers


def test_filename_versions():
    assert rb.filename_version(NAMES["sdist"]) == VERSION
    assert {rb.filename_version(NAMES[p]) for p in rb.WHEEL_PLATFORMS} == {VERSION}
    assert rb.filename_version("forge3d-1.54.0-win_amd64.whl") is None  # too few wheel fields
    assert rb.filename_version("forge3d.zip") is None
