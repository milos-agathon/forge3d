"""Produce and verify the prepared Forge3D release bundle.

A prepared release candidate is a protected ``main`` full-acceptance run of
``ci.yml`` whose Full Acceptance Summary passed, whose four installation smoke
tests passed and whose ``Release Bundle Ready`` job uploaded one artifact:

    release-bundle-<sha>-attempt-<n>/
        release-manifest.json
        forge3d-<v>-...-win_amd64.whl          (windows-x64)
        forge3d-<v>-...-manylinux_*_x86_64.whl (linux-x64)
        forge3d-<v>-...-manylinux_*_aarch64.whl (linux-arm64)
        forge3d-<v>-...-macosx_*_universal2.whl (macos-universal2)
        forge3d-<v>.tar.gz                     (sdist)

The manifest binds repository, workflow identity, run and attempt, origin ref,
commit, version, tag, source artifact IDs, names, sizes and SHA-256 values, and
the engine commit each smoke test observed. A tag alone never establishes
readiness: :func:`readiness` re-derives everything from GitHub (artifact owner
run, run workflow path/event/branch, artifact digest, the run's green full
summary via ``scripts/require_full_ci.py``) and from the downloaded bytes.

Subcommands:

* ``assemble`` (CI): check a dist directory holds exactly the five release
  files with agreeing versions and embedded commit; write the inventory.
* ``sources`` (CI, with ``assemble``): bind every assembled file to the immutable
  artifact, digest and run attempt that built it, by comparing bytes. GitHub drops
  an expired artifact from the run, and these live one day, so this cannot wait
  for full acceptance.
* ``produce`` (CI): write ``release-manifest.json`` for an assembled dist.
* ``verify`` (offline): verify a downloaded bundle directory against a manifest.
* ``readiness`` (operator/CI): find, download and verify the bundle for a version
  or commit; prints version, SHA, source run, expiry and any blockers.
* ``destinations`` (publish): compare the bundle with what GitHub and PyPI
  already hold; stop on any conflicting digest and list only missing files.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from email.parser import Parser
from pathlib import Path
from typing import Any, Callable

# ``python scripts/release_bundle.py`` puts scripts/ on the path, not its parent.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SCHEMA = "forge3d-release-bundle/1"
MANIFEST = "release-manifest.json"
TRUSTED_WORKFLOW = ".github/workflows/ci.yml"
TRUSTED_REF = "refs/heads/main"
TRUSTED_EVENTS = frozenset({"schedule", "workflow_dispatch"})
BUNDLE_PREFIX = "release-bundle-"
LIFETIME_DAYS = 7
PLATFORMS = ("windows-x64", "linux-x64", "linux-arm64", "macos-universal2", "sdist")
WHEEL_PLATFORMS = PLATFORMS[:4]
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
VERSION_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
API_PAGE_SIZE = 25
# Artifact names the protected full run gives each release file's source build.
SOURCE_ARTIFACT_NAMES = {
    "windows-x64": "wheels-windows",
    "linux-x64": "wheels-linux",
    "linux-arm64": "wheels-linux-arm",
    "macos-universal2": "wheels-macos",
    "sdist": "sdist-candidate",
}


# The assembly job's record of those artifacts, kept longer than the bundle.
SOURCES_ARTIFACT = "release-sources"
SOURCES_FILE = "sources.json"


class LookupFailed(RuntimeError):
    """A destination could not be read, which is not the same as holding no files."""


# ---------------------------------------------------------------------------
# File inspection
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify(name: str) -> str | None:
    if not name.startswith("forge3d-"):
        return None
    if name.endswith(".tar.gz"):
        return "sdist"
    if not name.endswith(".whl"):
        return None
    tags = name[:-4].split("-")[-1]
    if tags.endswith("win_amd64"):
        return "windows-x64"
    if "manylinux" in tags and tags.endswith("x86_64"):
        return "linux-x64"
    if "manylinux" in tags and tags.endswith("aarch64"):
        return "linux-arm64"
    if "macosx" in tags and tags.endswith("universal2"):
        return "macos-universal2"
    return None


def filename_version(name: str) -> str | None:
    """The version a release filename declares (``forge3d-<version>-...``)."""
    if name.endswith(".tar.gz"):
        return name[len("forge3d-"):-len(".tar.gz")] or None
    if name.endswith(".whl"):
        parts = name[:-len(".whl")].split("-")
        return parts[1] if len(parts) >= 5 else None
    return None


def wheel_facts(path: Path, sha: str | None = None) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        meta_name = next(n for n in archive.namelist()
                         if n.endswith(".dist-info/METADATA") and n.count("/") == 1)
        meta = Parser().parsestr(archive.read(meta_name).decode("utf-8"))
        natives = [n for n in archive.namelist() if n.startswith("forge3d/_forge3d")
                   and n.endswith((".pyd", ".so"))]
        embedded = None
        if sha and natives:
            embedded = any(sha.encode() in archive.read(n) for n in natives)
    return {"name": meta["Name"], "version": meta["Version"], "native": natives,
            "embeds_commit": embedded}


def sdist_facts(path: Path) -> dict[str, Any]:
    with tarfile.open(path, "r:gz") as archive:
        members = {m.name: m for m in archive.getmembers()}
        root = path.name[: -len(".tar.gz")]
        pkg_info = archive.extractfile(members[f"{root}/PKG-INFO"]).read().decode("utf-8")
        cargo = archive.extractfile(members[f"{root}/Cargo.toml"]).read().decode("utf-8")
    meta = Parser().parsestr(pkg_info)
    cargo_version = re.search(r'(?m)^version\s*=\s*"([^"]+)"', cargo)
    return {"name": meta["Name"], "version": meta["Version"],
            "cargo_version": cargo_version.group(1) if cargo_version else None}


def project_versions(root: Path) -> dict[str, str | None]:
    def first(path: Path, pattern: str) -> str | None:
        match = re.search(pattern, path.read_text(encoding="utf-8")) if path.exists() else None
        return match.group(1) if match else None

    return {
        "cargo": first(root / "Cargo.toml", r'(?m)^version\s*=\s*"([^"]+)"'),
        "pyproject": first(root / "pyproject.toml", r'(?m)^version\s*=\s*"([^"]+)"'),
        "python": first(root / "python/forge3d/__init__.py", r'(?m)^__version__\s*=\s*"([^"]+)"'),
    }


def inventory(dist: Path, sha: str, *, versions: dict[str, str | None] | None = None,
              inspect: bool = True) -> tuple[list[dict[str, Any]], list[str], str | None]:
    """Return (file records, problems, version) for a dist directory."""
    problems: list[str] = []
    files = sorted(p for p in dist.iterdir() if p.is_file() and p.name != MANIFEST)
    records: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    found_versions: set[str] = set()
    for path in files:
        platform = classify(path.name)
        if platform is None:
            problems.append(f"unexpected file {path.name}")
            continue
        if platform in seen:
            problems.append(f"two {platform} files: {seen[platform]} and {path.name}")
            continue
        seen[platform] = path.name
        named = filename_version(path.name)
        if named is None:
            problems.append(f"{path.name} does not name a version")
        else:
            # Installers and indexes read the filename; it must agree with the metadata.
            found_versions.add(named)
        record = {"name": path.name, "platform": platform, "size": path.stat().st_size,
                  "sha256": sha256_file(path)}
        if inspect:
            try:
                facts = sdist_facts(path) if platform == "sdist" else wheel_facts(path, sha)
            except (KeyError, StopIteration, OSError, zipfile.BadZipFile, tarfile.TarError) as exc:
                problems.append(f"{path.name} is unreadable: {type(exc).__name__}")
                continue
            if facts["name"] != "forge3d":
                problems.append(f"{path.name} declares distribution {facts['name']!r}")
            found_versions.add(facts["version"])
            if named is not None and named != facts["version"]:
                problems.append(f"{path.name} names version {named}, its metadata declares {facts['version']}")
            if platform == "sdist" and facts.get("cargo_version") != facts["version"]:
                problems.append(f"sdist Cargo.toml {facts.get('cargo_version')} != PKG-INFO {facts['version']}")
            if platform != "sdist" and not facts["embeds_commit"]:
                problems.append(f"{path.name} does not embed engine commit {sha}")
        records.append(record)
    for platform in PLATFORMS:
        if platform not in seen:
            problems.append(f"missing {platform} file")
    for label, value in (versions or {}).items():
        if value is not None:
            found_versions.add(value)
    version = None
    if len(found_versions) > 1:
        problems.append(f"versions disagree: {sorted(found_versions)} ({versions})")
    elif found_versions:
        version = found_versions.pop()
        if not VERSION_RE.match(version):
            problems.append(f"version {version} is not MAJOR.MINOR.PATCH")
    return records, problems, version


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def _now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _iso(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def build_manifest(records: list[dict[str, Any]], *, repository: str, sha: str, version: str,
                   run_id: int, run_attempt: int, event: str, ref: str, workflow: str,
                   source_artifacts: dict[str, dict[str, Any]], smoke: dict[str, str],
                   created: datetime | None = None) -> dict[str, Any]:
    created = created or _now()
    files = []
    for record in records:
        source = source_artifacts.get(record["platform"], {})
        files.append({**record, "source_artifact_id": source.get("id"),
                      "source_artifact_name": source.get("name"),
                      "source_artifact_digest": source.get("digest"),
                      "source_run_attempt": source.get("run_attempt"),
                      "source_sha256": source.get("sha256"),
                      "engine_sha": smoke.get(record["platform"]) if record["platform"] != "sdist" else None})
    return {
        "schema": SCHEMA, "repository": repository, "workflow": workflow, "ref": ref,
        "event": event, "run_id": int(run_id), "run_attempt": int(run_attempt),
        "commit": sha, "version": version, "tag": f"v{version}",
        "created_at": _iso(created), "expires_at": _iso(created + timedelta(days=LIFETIME_DAYS)),
        "files": sorted(files, key=lambda item: PLATFORMS.index(item["platform"])),
    }


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def source_blockers(manifest: dict[str, Any]) -> list[str]:
    """Every file must name the artifact and attempt that built exactly its bytes."""
    blockers = []
    attempt = manifest.get("run_attempt")
    for field in ("run_id", "run_attempt"):
        if not _positive_int(manifest.get(field)):
            blockers.append(f"manifest {field} {manifest.get(field)!r} is not a positive integer")
    owners: dict[int, str] = {}
    for entry in manifest.get("files", []):
        name, source = entry["name"], entry.get("source_artifact_id")
        if not _positive_int(source):
            blockers.append(f"{name} has no source artifact ID")
        elif source in owners:
            blockers.append(f"{name} and {owners[source]} name the same source artifact {source}")
        else:
            owners[source] = name
        expected = SOURCE_ARTIFACT_NAMES.get(entry.get("platform"))
        if entry.get("source_artifact_name") != expected:
            blockers.append(f"{name} source artifact {entry.get('source_artifact_name')!r} is not {expected!r}")
        if not DIGEST_RE.match(str(entry.get("source_artifact_digest"))):
            blockers.append(f"{name} has no source artifact digest")
        built = entry.get("source_run_attempt")
        if not _positive_int(built) or (_positive_int(attempt) and built > attempt):
            blockers.append(f"{name} source attempt {built!r} is not an attempt up to {attempt}")
        if entry.get("source_sha256") != entry.get("sha256"):
            blockers.append(f"{name} differs from the file in its source artifact")
    return blockers


def verify_manifest(manifest: dict[str, Any], dist: Path, *, repository: str,
                    sha: str | None = None, version: str | None = None,
                    now: datetime | None = None, inspect: bool = True) -> list[str]:
    """Offline checks of a downloaded bundle. Returns blockers (empty when eligible)."""
    blockers: list[str] = []
    now = now or _now()
    if manifest.get("schema") != SCHEMA:
        return [f"unknown manifest schema {manifest.get('schema')!r}"]
    commit = manifest.get("commit", "")
    if not SHA_RE.match(commit):
        blockers.append("manifest commit is not a full SHA")
    if sha and commit != sha:
        blockers.append(f"bundle is for commit {commit}, not {sha}")
    if version and manifest.get("version") != version:
        blockers.append(f"bundle is for version {manifest.get('version')}, not {version}")
    if manifest.get("tag") != f"v{manifest.get('version')}":
        blockers.append("manifest tag does not match its version")
    if manifest.get("repository") != repository:
        blockers.append(f"bundle comes from {manifest.get('repository')}, not {repository}")
    if manifest.get("workflow") != TRUSTED_WORKFLOW or manifest.get("ref") != TRUSTED_REF:
        blockers.append(f"untrusted workflow {manifest.get('workflow')}@{manifest.get('ref')}")
    if manifest.get("event") not in TRUSTED_EVENTS:
        blockers.append(f"untrusted event {manifest.get('event')}")
    try:
        if now >= _parse(manifest["expires_at"]):
            blockers.append(f"bundle expired at {manifest['expires_at']}")
    except (KeyError, ValueError):
        blockers.append("manifest has no valid expiry")
    # Count rows before keying them by name: a repeated row must not disappear.
    rows = manifest.get("files", [])
    expected = {f["name"]: f for f in rows}
    if len(rows) != len(PLATFORMS) or len(expected) != len(rows):
        blockers.append(f"manifest has {len(rows)} rows for {len(expected)} files, not {len(PLATFORMS)} distinct files")
    platforms = sorted(str(f.get("platform")) for f in rows)
    if platforms != sorted(PLATFORMS):
        blockers.append(f"manifest platforms {platforms} != {sorted(PLATFORMS)}")
    for entry in expected.values():
        if classify(entry["name"]) != entry.get("platform"):
            blockers.append(f"{entry['name']} is not a {entry.get('platform')} file")
        if filename_version(entry["name"]) != manifest.get("version"):
            blockers.append(f"{entry['name']} names version {filename_version(entry['name'])}, "
                            f"the manifest declares {manifest.get('version')}")
        if entry.get("platform") in WHEEL_PLATFORMS and entry.get("engine_sha") != commit:
            blockers.append(f"{entry['name']} smoke engine SHA {entry.get('engine_sha')} != {commit}")
    blockers += source_blockers(manifest)
    present = {p.name: p for p in dist.iterdir() if p.is_file() and p.name != MANIFEST}
    for name in sorted(set(present) - set(expected)):
        blockers.append(f"extra file {name}")
    for name in sorted(set(expected) - set(present)):
        blockers.append(f"missing file {name}")
    for name in sorted(set(expected) & set(present)):
        entry, path = expected[name], present[name]
        if path.stat().st_size != entry.get("size") or sha256_file(path) != entry.get("sha256"):
            blockers.append(f"{name} differs from the manifest (size or SHA-256)")
    if not blockers and inspect:
        _, problems, found = inventory(dist, commit)
        blockers += problems
        if found != manifest.get("version"):
            blockers.append(f"file metadata version {found} != manifest {manifest.get('version')}")
    return blockers


# ---------------------------------------------------------------------------
# GitHub
# ---------------------------------------------------------------------------

def gh_json(endpoint: str, *, paginate: bool = False) -> Any:
    command = ["gh", "api", endpoint] + (["--paginate", "--slurp"] if paginate else [])
    result = subprocess.run(command, text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


def gh_bytes(endpoint: str) -> bytes:
    return subprocess.run(["gh", "api", endpoint], capture_output=True, check=True).stdout


def _pages(endpoint: str, key: str) -> list[dict[str, Any]]:
    return [item for page in gh_json(endpoint, paginate=True) for item in page[key]]


def candidate_runs(repository: str, sha: str) -> list[dict[str, Any]]:
    from urllib.parse import urlencode

    query = urlencode({"head_sha": sha, "status": "completed", "per_page": API_PAGE_SIZE})
    return _pages(f"repos/{repository}/actions/workflows/ci.yml/runs?{query}", "workflow_runs")


def bundle_shas_on_main(repository: str, pages: int = 2) -> list[str]:
    """Commits with a release bundle among the latest completed protected-main ci.yml runs."""
    shas: list[str] = []
    for page in range(1, pages + 1):
        runs = gh_json(f"repos/{repository}/actions/workflows/ci.yml/runs?branch=main&status=completed"
                       f"&per_page={API_PAGE_SIZE}&page={page}")["workflow_runs"]
        for run in runs:
            if run.get("event") not in TRUSTED_EVENTS or run["head_sha"] in shas:
                continue
            artifacts = _pages(f"repos/{repository}/actions/runs/{run['id']}/artifacts"
                               f"?per_page={API_PAGE_SIZE}", "artifacts")
            if any(a.get("name", "").startswith(f"{BUNDLE_PREFIX}{run['head_sha']}-") for a in artifacts):
                shas.append(run["head_sha"])
    return shas


def run_identity_blockers(run: dict[str, Any], repository: str, sha: str) -> list[str]:
    blockers = []
    if run.get("path") != TRUSTED_WORKFLOW:
        blockers.append(f"run {run.get('id')} is workflow {run.get('path')}")
    if run.get("event") not in TRUSTED_EVENTS:
        blockers.append(f"run {run.get('id')} event {run.get('event')} is not trusted")
    if run.get("head_branch") != "main":
        blockers.append(f"run {run.get('id')} ran on {run.get('head_branch')}, not main")
    if run.get("head_sha") != sha:
        blockers.append(f"run {run.get('id')} is for commit {run.get('head_sha')}")
    if (run.get("repository") or {}).get("full_name") not in (None, repository):
        blockers.append(f"run {run.get('id')} belongs to another repository")
    return blockers


def artifact_identity_blockers(artifact: dict[str, Any], run: dict[str, Any], sha: str,
                               now: datetime) -> list[str]:
    blockers = []
    origin = artifact.get("workflow_run") or {}
    if origin.get("id") != run.get("id"):
        blockers.append(f"artifact {artifact.get('id')} was not produced by run {run.get('id')}")
    if origin.get("head_sha") not in (None, sha):
        blockers.append(f"artifact {artifact.get('id')} is for commit {origin.get('head_sha')}")
    if artifact.get("expired"):
        blockers.append(f"artifact {artifact.get('id')} has expired")
    expires = artifact.get("expires_at")
    if expires and now >= _parse(expires):
        blockers.append(f"artifact {artifact.get('id')} expired at {expires}")
    return blockers


def bundle_origin_blockers(manifest: dict[str, Any], run: dict[str, Any], artifact: dict[str, Any],
                           artifacts: list[dict[str, Any]]) -> list[str]:
    """Bind a verified manifest to the run, attempt and artifact GitHub reports."""
    blockers = []
    attempt = manifest["run_attempt"]
    if manifest["run_id"] != run["id"]:
        blockers.append(f"manifest names run {manifest['run_id']}, artifact came from {run['id']}")
    if artifact["name"] != f"{BUNDLE_PREFIX}{manifest['commit']}-attempt-{attempt}":
        blockers.append(f"manifest names attempt {attempt}, artifact is {artifact['name']}")
    if attempt > run.get("run_attempt", 0):
        blockers.append(f"manifest names attempt {attempt}, run {run['id']} has {run.get('run_attempt')}")
    # Source artifacts expire long before the bundle and GitHub then stops listing
    # them, so retained_source_blockers checks the assembly record. Any source
    # still listed must agree as well.
    listed = {item["id"]: item for item in artifacts}
    for entry in manifest["files"]:
        source = listed.get(entry["source_artifact_id"])
        if source and (source.get("name"), source.get("digest")) != (
                entry["source_artifact_name"], entry["source_artifact_digest"]):
            blockers.append(f"{entry['name']} source artifact {source['id']} does not match GitHub")
    return blockers


def retained_source_blockers(repository: str, manifest: dict[str, Any], run: dict[str, Any],
                             artifacts: list[dict[str, Any]], scratch: Path, now: datetime) -> list[str]:
    """Match every source claim to the record the assembly job kept in the same run."""
    kept = [a for a in artifacts if a.get("name") == SOURCES_ARTIFACT and not a.get("expired")]
    if not kept:
        return [f"run {run['id']} has no live {SOURCES_ARTIFACT} record"]
    record = max(kept, key=lambda a: a["id"])
    problems = artifact_identity_blockers(record, run, manifest["commit"], now)
    problems = problems or download_artifact(repository, record, scratch)
    if problems:
        return problems
    sources = json.loads((scratch / SOURCES_FILE).read_text(encoding="utf-8"))
    blockers = []
    for entry in manifest["files"]:
        claimed = {"id": entry["source_artifact_id"], "name": entry["source_artifact_name"],
                   "digest": entry["source_artifact_digest"], "run_attempt": entry["source_run_attempt"],
                   "sha256": entry["source_sha256"]}
        if claimed != sources.get(entry["platform"]):
            blockers.append(f"{entry['name']} source does not match the assembly record")
    return blockers


def download_artifact(repository: str, artifact: dict[str, Any], destination: Path) -> list[str]:
    """Download an artifact zip, check GitHub's digest, extract. Returns blockers."""
    data = gh_bytes(f"repos/{repository}/actions/artifacts/{artifact['id']}/zip")
    digest = artifact.get("digest")
    if not digest:
        return [f"artifact {artifact['id']} has no GitHub digest to verify"]
    if digest != f"sha256:{hashlib.sha256(data).hexdigest()}":
        return [f"artifact {artifact['id']} download does not match GitHub digest {digest}"]
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.infolist():
            name = Path(member.filename)
            if name.is_absolute() or ".." in name.parts or len(name.parts) != 1:
                return [f"artifact {artifact['id']} contains unexpected path {member.filename}"]
        archive.extractall(destination)
    return []


def readiness(repository: str, *, version: str | None = None, sha: str | None = None,
              download: Path | None = None, now: datetime | None = None,
              summary_check: Callable[[str, dict, str], bool] | None = None) -> dict[str, Any]:
    """Locate, download and verify the prepared bundle. Never raises for missing evidence."""
    now = now or _now()
    result: dict[str, Any] = {"version": version, "sha": sha, "source_run": None,
                              "run_attempt": None, "artifact_id": None, "expires_at": None,
                              "blockers": []}
    if summary_check is None:
        from scripts.require_full_ci import run_has_green_full_summary as summary_check
    if sha is None:
        if not version:
            result["blockers"].append("give a version or a commit")
            return result
        shas = bundle_shas_on_main(repository)
        results = [readiness(repository, version=version, sha=candidate, now=now,
                             summary_check=summary_check) for candidate in shas]
        ready = [item for item in results if not item["blockers"]]
        if len(ready) > 1:
            result["blockers"].append(
                f"ambiguous: version {version} is prepared on several commits: "
                + ", ".join(item["sha"] for item in ready))
            return result
        if not ready:
            result["blockers"].append(f"no prepared bundle for version {version} on recent protected main runs")
            result["blockers"] += [f"{item['sha']}: {b}" for item in results for b in item["blockers"]][:20]
            return result
        return readiness(repository, version=version, sha=ready[0]["sha"], download=download,
                         now=now, summary_check=summary_check)
    eligible: list[tuple[dict, dict, dict, Path]] = []
    rejected: list[str] = []
    scratch = Path(tempfile.mkdtemp(prefix="release-bundle-"))
    try:
        for run in candidate_runs(repository, sha):
            problems = run_identity_blockers(run, repository, sha)
            if problems:
                rejected += problems
                continue
            artifacts = _pages(f"repos/{repository}/actions/runs/{run['id']}/artifacts?per_page={API_PAGE_SIZE}",
                               "artifacts")
            bundles = [a for a in artifacts if a.get("name", "").startswith(f"{BUNDLE_PREFIX}{sha}-")]
            if not bundles:
                continue
            if not summary_check(repository, run, sha):
                rejected.append(f"run {run['id']} has no green full-scope summary")
                continue
            for artifact in bundles:
                problems = artifact_identity_blockers(artifact, run, sha, now)
                target = scratch / str(artifact["id"])
                if not problems:
                    problems = download_artifact(repository, artifact, target)
                if not problems:
                    manifest = json.loads((target / MANIFEST).read_text(encoding="utf-8"))
                    problems = verify_manifest(manifest, target, repository=repository, sha=sha,
                                               version=version, now=now)
                    problems = problems or bundle_origin_blockers(manifest, run, artifact, artifacts)
                    problems = problems or retained_source_blockers(
                        repository, manifest, run, artifacts, scratch / f"sources-{artifact['id']}", now)
                if problems:
                    rejected += [f"artifact {artifact['id']}: {p}" for p in problems]
                else:
                    eligible.append((run, artifact, manifest, target))
        if not eligible:
            result["blockers"] = rejected or [f"no prepared release bundle for {sha}"]
            return result
        digests = {tuple(sorted((f["name"], f["sha256"]) for f in m["files"])) for _, _, m, _ in eligible}
        if len(digests) > 1:
            result["blockers"] = [
                "ambiguous: several eligible bundles with different files: "
                + ", ".join(f"run {r['id']} attempt {m['run_attempt']} artifact {a['id']}"
                            for r, a, m, _ in eligible)]
            return result
        run, artifact, manifest, target = max(eligible, key=lambda item: item[2]["run_attempt"])
        result.update(version=manifest["version"], sha=sha, source_run=run.get("html_url", run["id"]),
                      run_attempt=manifest["run_attempt"], artifact_id=artifact["id"],
                      created_at=manifest["created_at"],
                      expires_at=min(manifest["expires_at"], artifact.get("expires_at") or manifest["expires_at"]),
                      files=[{k: f[k] for k in ("name", "platform", "size", "sha256")} for f in manifest["files"]])
        if download:
            download.mkdir(parents=True, exist_ok=True)
            for path in target.iterdir():
                shutil.copy2(path, download / path.name)
        return result
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def attempt_starts(repository: str, run_id: int, run_attempt: int) -> list[datetime]:
    """Start time of each attempt of a run, first attempt first."""
    return [_parse(gh_json(f"repos/{repository}/actions/runs/{run_id}/attempts/{n}")["run_started_at"])
            for n in range(1, run_attempt + 1)]


def source_artifacts(repository: str, run_id: int, run_attempt: int,
                     dist: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Bind each assembled file to the immutable artifact of this run that built it.

    A retried build job uploads a new artifact under the same name and the
    download step takes the newest, so the newest unexpired one must hold
    exactly the assembled bytes. Anything else is ambiguous and stops.
    """
    files = {classify(p.name): p for p in dist.iterdir() if p.is_file()}
    starts = attempt_starts(repository, run_id, run_attempt)
    artifacts = _pages(f"repos/{repository}/actions/runs/{run_id}/artifacts?per_page={API_PAGE_SIZE}",
                       "artifacts")
    resolved: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    for platform, name in SOURCE_ARTIFACT_NAMES.items():
        matches = [a for a in artifacts if a.get("name") == name and not a.get("expired")]
        if not matches:
            problems.append(f"run {run_id} has no live {name} artifact for {platform}")
            continue
        newest = max(matches, key=lambda a: (a.get("created_at") or "", a["id"]))
        digest, created = newest.get("digest"), newest.get("created_at")
        attempt = sum(start <= _parse(created) for start in starts) if created else 0
        if not digest or not attempt:
            problems.append(f"{name} artifact {newest['id']} has no digest or producing attempt")
            continue
        if platform not in files:
            problems.append(f"no assembled {platform} file to match with {name}")
            continue
        with tempfile.TemporaryDirectory(prefix="release-source-") as scratch:
            issues = download_artifact(repository, newest, Path(scratch))
            built = {p.name: sha256_file(p) for p in Path(scratch).iterdir()}
        expected = {files[platform].name: sha256_file(files[platform])}
        if issues or built != expected:
            problems += issues or [f"{files[platform].name} is not the file in {name} artifact {newest['id']}"]
            continue
        resolved[platform] = {"id": newest["id"], "name": name, "digest": digest,
                              "run_attempt": attempt, "sha256": expected[files[platform].name]}
    return resolved, problems


# ---------------------------------------------------------------------------
# Destinations (resume only missing files after checking existing digests)
# ---------------------------------------------------------------------------

def remote_inventory(repository: str, tag: str, package: str, version: str,
                     pypi_base: str = "https://pypi.org") -> dict[str, dict[str, str]]:
    github: dict[str, str] = {}
    try:
        release = gh_json(f"repos/{repository}/releases/tags/{tag}")
        for asset in release.get("assets", []):
            github[asset["name"]] = (asset.get("digest") or "").removeprefix("sha256:")
    except subprocess.CalledProcessError as exc:
        # Only a missing release is an empty inventory. Treating an outage or an
        # expired login as "nothing published" would hide a conflicting file.
        detail = f"{exc.stdout or ''}{exc.stderr or ''}".strip()
        if "HTTP 404" not in detail:
            raise LookupFailed(f"GitHub release {tag} lookup failed: {detail or exc}") from exc
    pypi: dict[str, str] = {}
    try:
        request = urllib.request.Request(f"{pypi_base}/pypi/{package}/{version}/json",
                                         headers={"User-Agent": "forge3d-release-bundle/1"})
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - fixed hosts
            for item in json.load(response).get("urls", []):
                pypi[item["filename"]] = item["digests"]["sha256"]
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise LookupFailed(f"{pypi_base} lookup failed: HTTP {exc.code}") from exc
    except (OSError, ValueError) as exc:
        raise LookupFailed(f"{pypi_base} lookup failed: {exc}") from exc
    return {"github": github, "pypi": pypi}


DESTINATION_MODES = ("prepared", "rebuild")


def destination_files(dist: Path, sha: str | None = None, repository: str | None = None, *,
                      mode: str) -> tuple[dict[str, Any], list[str]]:
    """The release files a destination must hold, re-hashed from disk.

    The caller states the mode. A prepared bundle must carry its manifest, so
    a lost manifest can never pass as a rebuild. Only explicit protected-main
    recovery (``rebuild``) inventories bare files against their commit.
    """
    if mode not in DESTINATION_MODES:
        return {}, [f"unknown destination mode {mode!r}"]
    manifest_path = dist / MANIFEST
    if mode == "prepared":
        if not manifest_path.exists():
            return {}, [f"prepared release files have no {MANIFEST}; only explicit protected-main "
                        "recovery (--mode rebuild) publishes files without one"]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        problems = verify_manifest(manifest, dist, repository=repository or manifest.get("repository", ""),
                                   sha=sha)
        return manifest, problems
    if manifest_path.exists():
        return {}, [f"rebuilt release files carry a prepared {MANIFEST}; a rebuild must not mix in a bundle"]
    if not sha:
        return {}, ["a rebuilt release needs --sha to inventory its files"]
    records, problems, version = inventory(dist, sha)
    return {"commit": sha, "version": version, "tag": f"v{version}", "files": records}, problems


def compare_destinations(manifest: dict[str, Any], remote: dict[str, dict[str, str]]) -> dict[str, Any]:
    expected = {f["name"]: f["sha256"] for f in manifest["files"]}
    report: dict[str, Any] = {"conflicts": [], "missing": {}}
    for destination, existing in remote.items():
        for name, digest in existing.items():
            if name not in expected:
                report["conflicts"].append(f"{destination} holds unexpected file {name}")
            elif digest and digest != expected[name]:
                report["conflicts"].append(f"{destination} {name} has SHA-256 {digest}, bundle has {expected[name]}")
            elif not digest:
                report["conflicts"].append(f"{destination} {name} exposes no digest to compare")
        report["missing"][destination] = sorted(set(expected) - set(existing))
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    asm = sub.add_parser("assemble")
    asm.add_argument("--dist", type=Path, required=True)
    asm.add_argument("--sha", required=True)
    asm.add_argument("--project-root", type=Path, default=Path("."))
    asm.add_argument("--output", type=Path, required=True)
    prod = sub.add_parser("produce")
    prod.add_argument("--dist", type=Path, required=True)
    prod.add_argument("--inventory", type=Path, required=True)
    prod.add_argument("--smoke-dir", type=Path, required=True)
    prod.add_argument("--source-artifacts", type=Path, required=True)
    for name in ("repository", "sha", "event", "ref", "workflow"):
        prod.add_argument(f"--{name}", required=True)
    prod.add_argument("--run-id", type=int, required=True)
    prod.add_argument("--run-attempt", type=int, required=True)
    src = sub.add_parser("sources")
    src.add_argument("--repository", required=True)
    src.add_argument("--run-id", type=int, required=True)
    src.add_argument("--run-attempt", type=int, required=True)
    src.add_argument("--dist", type=Path, required=True)
    src.add_argument("--output", type=Path, required=True)
    ver = sub.add_parser("verify")
    ver.add_argument("--dist", type=Path, required=True)
    ver.add_argument("--repository", required=True)
    ver.add_argument("--sha")
    ver.add_argument("--version")
    ready = sub.add_parser("readiness")
    ready.add_argument("--repository", required=True)
    ready.add_argument("--version")
    ready.add_argument("--sha")
    ready.add_argument("--download", type=Path)
    ready.add_argument("--json", type=Path)
    dest = sub.add_parser("destinations")
    dest.add_argument("--dist", type=Path, required=True)
    dest.add_argument("--repository", required=True)
    dest.add_argument("--package", default="forge3d")
    dest.add_argument("--pypi-base", default="https://pypi.org")
    dest.add_argument("--mode", required=True, choices=DESTINATION_MODES,
                      help="prepared: the bundle's manifest is required; rebuild: explicit recovery files only")
    dest.add_argument("--sha", help="Commit of a rebuilt release without a manifest")
    dest.add_argument("--upload-dir", type=Path, help="Copy files missing from GitHub here")
    dest.add_argument("--pypi-dir", type=Path, help="Copy files missing from PyPI here")
    dest.add_argument("--require-complete", action="store_true",
                      help="Fail unless both destinations hold every file with matching digests")
    dest.add_argument("--wait", type=int, default=0,
                      help="With --require-complete, poll up to this many seconds")
    args = parser.parse_args(argv)

    if args.command == "assemble":
        versions = project_versions(args.project_root)
        records, problems, version = inventory(args.dist, args.sha, versions=versions)
        _write_json(args.output, {"sha": args.sha, "version": version, "versions": versions,
                                  "files": records, "problems": problems})
        for problem in problems:
            print(f"::error::Release dist: {problem}")
        print(f"Release dist for v{version} at {args.sha}: {len(records)} files, {len(problems)} problems")
        return 1 if problems else 0
    if args.command == "produce":
        inv = json.loads(args.inventory.read_text(encoding="utf-8"))
        if inv["problems"] or inv["sha"] != args.sha:
            print("::error::The assembled inventory is not eligible.")
            return 1
        smoke: dict[str, str] = {}
        for path in sorted(args.smoke_dir.rglob("smoke-*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            smoke[data["platform"]] = data["engine_sha"]
        manifest = build_manifest(
            inv["files"], repository=args.repository, sha=args.sha, version=inv["version"],
            run_id=args.run_id, run_attempt=args.run_attempt, event=args.event, ref=args.ref,
            workflow=args.workflow, smoke=smoke,
            source_artifacts=json.loads(args.source_artifacts.read_text(encoding="utf-8")))
        blockers = verify_manifest(manifest, args.dist, repository=args.repository, sha=args.sha)
        for blocker in blockers:
            print(f"::error::Release bundle: {blocker}")
        if blockers:
            return 1
        _write_json(args.dist / MANIFEST, manifest)
        print(f"Release bundle manifest written for v{manifest['version']} ({args.sha}), "
              f"expires {manifest['expires_at']}")
        return 0
    if args.command == "sources":
        resolved, problems = source_artifacts(args.repository, args.run_id, args.run_attempt, args.dist)
        for problem in problems:
            print(f"::error::Release sources: {problem}")
        if problems:
            return 1
        _write_json(args.output, resolved)
        return 0
    if args.command == "verify":
        manifest = json.loads((args.dist / MANIFEST).read_text(encoding="utf-8"))
        blockers = verify_manifest(manifest, args.dist, repository=args.repository,
                                   sha=args.sha, version=args.version)
        for blocker in blockers:
            print(f"::error::{blocker}")
        print("Bundle verified." if not blockers else f"Bundle rejected: {len(blockers)} blocker(s).")
        return 1 if blockers else 0
    if args.command == "readiness":
        try:
            result = readiness(args.repository, version=args.version, sha=args.sha, download=args.download)
        except (subprocess.SubprocessError, OSError) as exc:
            detail = getattr(exc, "stderr", None) or exc
            detail = detail.decode(errors="replace") if isinstance(detail, bytes) else detail
            result = {"version": args.version, "sha": args.sha,
                      "blockers": [f"GitHub could not be read: {str(detail).strip()}"]}
        if args.json:
            _write_json(args.json, result)
        print(json.dumps({k: v for k, v in result.items() if k != "files"}, indent=2, sort_keys=True))
        if result["blockers"]:
            for blocker in result["blockers"]:
                print(f"::error::Not ready: {blocker}")
            return 1
        out = os.environ.get("GITHUB_OUTPUT")
        if out:
            with open(out, "a", encoding="utf-8") as handle:
                handle.write(f"version={result['version']}\nartifact_id={result['artifact_id']}\n")
        return 0
    manifest, problems = destination_files(args.dist, args.sha, args.repository, mode=args.mode)
    for problem in problems:
        print(f"::error::Release files: {problem}")
    if problems:
        return 1
    deadline = time.monotonic() + max(args.wait, 0)
    while True:
        try:
            remote = remote_inventory(args.repository, manifest["tag"], args.package, manifest["version"],
                                      args.pypi_base)
        except LookupFailed as exc:
            if args.require_complete and time.monotonic() < deadline:
                time.sleep(15)
                continue
            print(f"::error::{exc}")
            return 1
        report = compare_destinations(manifest, remote)
        incomplete = any(report["missing"].values())
        if report["conflicts"] or not (args.require_complete and incomplete) or time.monotonic() >= deadline:
            break
        time.sleep(15)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["conflicts"]:
        for conflict in report["conflicts"]:
            print(f"::error::Destination conflict: {conflict}")
        return 1
    if args.require_complete and incomplete:
        for destination, names in report["missing"].items():
            for name in names:
                print(f"::error::{destination} is missing {name}")
        return 1
    if args.upload_dir:
        args.upload_dir.mkdir(parents=True, exist_ok=True)
        for name in report["missing"]["github"]:
            shutil.copy2(args.dist / name, args.upload_dir / name)
    if args.pypi_dir:
        args.pypi_dir.mkdir(parents=True, exist_ok=True)
        for name in report["missing"]["pypi"]:
            shutil.copy2(args.dist / name, args.pypi_dir / name)
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as handle:
            handle.write(f"github_missing={len(report['missing']['github'])}\n"
                         f"pypi_missing={len(report['missing']['pypi'])}\n"
                         f"tag={manifest['tag']}\nversion={manifest['version']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
