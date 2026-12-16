"""Exercise the local Git boundary of the release workflow without publishing."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests._release_contract_migration import ACCEPT_LEGACY_RELEASE_WORKFLOW  # noqa: E402


ROOT = Path(os.environ.get("FORGE3D_CI_CONTRACT_ROOT", Path(__file__).resolve().parents[1]))
TAG = "v1.53.1"
GATE_JOB = "release-full-ci"
GATE_OUTPUT = "needs.release-full-ci.outputs."


@pytest.fixture(scope="module")
def workflow():
    return yaml.load((ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8"),
                     Loader=yaml.BaseLoader)


@pytest.fixture
def release_repo(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()
    checkout = tmp_path / "checkout"
    env = {key: os.environ[key] for key in (
        "PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "PATHEXT"
    ) if key in os.environ}
    env.update(HOME=str(tmp_path), GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)

    def git(*args):
        result = subprocess.run(
            ["git", "-c", "user.name=Release Test", "-c", "user.email=test@example.invalid",
             *args], cwd=origin, env=env, text=True, capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    git("init", "-q", "-b", "main")
    (origin / "pyproject.toml").write_text('[project]\nversion = "1.53.1"\n', encoding="utf-8")
    git("add", "pyproject.toml")
    git("commit", "-qm", "Tagged source")
    tagged_sha = git("rev-parse", "HEAD")
    git("tag", "-a", TAG, "-m", "Release")
    tag_object = git("rev-parse", TAG)
    git("tag", "v1.53.2")
    git("checkout", "-q", "--detach")
    git("commit", "--allow-empty", "-qm", "Outside protected main")
    git("tag", "-a", "v1.53.3", "-m", "Outside protected main")
    git("checkout", "-q", "main")
    git("commit", "--allow-empty", "-qm", "Workflow recovery commit")
    main_sha = git("rev-parse", "HEAD")
    shutil.copytree(origin, checkout)
    git("-C", str(checkout), "remote", "add", "origin", "../origin")
    return SimpleNamespace(checkout=checkout, env=env, main_sha=main_sha,
                           tagged_sha=tagged_sha, tag_object=tag_object,
                           args=tmp_path / "gate-args", output=tmp_path / "github-output")


def _shell(script, repo, env):
    bash = shutil.which("bash")
    if os.name == "nt":
        # The Windows system bash launcher may point at an unavailable WSL distro.
        git = Path(shutil.which("git"))
        git_bash = git.parents[1] / "bin" / "bash.exe"
        if git_bash.is_file():
            bash = str(git_bash)
    assert bash is not None, "Bash is required to exercise the GitHub-hosted gate"
    return subprocess.run([bash, "-e", "-c", script], cwd=repo.checkout,
                          env={**repo.env, **env}, text=True, capture_output=True)


def _gate(workflow, repo, **overrides):
    job = workflow["jobs"][GATE_JOB]
    step = next(step for step in job["steps"] if step.get("id") == "gate")
    stub = 'python() { printf "%s\\n" "$@" > "$GATE_ARGS"; return "$GATE_EXIT_CODE"; }\n'
    env = dict(GITHUB_REPOSITORY="test/forge3d", GITHUB_SHA=repo.main_sha,
               GITHUB_REF="refs/heads/main", GITHUB_REF_NAME="main",
               GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_REF_PROTECTED="true",
               RELEASE_DRY_RUN="false", REQUESTED_RELEASE_TAG=TAG,
               GITHUB_OUTPUT=repo.output.as_posix(), GATE_ARGS=repo.args.as_posix(),
               GATE_EXIT_CODE="0")
    return _shell(stub + step["run"], repo, {**env, **overrides})


def _gate_outputs(repo):
    return dict(line.split("=", 1) for line in repo.output.read_text().splitlines())


def test_protected_main_dispatch_gates_on_the_annotated_source(workflow, release_repo):
    result = _gate(workflow, release_repo)
    assert result.returncode == 0, result.stdout + result.stderr
    assert release_repo.args.read_text().splitlines() == [
        "scripts/require_full_ci.py", "--repository", "test/forge3d", "--sha",
        release_repo.tagged_sha, "--ref", TAG, "--event", "workflow_dispatch",
        "--dry-run", "false",
    ]
    assert _gate_outputs(release_repo) == {
        "release_sha": release_repo.tagged_sha,
        "release_tag": TAG,
        "tag_object": release_repo.tag_object,
    }


@pytest.mark.parametrize("overrides", [
    {"GITHUB_REF_PROTECTED": "false"},
    {"GITHUB_REF": "refs/heads/topic"},
    {"GITHUB_EVENT_NAME": "push"},
    {"REQUESTED_RELEASE_TAG": "v1.53.1-rc.1"},
    {"REQUESTED_RELEASE_TAG": "v1.53.2"},  # lightweight tag
    {"REQUESTED_RELEASE_TAG": "v1.53.3"},  # annotated off main
    {"REQUESTED_RELEASE_TAG": "v1.53.4"},  # missing tag
])
def test_recovery_rejects_an_ineligible_tag_or_dispatch(workflow, release_repo, overrides):
    result = _gate(workflow, release_repo, **overrides)
    assert result.returncode != 0
    assert not release_repo.args.exists()
    assert not release_repo.output.exists()


def test_failed_full_acceptance_exposes_no_release_outputs(workflow, release_repo):
    result = _gate(workflow, release_repo, GATE_EXIT_CODE="1")
    assert result.returncode != 0
    assert release_repo.args.exists()
    assert not release_repo.output.exists()


@pytest.mark.parametrize(("event", "dry_run", "expected_tag"), [
    ("push", "", TAG),
    ("workflow_dispatch", "false", TAG),
    ("workflow_dispatch", "true", ""),
])
def test_existing_tag_event_keeps_its_source(workflow, release_repo, event, dry_run, expected_tag):
    result = _gate(workflow, release_repo, REQUESTED_RELEASE_TAG="", GITHUB_SHA=release_repo.tagged_sha,
                   GITHUB_REF=f"refs/tags/{TAG}", GITHUB_REF_NAME=TAG, GITHUB_EVENT_NAME=event,
                   RELEASE_DRY_RUN=dry_run)
    assert result.returncode == 0, result.stdout + result.stderr
    assert _gate_outputs(release_repo) == {
        "release_sha": release_repo.tagged_sha,
        "release_tag": expected_tag,
        "tag_object": release_repo.tag_object if expected_tag else "",
    }
    assert release_repo.args.read_text().splitlines()[-4:] == ["--event", event, "--dry-run", dry_run]


@pytest.mark.parametrize(("event", "dry_run"), [("push", ""), ("workflow_dispatch", "false")])
def test_tag_event_rejects_a_lightweight_tag(workflow, release_repo, event, dry_run):
    if _legacy_publish(workflow):
        pytest.skip("legacy workflow: only explicit recovery requires an annotated tag")
    # v1.53.2 is a lightweight tag on the same commit as the annotated v1.53.1.
    result = _gate(workflow, release_repo, REQUESTED_RELEASE_TAG="", GITHUB_SHA=release_repo.tagged_sha,
                   GITHUB_REF="refs/tags/v1.53.2", GITHUB_REF_NAME="v1.53.2", GITHUB_EVENT_NAME=event,
                   RELEASE_DRY_RUN=dry_run)
    assert result.returncode != 0
    assert "annotated" in result.stdout + result.stderr
    assert not release_repo.args.exists()
    assert not release_repo.output.exists()


def _legacy_publish(workflow) -> bool:
    """The pre-bundle publish workflow builds and smoke-tests inline."""
    legacy = "prepared-bundle" not in workflow["jobs"]
    assert not legacy or ACCEPT_LEGACY_RELEASE_WORKFLOW, "publish.yml must publish the prepared bundle"
    return legacy


def _smoke_workflow():
    return yaml.load((ROOT / ".github/workflows/release-smoke.yml").read_text(encoding="utf-8"),
                     Loader=yaml.BaseLoader)


def test_builds_and_destinations_use_the_gated_source(workflow):
    jobs = workflow["jobs"]
    gated = "${{ " + GATE_OUTPUT + "release_sha }}"
    if _legacy_publish(workflow):
        names, inputs = ("build-wheels", "build-sdist", "smoke-test", "release-assets", "publish"), ()
        upstream = {"build-wheels", "build-sdist", "smoke-test"}
    else:
        names = ("prepared-bundle", "build-wheels", "build-sdist", "rebuilt-dist", "release-assets",
                 "publish", "verify-publication")
        inputs = ("smoke-test",)
        upstream = {"prepared-bundle", "rebuilt-dist", "smoke-test"}
    for name in names:
        job = jobs[name]
        assert GATE_JOB in job["needs"]
        checkouts = [step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@")]
        assert checkouts
        assert all(step["with"]["ref"] == gated for step in checkouts)
    for name in inputs:
        assert GATE_JOB in jobs[name]["needs"]
        assert jobs[name]["with"]["ref"] == gated
    for name in ("release-assets", "publish"):
        assert upstream <= set(jobs[name]["needs"])


def test_wheels_embed_the_verified_commit_and_smoke_checks_the_install(workflow, release_repo):
    jobs = workflow["jobs"]
    steps = jobs["build-wheels"]["steps"]
    pin = next(step for step in steps if "RELEASE_SHA" in step.get("env", {}))
    build = next(step for step in steps if step.get("uses", "").startswith("PyO3/maturin-action@"))
    assert steps.index(pin) < steps.index(build)
    assert pin["env"]["RELEASE_SHA"] == "${{ " + GATE_OUTPUT + "release_sha }}"
    config = release_repo.checkout / ".forge3d-release-cargo.toml"
    assert f"--config {config.name}" in build["with"]["args"]

    wrong = _shell(pin["run"], release_repo, {"RELEASE_SHA": release_repo.tagged_sha})
    assert wrong.returncode != 0
    assert not config.exists()

    # The event SHA can differ from the checked-out, verified source during recovery.
    result = _shell(pin["run"], release_repo, {"RELEASE_SHA": release_repo.main_sha,
                                               "GITHUB_SHA": release_repo.tagged_sha})
    assert result.returncode == 0, result.stdout + result.stderr
    assert config.read_text() == (
        f'[env]\nGITHUB_SHA = {{ value = "{release_repo.main_sha}", force = true }}\n'
    )

    if _legacy_publish(workflow):
        smoke, expected, arm = jobs["smoke-test"], "${{ " + GATE_OUTPUT + "release_sha }}", "linux-arm"
        condition = "matrix.platform.os"
    else:
        assert jobs["smoke-test"]["uses"] == "./.github/workflows/release-smoke.yml"
        smoke, expected, arm = _smoke_workflow()["jobs"]["smoke"], "${{ inputs.ref }}", "linux-arm64"
        condition = "matrix.platform.name"
        platforms = [item["name"] for item in smoke["strategy"]["matrix"]["platform"]]
        assert platforms == ["windows-x64", "linux-x64", "linux-arm64", "macos-universal2"]
    assert smoke["env"]["EXPECTED_RELEASE_SHA"] == expected
    install = [step for step in smoke["steps"] if "install_compatible_wheel.py" in step.get("run", "")]
    assert {step["if"] for step in install} == {f"{condition} == '{arm}'", f"{condition} != '{arm}'"}
    for step in install:
        run = step["run"]
        assert run.index("install_compatible_wheel.py") < run.index("anamnesis_engine_fingerprint()")
        assert "assert actual == expected" in run
        if "docker run" in run:
            assert "--env EXPECTED_RELEASE_SHA" in run
            assert "--platform linux/arm64/v8" in run


def _prepared_step(workflow):
    steps = workflow["jobs"]["prepared-bundle"]["steps"]
    return next(step for step in steps if "release_bundle.py readiness" in step.get("run", ""))


@pytest.mark.parametrize(("tag", "version_args"), [(TAG, ["--version", "1.53.1"]), ("", [])])
def test_prepared_bundle_is_verified_for_the_gated_commit_and_tag(workflow, release_repo, tag, version_args):
    if _legacy_publish(workflow):
        return
    job = workflow["jobs"]["prepared-bundle"]
    assert job["if"] == "inputs.rebuild != 'true'"
    assert job["permissions"] == {"contents": "read", "actions": "read"}
    step = _prepared_step(workflow)
    assert step["env"]["RELEASE_SHA"] == "${{ " + GATE_OUTPUT + "release_sha }}"
    assert step["env"]["RELEASE_TAG"] == "${{ " + GATE_OUTPUT + "release_tag }}"
    calls = release_repo.checkout.parent / "calls"
    stub = 'python() { printf "%s\\n" "$*" >> "$CALLS"; return "${STUB_EXIT:-0}"; }\n'
    env = {"CALLS": calls.as_posix(), "GITHUB_REPOSITORY": "test/forge3d",
           "RELEASE_SHA": release_repo.tagged_sha, "RELEASE_TAG": tag}
    result = _shell(stub + step["run"], release_repo, env)
    assert result.returncode == 0, result.stdout + result.stderr
    readiness, verify = calls.read_text().splitlines()
    expected = ["--repository", "test/forge3d", "--sha", release_repo.tagged_sha, *version_args]
    assert readiness.split() == ["scripts/release_bundle.py", "readiness", *expected,
                                 "--download", "dist", "--json", "readiness.json"]
    assert verify.split() == ["scripts/release_bundle.py", "verify", "--dist", "dist", *expected]
    # A candidate that is not ready stops before anything is uploaded.
    calls.unlink()
    failed = _shell(stub + step["run"], release_repo, {**env, "STUB_EXIT": "1"})
    assert failed.returncode != 0
    assert len(calls.read_text().splitlines()) == 1
    upload = next(s for s in job["steps"] if s.get("uses", "").startswith("actions/upload-artifact@"))
    assert upload["with"]["name"] == "release-dist"


def test_rebuild_is_explicit_protected_main_recovery_only(workflow):
    if _legacy_publish(workflow):
        return
    jobs = workflow["jobs"]
    rebuild = workflow["on"]["workflow_dispatch"]["inputs"]["rebuild"]
    assert rebuild["default"] == "false"
    for name in ("build-wheels", "build-sdist", "rebuilt-dist"):
        condition = jobs[name]["if"]
        for clause in ("inputs.rebuild == 'true'", "github.event_name == 'workflow_dispatch'",
                       "github.ref == 'refs/heads/main'", "github.ref_protected",
                       "inputs.release_tag != ''"):
            assert clause in condition, (name, clause)
    smoke = jobs["smoke-test"]["if"]
    assert "needs.release-full-ci.result == 'success'" in smoke
    assert "needs.prepared-bundle.result == 'success' || needs.rebuilt-dist.result == 'success'" in smoke
    for name, job in jobs.items():
        assert "always()" not in job.get("if", ""), name


def test_destinations_upload_only_the_smoke_tested_files(workflow):
    if _legacy_publish(workflow):
        return
    jobs = workflow["jobs"]
    for name, action in (("release-assets", "softprops/action-gh-release@"),
                         ("publish", "pypa/gh-action-pypi-publish@")):
        job = jobs[name]
        assert "needs.smoke-test.result == 'success'" in job["if"]
        assert "needs.release-full-ci.result == 'success'" in job["if"]
        steps = job["steps"]
        downloads = [s for s in steps if s.get("uses", "").startswith("actions/download-artifact@")]
        assert [s["with"]["name"] for s in downloads] == ["release-dist"]
        check = next(s for s in steps if "release_bundle.py destinations" in s.get("run", ""))
        uploads = [s for s in steps if s.get("uses", "").startswith(action)]
        assert uploads and all(steps.index(check) < steps.index(u) for u in uploads)
        assert '--sha "$RELEASE_SHA"' in check["run"]
        _assert_explicit_mode(check)
        if name == "release-assets":
            assert "--upload-dir upload" in check["run"]
            assert uploads[0]["if"] == "steps.destinations.outputs.github_missing != '0'"
            assert uploads[0]["with"]["files"] == "upload/*"
        else:
            assert "--pypi-dir pypi" in check["run"]
            assert all(u["with"]["packages-dir"] == "pypi/" for u in uploads)
            assert check["id"] == "destinations"
            assert all("steps.destinations.outputs.pypi_missing != '0'" in u["if"] for u in uploads)
            assert all(u["with"]["skip-existing"] == "true" for u in uploads)
    final = jobs["verify-publication"]
    assert {"release-assets", "publish"} <= set(final["needs"])
    check = next(s for s in final["steps"] if "release_bundle.py destinations" in s.get("run", ""))
    assert "--require-complete" in check["run"]
    _assert_explicit_mode(check)


def _assert_explicit_mode(step):
    """Only the explicit rebuild input selects recovery; a lost manifest cannot."""
    assert '--mode "$RELEASE_MODE"' in step["run"]
    assert step["env"]["RELEASE_MODE"] == "${{ inputs.rebuild == 'true' && 'rebuild' || 'prepared' }}"


def test_destinations_require_live_publish_and_use_the_gated_tag(workflow):
    dispatch = workflow["on"]["workflow_dispatch"]["inputs"]
    assert dispatch["release_tag"]["required"] == "false"
    assert dispatch["dry_run"]["default"] == "true"
    assets = workflow["jobs"]["release-assets"]
    publish = workflow["jobs"]["publish"]
    for job in (assets, publish):
        assert "(github.ref == 'refs/heads/main' && inputs.release_tag)" in job["if"]
    assert "!(github.event_name == 'workflow_dispatch' && inputs.dry_run == 'true')" in assets["if"]
    assert "github.event_name == 'workflow_dispatch' && github.event.inputs.dry_run == 'false'" in publish["if"]
    upload = next(step for step in assets["steps"] if step.get("uses", "").startswith("softprops/"))
    assert upload["with"]["tag_name"] == "${{ " + GATE_OUTPUT + "release_tag }}"
    assert upload["with"]["target_commitish"] == "${{ " + GATE_OUTPUT + "release_sha }}"


@pytest.mark.parametrize(("job_name", "action_prefix"), [
    ("release-assets", "softprops/action-gh-release@"),
    ("publish", "pypa/gh-action-pypi-publish@"),
])
def test_destinations_recheck_tag_identity_before_upload(workflow, release_repo, job_name, action_prefix):
    steps = workflow["jobs"][job_name]["steps"]
    check = next(step for step in steps if "TAG_OBJECT" in step.get("env", {}))
    assert check["env"] == {"RELEASE_TAG": "${{ " + GATE_OUTPUT + "release_tag }}",
                            "TAG_OBJECT": "${{ " + GATE_OUTPUT + "tag_object }}"}
    uploads = [step for step in steps if step.get("uses", "").startswith(action_prefix)]
    assert uploads and all(steps.index(check) < steps.index(upload) for upload in uploads)

    # A tag that still peels to the same commit is insufficient if its object changed.
    moved = _shell(check["run"], release_repo, {"RELEASE_TAG": TAG, "TAG_OBJECT": release_repo.tagged_sha})
    assert moved.returncode != 0
    assert "tag changed after verification" in moved.stdout

    # The hosted distribution checks run Python 3.11 for the standard-library TOML parser.
    if sys.version_info >= (3, 11):
        run = 'python() { "$TEST_PYTHON" "$@"; }\n' + check["run"]
        env = {"RELEASE_TAG": TAG, "TAG_OBJECT": release_repo.tag_object,
               "TEST_PYTHON": Path(sys.executable).as_posix()}
        matching = _shell(run, release_repo, env)
        assert matching.returncode == 0, matching.stdout + matching.stderr
        (release_repo.checkout / "pyproject.toml").write_text('[project]\nversion = "1.53.2"\n')
        mismatched = _shell(run, release_repo, env)
        assert mismatched.returncode != 0
        assert "does not match release tag" in mismatched.stderr


# ---------------------------------------------------------------------------
# Release preparation in the protected main full run (ci.yml)
# ---------------------------------------------------------------------------

PROTECTED_FULL = ("(github.event_name == 'schedule' || (github.event_name == 'workflow_dispatch' && "
                  "inputs.scope == 'full')) && github.ref == 'refs/heads/main' && github.ref_protected")
PREPARE_JOBS = ("build-sdist-candidate", "assemble-release-dist", "release-smoke", "release-bundle-ready")
CI_WHEELS = {"build-wheel-windows": "windows", "build-wheel-linux": "linux",
             "build-wheel-linux-arm": "linux-arm", "build-wheel-macos": "macos"}


@pytest.fixture(scope="module")
def ci_jobs():
    return yaml.load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"),
                     Loader=yaml.BaseLoader)["jobs"]


def _prepares(ci_jobs) -> bool:
    present = "release-bundle-ready" in ci_jobs
    assert present or ACCEPT_LEGACY_RELEASE_WORKFLOW, "ci.yml must prepare the release bundle"
    return present


def test_only_a_protected_main_full_run_prepares_a_bundle(ci_jobs):
    if not _prepares(ci_jobs):
        return
    for name in PREPARE_JOBS:
        condition = " ".join(ci_jobs[name]["if"].split())
        assert condition == PROTECTED_FULL, name
        assert "pull_request" not in condition
    ready = ci_jobs["release-bundle-ready"]
    assert set(ready["needs"]) == {"full-acceptance-summary", "assemble-release-dist", "release-smoke"}
    assert ready["permissions"] == {"contents": "read", "actions": "read"}
    for name in PREPARE_JOBS:
        text = yaml.dump(ci_jobs[name])
        assert "secrets." not in text and "id-token" not in text, name
        assert "always()" not in text and "cancelled()" not in text, name


def test_bundle_is_the_assembled_accepted_files_with_a_seven_day_lifetime(ci_jobs):
    if not _prepares(ci_jobs):
        return
    assemble = ci_jobs["assemble-release-dist"]
    assert set(assemble["needs"]) == {*CI_WHEELS, "build-sdist-candidate"}
    names = [s["with"]["name"] for s in assemble["steps"] if s.get("uses", "").startswith("actions/download-artifact@")]
    assert sorted(names) == sorted([f"wheels-{v}" for v in CI_WHEELS.values()] + ["sdist-candidate"])
    assert any("release_bundle.py assemble" in s.get("run", "") for s in assemble["steps"])
    smoke = ci_jobs["release-smoke"]
    assert smoke["uses"] == "./.github/workflows/release-smoke.yml"
    assert smoke["with"]["artifact"] == "release-dist"
    ready = ci_jobs["release-bundle-ready"]
    run = next(s["run"] for s in ready["steps"] if "release_bundle.py produce" in s.get("run", ""))
    for command in ("assemble", "produce", "verify"):
        assert f"release_bundle.py {command}" in run
    # Source artifacts expire before full acceptance ends: bind them while assembling.
    assert "release_bundle.py sources" not in run
    assert assemble["permissions"] == {"contents": "read", "actions": "read"}
    bind = next(s["run"] for s in assemble["steps"] if "release_bundle.py sources" in s.get("run", ""))
    assert '--run-attempt "$GITHUB_RUN_ATTEMPT" --dist dist --output sources.json' in bind
    kept = next(s["with"] for s in assemble["steps"] if s.get("with", {}).get("path") == "sources.json")
    assert kept["name"] == "release-sources" and int(kept["retention-days"]) > 7  # outlives the bundle
    assert any(s.get("with", {}).get("name") == "release-sources" for s in ready["steps"])
    assert "--source-artifacts sources/sources.json" in run
    assert "--workflow .github/workflows/ci.yml" in run and '--ref "$GITHUB_REF"' in run
    upload = next(s for s in ready["steps"] if s.get("uses", "").startswith("actions/upload-artifact@"))
    assert upload["with"]["name"] == "release-bundle-${{ github.sha }}-attempt-${{ github.run_attempt }}"
    assert upload["with"]["retention-days"] == "7"
    from scripts import release_bundle
    assert upload["with"]["name"].startswith(release_bundle.BUNDLE_PREFIX)
    assert release_bundle.LIFETIME_DAYS == 7


def test_accepted_wheels_are_built_exactly_like_the_recovery_release(workflow, ci_jobs):
    if not _prepares(ci_jobs):
        return
    publish = {item["os"]: item for item in workflow["jobs"]["build-wheels"]["strategy"]["matrix"]["platform"]}
    for job, os_name in CI_WHEELS.items():
        call = ci_jobs[job]
        assert call["uses"] == "./.github/workflows/build-wheel.yml"
        assert call["with"]["target"] == publish[os_name]["target"]
        assert call["with"]["maturin_args"] == publish[os_name]["maturin_args"]
        # Every release wheel is publishable; a bare linux_x86_64 wheel is not.
        assert call["with"]["manylinux"] == "auto"
        assert call["with"]["artifact"] == f"wheels-{os_name}"
    reusable = yaml.load((ROOT / ".github/workflows/build-wheel.yml").read_text(encoding="utf-8"),
                         Loader=yaml.BaseLoader)["jobs"]["build"]["steps"]
    pin = next(s for s in reusable if "RELEASE_SHA" in s.get("env", {}))
    build = next(s for s in reusable if s.get("uses", "").startswith("PyO3/maturin-action@"))
    recovery = next(s for s in workflow["jobs"]["build-wheels"]["steps"]
                    if s.get("uses", "").startswith("PyO3/maturin-action@"))
    assert reusable.index(pin) < reusable.index(build)
    assert pin["env"]["RELEASE_SHA"] == "${{ inputs.ref }}"
    assert build["with"]["args"].endswith("--config .forge3d-release-cargo.toml")
    assert build["with"]["rust-toolchain"] == recovery["with"]["rust-toolchain"]
    assert build["env"] == recovery["env"] | {
        "CFLAGS_aarch64_unknown_linux_gnu": build["env"]["CFLAGS_aarch64_unknown_linux_gnu"]}
    assert "-D__ARM_ARCH=8" in build["env"]["CFLAGS_aarch64_unknown_linux_gnu"]


def test_release_smoke_records_each_engine_commit(ci_jobs):
    if not _prepares(ci_jobs):
        return
    smoke = _smoke_workflow()
    assert smoke["permissions"] == {"contents": "read"}
    job = smoke["jobs"]["smoke"]
    runs = [s["run"] for s in job["steps"] if "anamnesis_engine_fingerprint" in s.get("run", "")]
    assert len(runs) == 2 and all("'engine_sha': actual" in run for run in runs)
    upload = next(s for s in job["steps"] if s.get("uses", "").startswith("actions/upload-artifact@"))
    assert upload["with"]["path"] == "smoke-${{ matrix.platform.name }}.json"
    assert upload["with"]["if-no-files-found"] == "error"
    from scripts import release_bundle
    assert [i["name"] for i in job["strategy"]["matrix"]["platform"]] == list(release_bundle.WHEEL_PLATFORMS)


def _source_binding_problems(ci_jobs) -> list[str]:
    """Source records are bound while assembling and outlive the seven-day bundle."""
    problems = []
    assemble, ready = ci_jobs["assemble-release-dist"], ci_jobs["release-bundle-ready"]
    if not any("release_bundle.py sources" in s.get("run", "") for s in assemble["steps"]):
        problems.append("assembly does not bind the source artifacts")
    if any("release_bundle.py sources" in s.get("run", "") for s in ready["steps"]):
        problems.append("source artifacts are looked up only after full acceptance")
    kept = [s["with"] for s in assemble["steps"] if s.get("with", {}).get("path") == "sources.json"]
    bundle = [s["with"] for s in ready["steps"] if s.get("uses", "").startswith("actions/upload-artifact@")]
    if len(kept) != 1 or len(bundle) != 1:
        return problems + ["expected one source record and one bundle upload"]
    if int(kept[0].get("retention-days", 0)) <= int(bundle[0].get("retention-days", 0)):
        problems.append("the source record expires no later than the bundle")
    return problems


def test_source_binding_contract_has_negative_controls(ci_jobs):
    import copy

    if not _prepares(ci_jobs) or ACCEPT_LEGACY_RELEASE_WORKFLOW and not any(
            "release_bundle.py sources" in s.get("run", "") for s in ci_jobs["assemble-release-dist"]["steps"]):
        return
    assert _source_binding_problems(ci_jobs) == []
    late = copy.deepcopy(ci_jobs)
    step = next(s for s in late["assemble-release-dist"]["steps"] if "release_bundle.py sources" in s.get("run", ""))
    late["assemble-release-dist"]["steps"].remove(step)
    late["release-bundle-ready"]["steps"].insert(0, step)
    assert "source artifacts are looked up only after full acceptance" in _source_binding_problems(late)
    short = copy.deepcopy(ci_jobs)
    next(s["with"] for s in short["assemble-release-dist"]["steps"]
         if s.get("with", {}).get("path") == "sources.json")["retention-days"] = "7"
    assert "the source record expires no later than the bundle" in _source_binding_problems(short)
