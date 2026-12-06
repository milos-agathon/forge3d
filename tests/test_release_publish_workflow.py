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


def test_builds_and_destinations_use_the_gated_source(workflow):
    jobs = workflow["jobs"]
    for name in ("build-wheels", "build-sdist", "smoke-test", "release-assets", "publish"):
        job = jobs[name]
        assert GATE_JOB in job["needs"]
        checkouts = [step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@")]
        assert checkouts
        assert all(step["with"]["ref"] == "${{ " + GATE_OUTPUT + "release_sha }}" for step in checkouts)
    for name in ("release-assets", "publish"):
        assert {"build-wheels", "build-sdist", "smoke-test"} <= set(jobs[name]["needs"])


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

    smoke = jobs["smoke-test"]
    assert smoke["env"]["EXPECTED_RELEASE_SHA"] == "${{ " + GATE_OUTPUT + "release_sha }}"
    install = [step for step in smoke["steps"] if "install_compatible_wheel.py" in step.get("run", "")]
    assert {step["if"] for step in install} == {"matrix.platform.os == 'linux-arm'",
                                                "matrix.platform.os != 'linux-arm'"}
    for step in install:
        run = step["run"]
        assert run.index("install_compatible_wheel.py") < run.index("anamnesis_engine_fingerprint()")
        assert "assert actual == expected" in run
        if "docker run" in run:
            assert "--env EXPECTED_RELEASE_SHA" in run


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
