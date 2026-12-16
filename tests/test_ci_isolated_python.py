"""Per-job isolated Python: a broken global NumPy cannot reach CI tests."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy
import pytest
import yaml

from scripts import ci_isolated_python as iso
from tests._base_python import base_interpreter
from tests._release_contract_migration import ACCEPT_LEGACY_RELEASE_WORKFLOW

ROOT = Path(os.environ.get("FORGE3D_CI_CONTRACT_ROOT", Path(__file__).resolve().parents[1]))
SCRIPT = Path(iso.__file__).resolve()
# The action runs create with the selected base interpreter, never a venv's.
BASE_PYTHON = str(base_interpreter())
BROKEN = "raise ImportError('broken global numpy fixture')\n"


def _site_packages(env_dir: Path) -> Path:
    if os.name == "nt":
        return env_dir / "Lib" / "site-packages"
    return env_dir / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"


def _user_site(env: dict[str, str]) -> Path:
    """The base interpreter's own user site under ``env``.

    Asked rather than derived: macOS framework builds use
    ``~/Library/Python/X.Y/lib/python/site-packages``, not ``~/.local``.
    """
    probe = subprocess.run([BASE_PYTHON, "-c", "import site; print(site.getusersitepackages())"],
                           env=env, capture_output=True, text=True, check=True)
    return Path(probe.stdout.strip())


@pytest.fixture
def broken_global(tmp_path):
    """Environment whose global (user-site) NumPy raises on import, like the runner."""
    home = tmp_path / "home"
    env = {k: v for k, v in os.environ.items() if k not in iso.LEAKY_VARIABLES
           and k not in {"VIRTUAL_ENV", "PYTHONNOUSERSITE", "PYTHONUSERBASE",
                         "FORGE3D_ISOLATED_PYTHON_RECEIPT"}}
    env.update(APPDATA=str(home / "appdata"), HOME=str(home), USERPROFILE=str(home))
    user_site = _user_site(env)
    assert user_site.is_relative_to(home), f"user site {user_site} is outside the fixture home {home}"
    user_numpy = user_site / "numpy"
    user_numpy.mkdir(parents=True)
    (user_numpy / "__init__.py").write_text(BROKEN, encoding="utf-8")
    probe = subprocess.run([BASE_PYTHON, "-c", "import numpy"], env=env,
                           capture_output=True, text=True)
    assert "broken global numpy fixture" in probe.stderr, probe.stderr
    return env


def _install_real_numpy(env_dir: Path) -> None:
    source = Path(numpy.__file__).resolve().parent
    target = _site_packages(env_dir)
    shutil.copytree(source, target / "numpy")
    libs = source.parent / "numpy.libs"
    if libs.is_dir():
        shutil.copytree(libs, target / "numpy.libs")


def _create(tmp_path, env, key="1-1-job-leg"):
    github_env = tmp_path / "github_env"
    github_path = tmp_path / "github_path"
    receipt = tmp_path / "receipt.json"
    result = subprocess.run(
        [BASE_PYTHON, "-I", str(SCRIPT), "create", "--base-python", BASE_PYTHON,
         "--root", str(tmp_path / "runner-temp"), "--key", key, "--receipt", str(receipt)],
        env={**env, "GITHUB_ENV": str(github_env), "GITHUB_PATH": str(github_path)},
        capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    exported = dict(line.split("=", 1) for line in github_env.read_text().splitlines())
    return Path(exported["VIRTUAL_ENV"]), exported, github_path.read_text().strip(), receipt


def _verify(exported, env, receipt, bin_dir):
    run_env = {**env, **exported, "PATH": bin_dir + os.pathsep + env.get("PATH", "")}
    return subprocess.run([exported["FORGE3D_ISOLATED_PYTHON"], str(SCRIPT), "verify",
                           "--module", "numpy", "--receipt", str(receipt)],
                          env=run_env, capture_output=True, text=True)


def test_broken_global_numpy_still_passes_in_isolation(tmp_path, broken_global):
    env_dir, exported, bin_dir, receipt = _create(tmp_path, broken_global)
    assert env_dir.parent == (tmp_path / "runner-temp").resolve()
    assert env_dir.name == "forge3d-py-1-1-job-leg"
    assert Path(bin_dir) == iso._bin_dir(env_dir)
    assert exported["PYTHONNOUSERSITE"] == "1" and exported["PIP_REQUIRE_VIRTUALENV"] == "1"
    _install_real_numpy(env_dir)
    result = _verify(exported, broken_global, receipt, bin_dir)
    assert result.returncode == 0, result.stdout + result.stderr
    facts = json.loads(receipt.read_text())["verify"]
    assert facts["status"] == "pass"
    assert Path(facts["modules"]["numpy"]["file"]).resolve().is_relative_to(env_dir)
    assert facts["numpy_check"] == 499999500000.0
    assert facts["user_site_enabled"] is False


def test_broken_numpy_inside_the_environment_fails_with_paths_recorded(tmp_path, broken_global):
    env_dir, exported, bin_dir, receipt = _create(tmp_path, broken_global)
    # The observed runner failure: an empty numpy directory imports as a namespace package.
    (_site_packages(env_dir) / "numpy").mkdir()
    result = _verify(exported, broken_global, receipt, bin_dir)
    assert result.returncode == 1
    assert "namespace package" in result.stdout
    assert f"interpreter={exported['FORGE3D_ISOLATED_PYTHON']}" in result.stdout
    facts = json.loads(receipt.read_text())["verify"]
    assert facts["status"] == "fail"
    assert facts["python"] == exported["FORGE3D_ISOLATED_PYTHON"]
    assert facts["modules"]["numpy"]["file"] is None
    assert any("numpy" in path for path in facts["modules"]["numpy"]["path"])


def test_missing_numpy_inside_the_environment_fails(tmp_path, broken_global):
    _, exported, bin_dir, receipt = _create(tmp_path, broken_global)
    result = _verify(exported, broken_global, receipt, bin_dir)
    assert result.returncode == 1
    assert "numpy failed to import" in result.stdout


def test_a_rerun_with_the_same_key_rebuilds_the_environment(tmp_path, broken_global):
    env_dir, *_ = _create(tmp_path, broken_global)
    marker = _site_packages(env_dir) / "stale_marker.py"
    marker.write_text("", encoding="utf-8")
    again, *_ = _create(tmp_path, broken_global)
    assert again == env_dir and not marker.exists()


def test_shared_linux_builds_export_their_library_directory():
    facts = {"libdir": "/opt/py/3.10/lib", "shared": True}
    assert iso.loader_path_lines(facts, {}, "linux") == ["LD_LIBRARY_PATH=/opt/py/3.10/lib"]
    kept = {"LD_LIBRARY_PATH": "/usr/local/lib:/opt/py/3.10/lib"}
    assert iso.loader_path_lines(facts, kept, "linux") == ["LD_LIBRARY_PATH=/opt/py/3.10/lib:/usr/local/lib"]
    assert iso.loader_path_lines({**facts, "shared": False}, {}, "linux") == []
    assert iso.loader_path_lines({**facts, "libdir": None}, {}, "linux") == []
    assert iso.loader_path_lines(facts, {}, "win32") == []
    assert iso.loader_path_lines(facts, {}, "darwin") == []


def test_create_records_the_loader_facts_of_the_selected_interpreter(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in iso.LEAKY_VARIABLES}
    _, exported, _, receipt = _create(tmp_path, env)
    facts = json.loads(receipt.read_text())
    assert {"libdir", "shared"} <= set(facts)
    expected = iso.loader_path_lines(facts, env)
    assert [f"{name}={exported[name]}" for name in ("LD_LIBRARY_PATH",) if name in exported] == expected


@pytest.mark.parametrize("variable", iso.LEAKY_VARIABLES)
def test_inherited_python_path_variables_are_refused(tmp_path, variable):
    with pytest.raises(SystemExit, match=variable):
        iso.create(Path(sys.executable), tmp_path, "k", github_env=None, github_path=None,
                   receipt=None, env={variable: str(tmp_path)})


def test_verify_rejects_engine_sha_mismatch(monkeypatch, tmp_path):
    fake = type(sys)("forge3d")
    fake.anamnesis_engine_fingerprint = lambda: json.dumps({"git_sha": "b" * 40})
    monkeypatch.setitem(sys.modules, "forge3d", fake)
    assert iso.verify([], "a" * 40, tmp_path / "r.json") == 1
    facts = json.loads((tmp_path / "r.json").read_text())["verify"]
    assert any("differs" in problem for problem in facts["problems"])


# ---------------------------------------------------------------------------
# Workflow wiring: every self-hosted Python consumer uses the isolated action.
# ---------------------------------------------------------------------------

SELF_HOSTED_WORKFLOWS = ("ci.yml", "test-python-wheel.yml", "determinism-matrix.yml",
                         "certificate-refresh.yml")
ACTION = "./.github/actions/isolated-python"


def _workflow(name):
    return yaml.load((ROOT / ".github/workflows" / name).read_text(encoding="utf-8"),
                     Loader=yaml.BaseLoader)


def _self_hosted_jobs():
    for name in SELF_HOSTED_WORKFLOWS:
        for job_id, job in _workflow(name)["jobs"].items():
            if "self-hosted" in json.dumps(job.get("runs-on", "")) and "steps" in job:
                yield name, job_id, job


def test_isolated_action_exists_and_is_keyed_by_run_attempt_job_and_leg():
    action = yaml.load((ROOT / ".github/actions/isolated-python/action.yml").read_text(encoding="utf-8"),
                       Loader=yaml.BaseLoader)
    setup, create = action["runs"]["steps"]
    assert setup["uses"].startswith("actions/setup-python@")
    assert setup["with"]["update-environment"] == "false"
    key = create["env"]["ISOLATION_KEY"]
    for part in ("github.run_id", "github.run_attempt", "github.job", "inputs.leg"):
        assert part in key
    assert "scripts/ci_isolated_python.py\" create" in create["run"]


@pytest.mark.parametrize("workflow,job_id,job", list(_self_hosted_jobs()),
                         ids=lambda value: value if isinstance(value, str) else "")
def test_self_hosted_python_jobs_run_in_a_verified_isolated_environment(workflow, job_id, job):
    steps = job["steps"]
    text = [json.dumps(step) for step in steps]
    if ACCEPT_LEGACY_RELEASE_WORKFLOW and not any(step.get("uses") == ACTION for step in steps):
        # Phase one of the migration accepts the current structure unchanged.
        return
    assert not any(step.get("uses", "").startswith("actions/setup-python@") for step in steps), (
        f"{workflow}:{job_id} must select Python through {ACTION}")
    isolated = [i for i, step in enumerate(steps) if step.get("uses") == ACTION]
    assert len(isolated) == 1, f"{workflow}:{job_id} lacks the isolated Python action"
    checkout = next(i for i, step in enumerate(steps) if step.get("uses", "").startswith("actions/checkout@"))
    assert checkout < isolated[0]
    first_python = next(i for i, chunk in enumerate(text)
                        if i != isolated[0] and ("python " in chunk or "python -" in chunk
                                                 or '"shell": "python"' in chunk or "pip install" in chunk))
    assert isolated[0] < first_python, f"{workflow}:{job_id} runs Python before isolation"
    verify = [i for i, chunk in enumerate(text) if "ci_isolated_python.py verify" in chunk]
    assert verify, f"{workflow}:{job_id} never verifies the isolated environment"
    probes = [i for i, chunk in enumerate(text) if "terrain_ci_probe.py" in chunk]
    tests = [i for i, chunk in enumerate(text)
             if any(marker in chunk for marker in ("-m pytest", "ci_pytest_lane.py", "ci_required_nvidia_python"))]
    expensive = min(probes + tests, default=len(steps))
    assert verify[0] < expensive, f"{workflow}:{job_id} verifies only after expensive work starts"
