"""Prove a workflow contract change can land in the order CI Preflight requires.

CI Preflight runs the workflow contract tests from the protected base branch
against the candidate tree. A change to a workflow and to its contracts must
therefore land in two steps (see ``tests/_release_contract_migration.py``):

* phase one: the new contracts with ``ACCEPT_LEGACY_RELEASE_WORKFLOW = True`` and
  the base workflows. These contracts must accept the base workflows and the
  proposed workflows.
* phase two: the proposed workflows with the switch ``False``. These contracts
  must accept the proposed workflows and reject the base workflows, which shows
  the obsolete alternative is really gone.

The script materialises the base, phase-one and candidate trees in a scratch
directory and runs the selected tests in a fresh process for each pairing, each
from its own tree with ``FORGE3D_CI_CONTRACT_ROOT`` pointing at the judged tree.
Nothing in the repository is modified.
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREE_PATHS = (".github", "scripts", "tests", "pyproject.toml", "Cargo.toml", ".cargo",
              "docs/censor-validation-policy.md")
PREFLIGHT_TESTS = (
    "tests/test_assert_junit_zero_skips.py",
    "tests/test_ci_cost_controls.py",
    "tests/test_ci_lfs_fanout.py",
    "tests/test_determinism_matrix.py",
)
RELEASE_TESTS = (
    "tests/test_ci_isolated_python.py",
    "tests/test_ci_gpu_reservation.py",
    "tests/test_release_bundle.py",
    "tests/test_release_publish_workflow.py",
    "tests/test_release_full_ci.py",
    "tests/test_ci_memory_trace.py",
    "tests/test_ci_pytest_shards_routing.py",
    "tests/test_ci_pytest_shards_weighted.py",
    "tests/test_release_rehearsal.py",
    # The checker's trees hold no src/ or python/: select the workflow tests only.
    "tests/test_no_silent_degradation.py::test_e_anamnesis_physical_jobs_are_acceptance_scoped_honestly",
    "tests/test_no_silent_degradation.py::test_f_pr_core_is_lightweight_and_full_profiles_are_acceptance_only",
    "tests/test_anamnesis_p1.py::test_p1_portability_and_production_lanes_fail_closed",
    "tests/test_globe_floating_origin.py::test_orbis_ci_contract_is_lfs_restored_zero_skip_and_evidence_bound",
    "tests/test_anamnesis_inertness.py::test_native_recompute_control_is_required_on_physical_gpu_ci",
    "tests/test_f3dz_ci_contract.py",
)
DESELECT = "not determinism_record_persists_strict_adapter_identity"
SWITCH = "ACCEPT_LEGACY_RELEASE_WORKFLOW = False"


def export_ref(ref: str, destination: Path) -> None:
    archive = subprocess.run(["git", "archive", "--format=tar", ref, "--", *TREE_PATHS],
                             cwd=ROOT, check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(destination, filter="data")


def copy_working_tree(destination: Path) -> None:
    for rel in TREE_PATHS:
        source = ROOT / rel
        if source.is_dir():
            shutil.copytree(source, destination / rel, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        elif source.is_file():
            (destination / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination / rel)


def phase_one(base: Path, candidate: Path, destination: Path) -> None:
    """Base workflows plus the candidate's contracts with the legacy switch on.

    New composite actions land in phase one too: no base workflow uses them yet,
    and the phase-two workflows need them present on the base branch.
    """
    shutil.copytree(base, destination)
    for rel in ("tests", "scripts", ".github/actions"):
        if (candidate / rel).is_dir():
            shutil.copytree(candidate / rel, destination / rel, dirs_exist_ok=True)
    switch = destination / "tests" / "_release_contract_migration.py"
    text = switch.read_text(encoding="utf-8")
    if SWITCH not in text:
        raise SystemExit(f"{switch} does not contain {SWITCH!r}")
    switch.write_text(text.replace(SWITCH, "ACCEPT_LEGACY_RELEASE_WORKFLOW = True"), encoding="utf-8")


def commit_tree(tree: Path) -> None:
    """Preflight checks out real commits; some contracts read ``git ls-files``."""
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    for command in (["init", "-q", "-b", "main"], ["add", "-A"],
                    ["-c", "user.name=Contract Check", "-c", "user.email=check@example.invalid",
                     "commit", "-qm", f"{tree.name} tree"]):
        subprocess.run(["git", *command], cwd=tree, env=env, check=True, capture_output=True)


def run(tests_tree: Path, judged: Path, tests: list[str]) -> int:
    present = [test for test in tests if (tests_tree / test.split("::", 1)[0]).is_file()]
    env = {**os.environ, "FORGE3D_NO_BOOTSTRAP": "1", "FORGE3D_CI_CONTRACT_ROOT": str(judged),
           "PYTHONPATH": str(tests_tree)}
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                             "--rootdir", str(tests_tree), "-c", str(tests_tree / "pyproject.toml"),
                             "-k", DESELECT, *present], cwd=tests_tree, env=env,
                            capture_output=True, text=True)
    last = (result.stdout.strip().splitlines() or ["(no output)"])[-1]
    print(f"  tests from {tests_tree.name:<10} judging {judged.name:<10} -> exit {result.returncode}: {last}")
    return result.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-ref", default="origin/main")
    parser.add_argument("--tests", nargs="*", default=[*PREFLIGHT_TESTS, *RELEASE_TESTS])
    parser.add_argument("--keep", type=Path, help="Keep the materialised trees here")
    args = parser.parse_args(argv)

    scratch = Path(tempfile.mkdtemp(prefix="contract-migration-")) if args.keep is None else args.keep
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        base, candidate, phase = scratch / "base", scratch / "candidate", scratch / "phase-one"
        export_ref(args.base_ref, base)
        copy_working_tree(candidate)
        phase_one(base, candidate, phase)
        for tree in (base, candidate, phase):
            commit_tree(tree)
        print(f"Contract migration check against {args.base_ref}")
        checks = [
            ("phase one accepts the current workflows", phase, phase, True),
            ("phase one accepts the proposed workflows", phase, candidate, True),
            ("final contracts accept the proposed workflows", candidate, candidate, True),
            ("final contracts reject the obsolete workflows", candidate, base, False),
        ]
        failed = False
        for label, tests_tree, judged, expect_pass in checks:
            print(f"- {label}")
            code = run(tests_tree, judged, list(args.tests))
            if (code == 0) is not expect_pass:
                print(f"::error::{label}: expected {'pass' if expect_pass else 'failure'}, got exit {code}")
                failed = True
        print("Contract migration order: " + ("FAILED" if failed else "OK"))
        return 1 if failed else 0
    finally:
        if args.keep is None:
            shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
