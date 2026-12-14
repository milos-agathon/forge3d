"""P1.4 hosted/physical routing of the Windows suite and its verifier."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from tests._release_contract_migration import ACCEPT_LEGACY_RELEASE_WORKFLOW
import yaml

from scripts import ci_pytest_shards as cps

ROOT = Path(os.environ.get("FORGE3D_CI_CONTRACT_ROOT", Path(__file__).resolve().parents[1]))
NODES = [f"test_sample.py::test_{i}" for i in range(9)]
CPU_ONLY = NODES[:3]
PY = f"{sys.version_info[0]}.{sys.version_info[1]}"


def _allowlist(tmp_path, nodes=CPU_ONLY, enabled=True, runs=2):
    data = {"enabled": enabled, "nodes": list(nodes),
            "evidence": [{"run": 100 + i, "equivalent": True, "physical_minutes_reference": 63.0,
                          "physical_minutes_split": 51.0} for i in range(runs)]}
    path = tmp_path / "allowlist.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path, data


def _run(tmp_path, allowlist, route, count=2, skip=()):
    sample = tmp_path / "test_sample.py"
    sample.write_text("import pytest\n" + "".join(
        f"def test_{i}():\n    {'pytest.skip(\"no\")' if f'test_sample.py::test_{i}' in skip else 'pass'}\n"
        for i in range(9)), encoding="utf-8")
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\n", encoding="utf-8")
    reports = tmp_path / "reports"
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    for index in range(1, count + 1):
        name = f"python-full-Windows-{PY}-{route}-{index}-of-{count}"
        checkout = reports / name
        checkout.mkdir(parents=True)
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "-c", str(config), "--rootdir", str(tmp_path), str(sample),
             "-p", "scripts.ci_pytest_shards", f"--forge3d-hosted-shard={index}-of-{count}",
             f"--forge3d-route={route}", f"--forge3d-hosted-allowlist={allowlist}",
             f"--junitxml={cps.JUNIT}", "-q", "-p", "no:cacheprovider"],
            cwd=checkout, env=env, capture_output=True, text=True, timeout=120)
        if run.returncode not in (0, 5):
            return run
        collection = reports / f"{name}-collection"
        collection.mkdir()
        (checkout / cps.RECEIPT).rename(collection / cps.RECEIPT)
    return reports


def test_split_refuses_to_run_without_enablement_and_evidence(tmp_path):
    for enabled, runs, reason in ((False, 2, "not enabled"), (True, 1, "1 of 2 equivalent runs")):
        path, _ = _allowlist(tmp_path, enabled=enabled, runs=runs)
        run = _run(tmp_path, path, cps.HOSTED)
        assert isinstance(run, subprocess.CompletedProcess)
        assert reason in run.stdout + run.stderr
        shutil.rmtree(tmp_path / "reports", ignore_errors=True)


def test_committed_allowlist_keeps_original_routing_until_proven():
    allowlist = cps.load_allowlist(ROOT / "tests" / "ci_hosted_allowlist.json")
    assert cps.split_problems(allowlist)  # disabled: every test stays physical


def test_routes_are_disjoint_and_union_equals_reference(tmp_path):
    path, data = _allowlist(tmp_path)
    _run(tmp_path, path, cps.HOSTED, count=1)
    _run(tmp_path, path, cps.PHYSICAL)
    cps.verify_coverage(tmp_path / "reports", [PY], allowlist=data)
    receipts = [json.loads(p.read_text()) for p in (tmp_path / "reports").rglob(cps.RECEIPT)]
    hosted = {n for r in receipts if r["route"] == cps.HOSTED for n in r["selected"]}
    physical = {n for r in receipts if r["route"] == cps.PHYSICAL for n in r["selected"]}
    assert hosted == set(CPU_ONLY) and physical == set(NODES) - set(CPU_ONLY)
    assert {r["reference_count"] for r in receipts} == {9}


def _mutate(reports, route, change):
    for path in reports.rglob(cps.RECEIPT):
        receipt = json.loads(path.read_text())
        if receipt["route"] == route:
            change(receipt)
            path.write_text(json.dumps(receipt))
            return


@pytest.mark.parametrize("case", ["missing_route", "different_allowlist", "misrouted", "skipped_required",
                                  "no_physical", "reference_mismatch"])
def test_verifier_rejects_broken_splits(tmp_path, case):
    path, data = _allowlist(tmp_path)
    if case == "skipped_required":
        _run(tmp_path, path, cps.HOSTED, count=1, skip={CPU_ONLY[0]})
    elif case == "no_physical":
        path, data = _allowlist(tmp_path, nodes=NODES)
        _run(tmp_path, path, cps.HOSTED, count=1)
    else:
        _run(tmp_path, path, cps.HOSTED, count=1)
    reports = tmp_path / "reports"
    if case != "missing_route":
        if case == "no_physical":
            # A physical leg with nothing to run cannot even produce a receipt;
            # synthesize the empty route to prove the verifier rejects it.
            hosted = json.loads(next(reports.rglob(cps.RECEIPT)).read_text())
            empty = dict(hosted, route=cps.PHYSICAL, selected=[], eligible_count=0,
                         eligible_sha256=cps._digest([]))
            directory = reports / f"python-full-Windows-{PY}-physical-1-of-1"
            directory.mkdir()
            (directory / cps.JUNIT).write_text("<testsuites><testsuite/></testsuites>")
            (reports / f"python-full-Windows-{PY}-physical-1-of-1-collection").mkdir()
            (reports / f"python-full-Windows-{PY}-physical-1-of-1-collection" / cps.RECEIPT).write_text(json.dumps(empty))
        else:
            _run(tmp_path, path, cps.PHYSICAL)
    if case == "different_allowlist":
        data = dict(data, nodes=CPU_ONLY[:2])
    if case == "misrouted":
        data = dict(data, nodes=[CPU_ONLY[0], CPU_ONLY[1], NODES[5]])
        for p in reports.rglob(cps.RECEIPT):
            receipt = json.loads(p.read_text())
            receipt["allowlist_sha256"] = cps.allowlist_digest(data["nodes"])
            p.write_text(json.dumps(receipt))
    if case == "reference_mismatch":
        _mutate(reports, cps.PHYSICAL, lambda r: r.update(reference_count=10))
    reasons = {"missing_route": "a split needs both hosted and physical receipts",
               "different_allowlist": "different allowlist than the reviewed one",
               "misrouted": "misrouted nodes",
               "skipped_required": "skipped hosted cases that must run",
               "no_physical": "retains no physical tests|JUnit outcomes do not match",
               "reference_mismatch": "disagree on the reference inventory"}
    with pytest.raises(ValueError, match=reasons[case]):
        cps.verify_coverage(reports, [PY], allowlist=data)


def test_timings_map_junit_back_to_node_ids(tmp_path):
    report = tmp_path / "python-full-Windows-3.13-1-of-2"
    report.mkdir()
    (report / cps.JUNIT).write_text(
        '<testsuites><testsuite>'
        '<testcase classname="tests.test_flythrough_popping" name="test_600[a]" time="2061.5"/>'
        '<testcase classname="tests.test_a.TestB" name="test_c" time="1.25"/>'
        '</testsuite></testsuites>', encoding="utf-8")
    timings = cps.collect_timings([tmp_path])
    assert timings["versions"]["3.13"] == {"tests/test_a.py::TestB::test_c": 1.25,
                                            "tests/test_flythrough_popping.py::test_600[a]": 2061.5}
    assert timings["totals_minutes"]["3.13"] == round(2062.75 / 60, 1)


def test_lone_physical_route_passes_per_shard_checks_but_not_the_split_verifier(tmp_path):
    path, data = _allowlist(tmp_path)
    _run(tmp_path, path, cps.PHYSICAL)
    cps.verify_coverage(tmp_path / "reports", [PY], allowlist=data)  # base-pinned verifier
    with pytest.raises(ValueError, match="needs both hosted and physical"):
        cps.verify_coverage(tmp_path / "reports", [PY], allowlist=data, require_split=True)


def test_workflow_routes_only_behind_the_split_variable():
    workflow = yaml.safe_load((ROOT / ".github/workflows/test-python-wheel.yml").read_text(encoding="utf-8"))
    jobs = workflow["jobs"]
    if "test-hosted-split" not in jobs:
        assert ACCEPT_LEGACY_RELEASE_WORKFLOW, "the Windows matrix needs the reviewed hosted split"
        pytest.skip("legacy workflow: hosted/physical routing not wired yet")
    gate = "vars.FORGE3D_HOSTED_SPLIT == '1'"
    physical = jobs["test"]
    run = next(step for step in physical["steps"] if step.get("name") == "Run full default Python lane")["run"]
    assert f"inputs.physical_windows_gpu && {gate} && '--forge3d-route=physical'" in run
    hosted = jobs["test-hosted-split"]
    assert gate in hosted["if"] and "inputs.physical_windows_gpu" in hosted["if"]
    assert hosted["runs-on"] == "${{ inputs.runner }}"
    hosted_run = next(step for step in hosted["steps"] if step.get("name") == "Run full default Python lane")["run"]
    assert "--forge3d-route=hosted" in hosted_run
    # The hosted leg never claims physical evidence, and its artifacts stay out
    # of the base-pinned physical verifier's download pattern.
    names = [step.get("name") for step in hosted["steps"]]
    assert "Require physical NVIDIA Vulkan terrain adapter" not in names
    assert "Configure physical Windows acceptance" not in names
    uploads = [step["with"]["name"] for step in hosted["steps"] if step.get("uses", "").startswith("actions/upload")]
    assert uploads and all("-of-" not in name for name in uploads)
    verify = jobs["verify-hosted-split"]
    assert gate in verify["if"] and verify["needs"] == ["test", "test-hosted-split"]
    assert "ci_pytest_shards.py split" in verify["steps"][-1]["run"]
