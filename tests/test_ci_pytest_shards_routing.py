"""P1.4 hosted/physical routing of the Windows suite and its verifier."""
from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
from functools import cache
from pathlib import Path

import pytest
from tests._release_contract_migration import ACCEPT_LEGACY_RELEASE_WORKFLOW
import yaml

from scripts import ci_pytest_shards as cps
from scripts.ci_required_nvidia_python import REQUIRED_CASES

ROOT = Path(os.environ.get("FORGE3D_CI_CONTRACT_ROOT", Path(__file__).resolve().parents[1]))
NODES = [f"test_sample.py::test_{i}" for i in range(9)]
CPU_ONLY = NODES[:3]
GPU_ENTRY_POINTS = {"Scene", "device_probe", "TerrainRenderer", "Session"}
PY = f"{sys.version_info[0]}.{sys.version_info[1]}"


def _evidence(run, nodes, **changes):
    version = {"equivalent": True, "reference_sha256": "a" * 64, "physical_minutes_reference": 63.0,
               "physical_minutes_split": 51.0} | changes
    return {"run": run, "allowlist_sha256": cps.allowlist_digest(list(nodes)),
            "versions": {v: dict(version) for v in cps.SPLIT_VERSIONS}}


def _allowlist(tmp_path, nodes=CPU_ONLY, enabled=True, runs=2):
    data = {"enabled": enabled, "nodes": list(nodes),
            "evidence": [_evidence(100 + i, nodes) for i in range(runs)]}
    path = tmp_path / "allowlist.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path, data


def _run(tmp_path, allowlist, route, count=2, skip=(), trial=False):
    sample = tmp_path / "test_sample.py"
    # No backslash inside an f-string expression: that is a syntax error before Python 3.12.
    bodies = ["pytest.skip('no')" if node in skip else "pass" for node in NODES]
    sample.write_text("import pytest\n" + "".join(
        f"def test_{i}():\n    {body}\n" for i, body in enumerate(bodies)), encoding="utf-8")
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\n", encoding="utf-8")
    reports = tmp_path / "reports"
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    for index in range(1, count + 1):
        name = f"python-full-Windows-{PY}-{route or 'reference'}-{index}-of-{count}"
        checkout = reports / name
        checkout.mkdir(parents=True)
        run = subprocess.run(
            [sys.executable, "-m", "pytest", "-c", str(config), "--rootdir", str(tmp_path), str(sample),
             "-p", "scripts.ci_pytest_shards", f"--forge3d-hosted-shard={index}-of-{count}",
             *([f"--forge3d-route={route}"] if route else []), *(["--forge3d-trial"] if trial else []),
             f"--forge3d-hosted-allowlist={allowlist}",
             f"--junitxml={cps.JUNIT}", "-q", "-p", "no:cacheprovider"],
            cwd=checkout, env=env, capture_output=True, text=True, timeout=120)
        if run.returncode not in (0, 5):
            return run
        collection = reports / f"{name}-collection"
        collection.mkdir()
        (checkout / cps.RECEIPT).rename(collection / cps.RECEIPT)
    return reports


@pytest.fixture(scope="module")
def route_reports(tmp_path_factory):
    """Run each real plugin configuration once, then give each case its own files."""

    @cache
    def generate(allowlist_bytes, route, count, skip, trial):
        root = tmp_path_factory.mktemp("route")
        allowlist = root / "allowlist.json"
        allowlist.write_bytes(allowlist_bytes)
        reports = _run(root, allowlist, route, count, skip, trial)
        assert reports == root / "reports"
        return reports

    def copy_to(tmp_path, allowlist, route, count=2, skip=(), trial=False):
        source = generate(allowlist.read_bytes(), route, count, frozenset(skip), trial)
        reports = tmp_path / "reports"
        for directory in source.iterdir():
            shutil.copytree(directory, reports / directory.name)
        return reports

    return copy_to


def test_split_refuses_to_run_without_enablement_and_evidence(tmp_path):
    for enabled, runs, reason in ((False, 2, "not enabled"), (True, 1, "1 of 2 equivalent runs")):
        path, _ = _allowlist(tmp_path, enabled=enabled, runs=runs)
        run = _run(tmp_path, path, cps.HOSTED)
        assert isinstance(run, subprocess.CompletedProcess)
        assert reason in run.stdout + run.stderr
        shutil.rmtree(tmp_path / "reports", ignore_errors=True)


def test_split_evidence_needs_two_distinct_complete_measured_runs():
    def problems(*evidence):
        return cps.split_problems({"enabled": True, "nodes": CPU_ONLY, "evidence": list(evidence)})

    good = _evidence(1, CPU_ONLY)
    assert problems(good, _evidence(2, CPU_ONLY)) == []
    assert problems(good, good)  # one run listed twice
    missing = _evidence(2, CPU_ONLY)
    del missing["versions"]["3.10"]
    for bad in (missing, _evidence(2, NODES[:2]), _evidence(2, CPU_ONLY, equivalent=False),
                _evidence(2, CPU_ONLY, reference_sha256=""), _evidence(2, CPU_ONLY, physical_minutes_split=63.0),
                _evidence(2, CPU_ONLY, physical_minutes_split=0), {"run": 2, "equivalent": True}):
        assert problems(good, bad), bad


def test_committed_allowlist_keeps_original_routing_until_proven():
    allowlist = cps.load_allowlist(ROOT / "tests" / "ci_hosted_allowlist.json")
    problems = cps.split_problems(allowlist)
    if allowlist["enabled"]:
        assert not problems, problems
    else:
        assert "allowlist is not enabled" in problems


def test_committed_allowlist_names_no_physical_gpu_test():
    nodes = cps.load_allowlist(ROOT / "tests" / "ci_hosted_allowlist.json")["nodes"]
    required = {case.split("[")[0] for case in REQUIRED_CASES}
    for node in nodes:
        path, _, name = node.split("[")[0].partition("::")
        assert f"{path}::{name}" not in required, f"{node} is a required NVIDIA case"
        tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        functions = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}
        # Follow local helpers: a test is physical when anything it calls opens a device.
        reached, queue = set(), [name]
        while queue:
            current = queue.pop()
            if current in reached or current not in functions:
                continue
            reached.add(current)
            used = {n.id for n in ast.walk(functions[current]) if isinstance(n, ast.Name)}
            used |= {n.attr for n in ast.walk(functions[current]) if isinstance(n, ast.Attribute)}
            assert not used & GPU_ENTRY_POINTS, f"{node} uses {sorted(used & GPU_ENTRY_POINTS)} in {current}"
            queue += used


def test_routes_are_disjoint_and_union_equals_reference(tmp_path, route_reports):
    path, data = _allowlist(tmp_path)
    route_reports(tmp_path, path, cps.HOSTED, count=1)
    reports = route_reports(tmp_path, path, cps.PHYSICAL)
    cps.verify_coverage(reports, [PY], allowlist=data)
    receipts = [json.loads(p.read_text()) for p in reports.rglob(cps.RECEIPT)]
    hosted = {n for r in receipts if r["route"] == cps.HOSTED for n in r["selected"]}
    physical = {n for r in receipts if r["route"] == cps.PHYSICAL for n in r["selected"]}
    assert hosted == set(CPU_ONLY) and physical == set(NODES) - set(CPU_ONLY)
    assert {r["reference_count"] for r in receipts} == {9}


def _mutate(reports, route, change):
    for path in reports.rglob(cps.RECEIPT):
        receipt = json.loads(path.read_text())
        if receipt.get("route") == route:
            change(receipt)
            path.write_text(json.dumps(receipt))
            return


@pytest.mark.parametrize("case", ["missing_route", "different_allowlist", "misrouted", "skipped_required",
                                  "no_physical", "reference_mismatch"])
def test_verifier_rejects_broken_splits(tmp_path, case, route_reports):
    path, data = _allowlist(tmp_path, nodes=NODES if case == "no_physical" else CPU_ONLY)
    skip = {CPU_ONLY[0]} if case == "skipped_required" else ()
    reports = route_reports(tmp_path, path, cps.HOSTED, count=1, skip=skip)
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
            route_reports(tmp_path, path, cps.PHYSICAL)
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


def _set_times(reports, **changes):
    """Give every case a fixed duration; ``changes`` maps a route fragment to other seconds."""
    for path in reports.glob(f"*/{cps.JUNIT}"):
        seconds = next((value for part, value in changes.items() if f"-{part}-" in path.parent.name), 60.0)
        tree = cps.ElementTree.parse(path)
        for case in tree.iter("testcase"):
            case.set("time", str(seconds))
        tree.write(path)


def _trial(tmp_path, route_reports, *, skip=()):
    path, data = _allowlist(tmp_path, enabled=False, runs=0)
    route_reports(tmp_path, path, None)
    reports = route_reports(tmp_path, path, cps.HOSTED, count=1, trial=True, skip=skip)
    _set_times(reports, hosted=30.0)
    return reports, data


def test_trial_produces_the_evidence_the_split_requires(tmp_path, monkeypatch, route_reports):
    # This interpreter stands in for all four; _proves_split still requires every version.
    monkeypatch.setattr(cps, "SPLIT_VERSIONS", (PY,))
    reports, data = _trial(tmp_path, route_reports)
    record = cps.compare_trial(reports, [PY], 4711, allowlist=data)
    assert record["run"] == 4711 and record["allowlist_sha256"] == cps.allowlist_digest(CPU_ONLY)
    assert record["versions"][PY] == {
        "equivalent": True, "reference_sha256": cps._digest(NODES), "physical_minutes_reference": 9.0,
        "physical_minutes_split": 6.0, "hosted_minutes": 1.5}
    # Two such runs, and nothing less, enable the reviewed split.
    assert cps.split_problems({**data, "enabled": True, "evidence": [record]})
    assert cps.split_problems({**data, "enabled": True, "evidence": [record, {**record, "run": 4712}]}) == []
    # A trial is never coverage, and the physical reference alone still is.
    with pytest.raises(ValueError, match="not suite coverage"):
        cps.verify_coverage(reports, [PY], allowlist=data)
    for directory in reports.glob("*-hosted-*"):
        shutil.rmtree(directory)
    cps.verify_coverage(reports, [PY], allowlist=data)


def test_trial_evidence_needs_every_python_version(tmp_path, route_reports):
    reports, data = _trial(tmp_path, route_reports)
    with pytest.raises(ValueError, match="every required Python version"):
        cps.compare_trial(reports, [PY], 1, allowlist=data)


@pytest.mark.parametrize("case", ["hosted_skip", "physical_failure", "other_inventory", "other_allowlist",
                                  "no_reference", "not_a_trial", "nothing_saved"])
def test_trial_rejects_incomparable_runs(tmp_path, monkeypatch, case, route_reports):
    monkeypatch.setattr(cps, "SPLIT_VERSIONS", (PY,))
    skip = {CPU_ONLY[0]} if case == "hosted_skip" else ()
    reports, data = _trial(tmp_path, route_reports, skip=skip)
    if case == "physical_failure":
        for path in reports.glob(f"*-reference-*/{cps.JUNIT}"):
            tree = cps.ElementTree.parse(path)
            for item in tree.iter("testcase"):
                if item.get("name") == "test_0":
                    cps.ElementTree.SubElement(item, "failure")
            tree.write(path)
    elif case == "other_inventory":
        _mutate(reports, cps.HOSTED, lambda r: r.update(reference_sha256="0" * 64))
    elif case == "other_allowlist":
        data = dict(data, nodes=CPU_ONLY[:2])
    elif case == "no_reference":
        for directory in reports.glob("*-reference-*"):
            shutil.rmtree(directory)
    elif case == "not_a_trial":
        _mutate(reports, cps.HOSTED, lambda r: r.pop("trial"))
    elif case == "nothing_saved":
        _set_times(reports, reference=0.0)
    reasons = {"hosted_skip": "skipped hosted cases", "physical_failure": "not equivalent passes",
               "other_inventory": "different inventories", "other_allowlist": "different allowlist",
               "no_reference": "needs the complete physical reference", "not_a_trial": "not from a trial",
               "nothing_saved": "does not show reduced physical time"}
    with pytest.raises(ValueError, match=reasons[case]):
        cps.compare_trial(reports, [PY], 1, allowlist=data)


def test_trial_never_reduces_the_physical_route(tmp_path):
    path, _ = _allowlist(tmp_path, enabled=False, runs=0)
    for route in (cps.PHYSICAL, None):
        run = _run(tmp_path, path, route, trial=True)
        assert isinstance(run, subprocess.CompletedProcess)
        assert "physical hardware keeps the complete suite" in run.stdout + run.stderr
        shutil.rmtree(tmp_path / "reports", ignore_errors=True)


def test_lone_physical_route_passes_per_shard_checks_but_not_the_split_verifier(tmp_path, route_reports):
    path, data = _allowlist(tmp_path)
    reports = route_reports(tmp_path, path, cps.PHYSICAL)
    cps.verify_coverage(reports, [PY], allowlist=data)  # base-pinned verifier
    with pytest.raises(ValueError, match="needs both hosted and physical"):
        cps.verify_coverage(reports, [PY], allowlist=data, require_split=True)


def test_workflow_trial_keeps_the_physical_suite_and_identical_fixtures():
    jobs = yaml.safe_load((ROOT / ".github/workflows/test-python-wheel.yml").read_text(encoding="utf-8"))["jobs"]
    if "verify-hosted-trial" not in jobs:
        assert ACCEPT_LEGACY_RELEASE_WORKFLOW, "the hosted split needs a trial that can collect its evidence"
        pytest.skip("legacy workflow: hosted trial not wired yet")
    trial = "vars.FORGE3D_HOSTED_SPLIT == 'trial'"
    physical, hosted, verify = jobs["test"], jobs["test-hosted-split"], jobs["verify-hosted-trial"]
    assert "'trial'" not in json.dumps(physical)  # a trial never changes the physical job
    assert trial in hosted["if"] and trial in verify["if"]
    assert "vars.FORGE3D_HOSTED_SPLIT == '1'" not in verify["if"]
    assert hosted["continue-on-error"] == "${{ " + trial + " }}"  # strict once the split is real
    run = next(s for s in hosted["steps"] if s.get("name") == "Run full default Python lane")["run"]
    assert "${{ " + trial + " && '--forge3d-trial' || '' }}" in run
    assert verify["needs"] == ["test", "test-hosted-split"]
    assert any("ci_pytest_shards.py trial" in s.get("run", "") and '"$GITHUB_RUN_ID"' in s["run"]
               for s in verify["steps"])
    # Same wheel, fixtures, tools and dependencies, except the steps that claim physical hardware.
    physical_only = {"Recheck the GPU lease on a rerun", "Configure physical Windows acceptance",
                     "Require physical NVIDIA Vulkan terrain adapter", "Retain physical Windows adapter evidence"}
    different = {"Run full default Python lane", "Upload full Python timing and skip evidence",
                 "Upload Python collection receipt"}
    def shared(job):
        return [s for s in job["steps"] if s.get("name") not in physical_only | different]
    assert shared(physical) == shared(hosted)
    assert "Restore Python TIFF fixtures" in [s.get("name") for s in shared(hosted)]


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
