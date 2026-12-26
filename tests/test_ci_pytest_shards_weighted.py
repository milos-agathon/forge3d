"""Duration-weighted hosted/physical Python shards and their coverage verifier."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import ci_pytest_shards as cps
from tests._release_contract_migration import ACCEPT_LEGACY_RELEASE_WORKFLOW

ROOT = Path(os.environ.get("FORGE3D_CI_CONTRACT_ROOT", Path(__file__).resolve().parents[1]))


def test_without_weights_the_split_stays_round_robin():
    nodes = [f"t.py::test_{i:02d}" for i in range(7)]
    assert cps.partition(nodes, 2) == [nodes[0::2], nodes[1::2]]


def test_weighted_split_isolates_the_long_node_and_balances_the_rest():
    nodes = [f"t.py::test_{i:02d}" for i in range(10)]
    weights = {"t.py::test_03": 2000.0, **{n: 100.0 for n in nodes[5:]}}
    shards = cps.partition(nodes, 2, weights)
    assert sorted(n for s in shards for n in s) == sorted(nodes)
    assert not set(shards[0]) & set(shards[1])
    assert shards[0] == ["t.py::test_03"]  # the heaviest node goes alone to shard 1
    loads = [sum(weights.get(n, cps.DEFAULT_SECONDS) for n in s) for s in shards]
    assert loads == [2000.0, 500.0 + 4 * cps.DEFAULT_SECONDS]
    # Deterministic regardless of input order.
    assert cps.partition(list(reversed(nodes)), 2, weights) == shards


def _run_suite(tmp_path, weights_file, count=2, pinned=None):
    sample = tmp_path / "test_sample.py"
    sample.write_text("".join(f"def test_{i}(): pass\n" for i in range(9)), encoding="utf-8")
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\n", encoding="utf-8")
    reports = tmp_path / "reports"
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    for index in range(1, count + 1):
        checkout = reports / str(index)
        checkout.mkdir(parents=True)
        args = [sys.executable, "-m", "pytest", "-c", str(config), "--rootdir", str(tmp_path), str(sample),
                "-p", "scripts.ci_pytest_shards", f"--forge3d-hosted-shard={index}-of-{count}",
                f"--junitxml={cps.JUNIT}", "-q", "-p", "no:cacheprovider"]
        if weights_file:
            args.append(f"--forge3d-shard-weights={weights_file}")
        if pinned:
            args.append(f"--forge3d-pinned-shard={pinned}")
        run = subprocess.run(args, cwd=checkout, env=env, capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        collection = reports / f"{index}-collection"
        collection.mkdir()
        (checkout / cps.RECEIPT).rename(collection / cps.RECEIPT)
    return reports


def _receipts(reports):
    return sorted(reports.rglob(cps.RECEIPT))


def test_weighted_receipts_verify_and_record_their_weights(tmp_path):
    weights = tmp_path / "weights.json"
    weights.write_text(json.dumps({"schema": "forge3d-shard-weights/1",
                                   "seconds": {"test_sample.py::test_4": 300.0, "elsewhere.py::test_x": 9.0}}))
    reports = _run_suite(tmp_path, weights)
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    cps.verify_coverage(reports, [version])
    first, second = (json.loads(p.read_text()) for p in _receipts(reports))
    assert first["partition"] == second["partition"] == cps.WEIGHTED
    # Only collected nodes are recorded, so each receipt is self-contained.
    assert first["weights"] == second["weights"] == {"test_sample.py::test_4": 300.0}
    assert first["selected"] == ["test_sample.py::test_4"]


def test_verifier_rejects_mixed_modes_changed_weights_and_moved_nodes(tmp_path):
    weights = tmp_path / "weights.json"
    weights.write_text(json.dumps({"seconds": {"test_sample.py::test_4": 300.0}}))
    reports = _run_suite(tmp_path, weights)
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    path = _receipts(reports)[1]
    original = path.read_text()

    receipt = json.loads(original)
    receipt["weights"] = {"test_sample.py::test_4": 1.0}
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="different weights"):
        cps.verify_coverage(reports, [version])

    receipt = json.loads(original)
    receipt["partition"] = cps.ROUND_ROBIN
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="disagree on the partition"):
        cps.verify_coverage(reports, [version])

    # Nodes are accounted for, but not by the split the weights determine.
    receipt = json.loads(original)
    first_path = _receipts(reports)[0]
    first = json.loads(first_path.read_text())
    receipt["selected"], first["selected"] = first["selected"], receipt["selected"]
    path.write_text(json.dumps(receipt))
    first_path.write_text(json.dumps(first))
    with pytest.raises(ValueError):
        cps.verify_coverage(reports, [version])


def test_committed_weights_and_workflow_wiring():
    data = json.loads((ROOT / "tests/ci_shard_weights.json").read_text(encoding="utf-8"))
    assert data["schema"] == "forge3d-shard-weights/1" and "49004640038" in data["source"]
    seconds = data["seconds"]
    assert seconds and all(value >= 2.0 for value in seconds.values())
    # The 600-frame flythrough is the measured long pole that pinned one shard.
    assert seconds["tests/test_flythrough_popping.py::test_600_frame_streaming_flythrough_has_no_pop_or_crack"] > 1800
    assert all(node.startswith("tests/test_") and "::" in node for node in seconds)
    workflow = (ROOT / ".github/workflows/test-python-wheel.yml").read_text(encoding="utf-8")
    if "--forge3d-shard-weights=tests/ci_shard_weights.json" not in workflow:
        assert ACCEPT_LEGACY_RELEASE_WORKFLOW, "full runs must use the committed shard weights"
        # Core builds its own fixture inside pytest and has a different cost
        # distribution. The full Linux matrix alone uses these measurements.
        assert "--forge3d-hosted-shard={0}" in workflow
        assert workflow.count("--forge3d-shard-weights") == 1
        assert (
            "${{ matrix.shard != 'all' && runner.os == 'Linux' && inputs.prebuilt_vtpack && "
            "'--forge3d-shard-weights=tests/ci_linux_shard_weights.json' || '' }}"
        ) in workflow


def test_linux_weights_cover_slow_cases_without_dropping_new_nodes():
    path = ROOT / "tests/ci_linux_shard_weights.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "forge3d-shard-weights/1" and "Linux" in data["source"]
    weights = cps.load_weights(path)
    assert weights and all(key.startswith("tests/test_") and "::" in key for key in weights)
    assert all(value > 0 for value in weights.values())
    nodes = [*weights, "tests/test_future.py::test_new_case"]
    shards = cps.partition(nodes, 8, weights)
    assert all(shards)
    assert sorted(node for shard in shards for node in shard) == sorted(nodes)


def test_pinned_shard_keeps_the_recorded_nodes_when_tests_are_added():
    original = [f"t.py::test_{i:02d}" for i in range(12)]
    recorded = cps.partition(original, 4)[0]
    grown = sorted(original + ["a.py::test_new"])
    assert cps.partition(grown, 4)[0] != recorded  # round-robin shifts
    shards = cps.partition(grown, 4, pinned=set(recorded))
    assert shards[0] == recorded
    assert sorted(node for shard in shards for node in shard) == grown
    assert max(map(len, shards[1:])) - min(map(len, shards[1:])) <= 1
    for bad in ({"count": 1}, {"count": 4, "weights": {}}):
        with pytest.raises(ValueError, match="at least two shards and no weights"):
            cps.partition(grown, pinned=set(recorded), **bad)


def test_pinned_receipts_cover_the_suite_and_report_missing_nodes(tmp_path, capsys):
    recorded = ["test_sample.py::test_1", "test_sample.py::test_5", "test_sample.py::test_gone"]
    path = tmp_path / "pinned.json"
    path.write_text(json.dumps({"nodes": recorded}), encoding="utf-8")
    reports = _run_suite(tmp_path, None, count=4, pinned=path)
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    cps.verify_coverage(reports, [version], pinned=recorded)
    assert "2 of 3 recorded nodes; gone: ['test_sample.py::test_gone']" in capsys.readouterr().out
    receipts = [json.loads(p.read_text()) for p in _receipts(reports)]
    assert receipts[0]["selected"] == recorded[:2] and {r["partition"] for r in receipts} == {cps.PINNED}
    # The verifier follows the reviewed record, not what a receipt claims.
    with pytest.raises(ValueError, match="pinned to different nodes"):
        cps.verify_coverage(reports, [version], pinned=recorded[:2])
    receipts[0]["pinned_missing"] = []
    _receipts(reports)[0].write_text(json.dumps(receipts[0]))
    with pytest.raises(ValueError, match="pinned to different nodes"):
        cps.verify_coverage(reports, [version], pinned=recorded)


def test_committed_macos_record_is_the_original_failing_quarter():
    data = json.loads((ROOT / "tests/ci_macos_first_quarter.json").read_text(encoding="utf-8"))
    assert "job 150736812100 of run 49004640038" in data["source"]
    # 6456 selected tests, round-robin shard 1 of 4: 1375 passed, 209 skipped, 30 failed.
    assert len(data["nodes"]) == len(set(data["nodes"])) == 6456 // 4 == 1375 + 209 + 30
    assert data["nodes"] == sorted(data["nodes"])
    assert len(data["failed"]) == 30 and set(data["failed"]) <= set(data["nodes"])


def test_only_macos_full_runs_keep_the_recorded_quarter():
    workflow = (ROOT / ".github/workflows/test-python-wheel.yml").read_text(encoding="utf-8")
    if "--forge3d-pinned-shard" not in workflow:
        assert ACCEPT_LEGACY_RELEASE_WORKFLOW, "macOS full runs must keep the failing quarter reproducible"
        pytest.skip("legacy workflow: macOS shard not pinned yet")
    # macos-part is nonzero only for macOS full runs; every other leg is balanced by weights.
    assert workflow.count("(matrix.macos-part != 0 && '--forge3d-pinned-shard=tests/ci_macos_first_quarter.json' "
                          "|| '--forge3d-shard-weights=tests/ci_shard_weights.json')") == 1
    assert workflow.count("--forge3d-pinned-shard") == 1
