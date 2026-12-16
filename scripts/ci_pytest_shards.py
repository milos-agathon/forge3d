"""Partition the selected pytest node IDs and verify hosted CI shard coverage.

Routing (P1.4): with ``--forge3d-route=hosted|physical`` and the reviewed
allowlist, the collected Windows inventory (the reference set) is split before
sharding. Allowlisted CPU-only nodes run on a hosted runner and everything else
stays on physical hardware. The verifier proves the two sets are disjoint and
that their union is the reference set for every Python version. The split stays
off until the allowlist records two equivalent runs that reduced physical time.
A trial collects that evidence without changing the physical route: the hosted
runner repeats the allowlisted nodes (``--forge3d-route=hosted --forge3d-trial``)
while the physical shards still run the complete reference inventory.

Pinning (P0.5c): ``--forge3d-pinned-shard=PATH`` keeps the node IDs recorded in
PATH together as shard 1, so a known failing shard can be reproduced after new
tests shift the round-robin split.

    python scripts/ci_pytest_shards.py DIR '["3.11", ...]'        verify receipts
    python scripts/ci_pytest_shards.py split DIR '["3.11", ...]'  require both routes
    python scripts/ci_pytest_shards.py trial DIR '["3.11", ...]' RUN_ID OUT.json
                                                                  compare a trial, write its evidence
    python scripts/ci_pytest_shards.py timings OUT.json DIR...     per-node seconds
"""

from __future__ import annotations

from collections import Counter
import hashlib
import heapq
import json
from pathlib import Path
import sys
from xml.etree import ElementTree


RECEIPT = "python-full-shard.json"
JUNIT = "python-full-junit.xml"
ROUND_ROBIN = "round-robin"
WEIGHTED = "weighted-v1"
PINNED = "pinned-v1"
# Seconds assumed for a node the weights file does not list (most nodes take
# well under a second; the file lists only measured slow nodes).
DEFAULT_SECONDS = 0.2
HOSTED = "hosted"
PHYSICAL = "physical"
ALLOWLIST = Path(__file__).resolve().parents[1] / "tests" / "ci_hosted_allowlist.json"
PINNED_NODES = Path(__file__).resolve().parents[1] / "tests" / "ci_macos_first_quarter.json"
SPLIT_VERSIONS = ("3.10", "3.11", "3.12", "3.13")
# Evidence needed before the split may run: equivalent results to the original
# routing, with less physical time, in this many runs.
REQUIRED_EVIDENCE_RUNS = 2


def _digest(node_ids: list[str]) -> str:
    encoded = json.dumps(sorted(node_ids), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _weights_digest(weights: dict[str, float]) -> str:
    encoded = json.dumps(weights, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def partition(node_ids: list[str], count: int, weights: dict[str, float] | None = None,
              pinned: set[str] | None = None) -> list[list[str]]:
    """Split sorted node IDs into ``count`` shards.

    Without weights this is the historical round-robin split. With weights it
    is a deterministic longest-first balance: nodes in descending measured
    seconds (ties by ID) go to the currently lightest shard (ties by index).
    With pinned nodes, shard 1 is exactly those nodes and the others are split
    round-robin over the remaining shards.
    """
    ordered = sorted(node_ids)
    if pinned is not None:
        if weights is not None or count < 2:
            raise ValueError("a pinned shard needs at least two shards and no weights")
        rest = [node for node in ordered if node not in pinned]
        return [[node for node in ordered if node in pinned],
                *(rest[index::count - 1] for index in range(count - 1))]
    if weights is None:
        return [ordered[index::count] for index in range(count)]
    shards: list[list[str]] = [[] for _ in range(count)]
    heap = [(0.0, index) for index in range(count)]
    for node in sorted(ordered, key=lambda n: (-weights.get(n, DEFAULT_SECONDS), n)):
        load, index = heapq.heappop(heap)
        shards[index].append(node)
        heapq.heappush(heap, (load + weights.get(node, DEFAULT_SECONDS), index))
    return [sorted(shard) for shard in shards]


def load_weights(path: str | Path) -> dict[str, float]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    seconds = data["seconds"] if "seconds" in data else data
    return {str(node): float(value) for node, value in seconds.items()}


def load_pinned(path: str | Path = PINNED_NODES) -> list[str]:
    nodes = json.loads(Path(path).read_text(encoding="utf-8"))["nodes"]
    if not nodes or len(nodes) != len(set(nodes)):
        raise ValueError("a pinned shard must list unique node IDs")
    return nodes


def load_allowlist(path: str | Path = ALLOWLIST) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    nodes = data.get("nodes")
    if not isinstance(nodes, list) or len(nodes) != len(set(nodes)):
        raise ValueError("hosted allowlist must list unique node IDs")
    return data


def allowlist_digest(nodes: list[str]) -> str:
    return _digest(list(nodes))


def _proves_split(run: dict, nodes: list[str]) -> bool:
    """One measured run of this exact allowlist, faster and equivalent on every version."""
    versions = run.get("versions") or {}
    return (
        isinstance(run.get("run"), int)
        and run.get("allowlist_sha256") == allowlist_digest(nodes)
        and set(versions) == set(SPLIT_VERSIONS)
        and all(
            item.get("equivalent") is True
            and len(str(item.get("reference_sha256", ""))) == 64
            and 0 < float(item.get("physical_minutes_split", 0)) < float(item.get("physical_minutes_reference", 0))
            for item in versions.values()
        )
    )


def split_problems(allowlist: dict) -> list[str]:
    """Reasons the reviewed hosted split may not run yet (empty when it may)."""
    problems = []
    if allowlist.get("enabled") is not True:
        problems.append("allowlist is not enabled")
    if not allowlist.get("nodes"):
        problems.append("allowlist names no CPU-only nodes")
    # One run listed twice is one run.
    proven = {run["run"] for run in allowlist.get("evidence") or [] if _proves_split(run, allowlist.get("nodes") or [])}
    if len(proven) < REQUIRED_EVIDENCE_RUNS:
        problems.append(f"{len(proven)} of {REQUIRED_EVIDENCE_RUNS} equivalent runs show reduced physical time")
    return problems


def route_nodes(reference: list[str], route: str, allowlisted: set[str]) -> list[str]:
    if route == HOSTED:
        return [node for node in reference if node in allowlisted]
    if route == PHYSICAL:
        return [node for node in reference if node not in allowlisted]
    raise ValueError(f"unknown route {route!r}")


def _junit_address(node_id: str) -> tuple[str, str]:
    address, bracket, parameters = node_id.partition("[")
    path, *names = address.split("::")
    module = path.removesuffix(".py").replace("/", ".")
    return ".".join([module, *names[:-1]]), names[-1] + bracket + parameters


def _is_collection_skip(case: ElementTree.Element) -> bool:
    # Pytest also writes one record for each module skipped before collecting
    # any items from it. The records stay in the published JUnit report.
    return (
        case.get("classname") == ""
        and len(case) == 1
        and case[0].tag == "skipped"
        and case[0].get("message") == "collection skipped"
    )


def pytest_addoption(parser):
    parser.addoption(
        "--forge3d-hosted-shard",
        metavar="INDEX-of-TOTAL",
        help="Run this part of the selected hosted Python suite.",
    )
    parser.addoption(
        "--forge3d-shard-weights",
        metavar="PATH",
        help="Balance shards by the measured seconds in this JSON file.",
    )
    parser.addoption(
        "--forge3d-route",
        choices=(HOSTED, PHYSICAL),
        help="Run only the hosted (allowlisted CPU-only) or physical part of the reference inventory.",
    )
    parser.addoption(
        "--forge3d-hosted-allowlist",
        metavar="PATH",
        help="Reviewed hosted allowlist (default tests/ci_hosted_allowlist.json).",
    )
    parser.addoption(
        "--forge3d-trial",
        action="store_true",
        help="Run the hosted route to collect evidence while physical hardware keeps the complete suite.",
    )
    parser.addoption(
        "--forge3d-pinned-shard",
        metavar="PATH",
        help="Run the node IDs recorded in this JSON file together as shard 1.",
    )


def pytest_collection_finish(session):
    """Subset the items after pytest applies markers and all deselect options."""
    from pytest import UsageError

    value = session.config.getoption("--forge3d-hosted-shard")
    try:
        index, count = map(int, (value or "").split("-of-"))
        if not 1 <= index <= count:
            raise ValueError
    except ValueError:
        raise UsageError("Expected --forge3d-hosted-shard=INDEX-of-TOTAL") from None

    reference = sorted(item.nodeid for item in session.items)
    if len(reference) != len(set(reference)):
        raise UsageError("Hosted Python collection contains duplicate node IDs")
    eligible = reference
    routing = {}
    route = session.config.getoption("--forge3d-route")
    trial = session.config.getoption("--forge3d-trial")
    if trial and route != HOSTED:
        raise UsageError("A trial only adds the hosted route; physical hardware keeps the complete suite")
    if route:
        allowlist = load_allowlist(session.config.getoption("--forge3d-hosted-allowlist") or ALLOWLIST)
        problems = [] if trial else split_problems(allowlist)
        if problems:
            raise UsageError("Hosted/physical split is not enabled: " + "; ".join(problems))
        eligible = route_nodes(reference, route, set(allowlist["nodes"]))
        routing = {
            "route": route,
            "reference_count": len(reference),
            "reference_sha256": _digest(reference),
            "allowlist_sha256": allowlist_digest(allowlist["nodes"]),
            **({"trial": True} if trial else {}),
        }
    pinned_path = session.config.getoption("--forge3d-pinned-shard")
    pinned = load_pinned(pinned_path) if pinned_path else None
    weights_path = session.config.getoption("--forge3d-shard-weights")
    weights = None
    if pinned and (weights_path or route or count < 2):
        raise UsageError("--forge3d-pinned-shard needs at least two shards and no weights or route")
    if weights_path:
        table = load_weights(weights_path)
        # Only weights for collected nodes matter; recording them makes every
        # receipt self-contained for the verifier.
        weights = {node: table[node] for node in eligible if node in table}
    selected = partition(eligible, count, weights, set(pinned) if pinned else None)[index - 1]
    if not selected:
        raise UsageError(f"Hosted Python shard {value} selected no tests")

    selected_ids = set(selected)
    deselected = [item for item in session.items if item.nodeid not in selected_ids]
    session.items[:] = [item for item in session.items if item.nodeid in selected_ids]
    session.config.hook.pytest_deselected(items=deselected)

    major, minor = sys.version_info[:2]
    receipt = {
        "python": f"{major}.{minor}",
        "index": index,
        "count": count,
        "eligible_count": len(eligible),
        "eligible_sha256": _digest(eligible),
        "partition": PINNED if pinned else WEIGHTED if weights is not None else ROUND_ROBIN,
        "selected": selected,
        **routing,
    }
    if weights is not None:
        receipt["weights"] = weights
        receipt["weights_sha256"] = _weights_digest(weights)
    if pinned:
        receipt["pinned_sha256"] = _digest(pinned)
        # Recorded nodes that no longer exist are reported, never hidden.
        receipt["pinned_missing"] = sorted(set(pinned) - set(eligible))
    Path(RECEIPT).write_text(json.dumps(receipt) + "\n", encoding="utf-8")


def _load_receipts(directory: Path, versions: list[str]) -> dict[tuple[str, str | None], list[dict]]:
    """Receipts by (version, route), each reconciled with its own JUnit outcomes."""
    by_version: dict[tuple[str, str | None], list[dict]] = {}
    for path in sorted(directory.rglob(RECEIPT)):
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if not path.parent.name.endswith("-collection"):
            raise ValueError(f"Unexpected collection artifact name: {path.parent.name}")
        junit = path.parent.with_name(path.parent.name.removesuffix("-collection")) / JUNIT
        outcomes = Counter(
            (case.get("classname"), case.get("name"))
            for case in ElementTree.parse(junit).iter("testcase")
            if not _is_collection_skip(case)
        )
        expected = Counter(_junit_address(node) for node in receipt["selected"])
        if not expected or outcomes != expected:
            raise ValueError(f"{path.parent.name} JUnit outcomes do not match the selected nodes")
        if receipt.get("route") == HOSTED:
            skipped = [
                case.get("name") for case in ElementTree.parse(junit).iter("testcase")
                if not _is_collection_skip(case) and case.find("skipped") is not None
            ]
            if skipped:
                raise ValueError(f"{path.parent.name} skipped hosted cases that must run: {skipped[:5]}")
        receipt["junit"] = junit
        by_version.setdefault((receipt["python"], receipt.get("route")), []).append(receipt)

    found = sorted({version for version, _ in by_version})
    if not versions or set(found) != set(versions):
        raise ValueError(f"Expected Python versions {versions}, found {found}")
    return by_version


def verify_coverage(directory: Path, versions: list[str], allowlist: dict | None = None,
                    require_split: bool = False, pinned: list[str] | None = None) -> None:
    """Require each version's reported shards to cover its complete collection."""
    by_version = _load_receipts(directory, versions)
    if any(receipt.get("trial") for receipts in by_version.values() for receipt in receipts):
        raise ValueError("trial receipts are evidence for the split, not suite coverage")
    routes = {version: {route for v, route in by_version if v == version} for version in versions}
    # The physical-only verifier sees just the physical route of a split; the
    # dedicated ``split`` verifier must see both routes for every version.
    allowed = [{HOSTED, PHYSICAL}] if require_split else [{None}, {PHYSICAL}, {HOSTED, PHYSICAL}]
    for version, present in routes.items():
        if present not in allowed:
            raise ValueError(
                f"Python {version} has routes {sorted(map(str, present))}; "
                "a split needs both hosted and physical receipts"
            )
    for (version, route), shards in by_version.items():
        _verify_shards(version if route is None else f"{version} {route}", shards, pinned)
    for version, present in routes.items():
        if present == {HOSTED, PHYSICAL}:
            _verify_routes(version, by_version[(version, HOSTED)], by_version[(version, PHYSICAL)], allowlist)


def _verify_routes(version: str, hosted: list[dict], physical: list[dict], allowlist: dict | None) -> None:
    """Hosted and physical sets are disjoint, cover the reference, and follow the reviewed allowlist."""
    allowlist = allowlist if allowlist is not None else load_allowlist()
    allowlisted = set(allowlist["nodes"])
    receipts = hosted + physical
    if any(key not in r for r in receipts for key in ("reference_count", "reference_sha256", "allowlist_sha256")):
        raise ValueError(f"Python {version} routed receipts lack the reference inventory")
    if len({(r["reference_count"], r["reference_sha256"], r["allowlist_sha256"]) for r in receipts}) != 1:
        raise ValueError(f"Python {version} routes disagree on the reference inventory or allowlist")
    if receipts[0]["allowlist_sha256"] != allowlist_digest(allowlist["nodes"]):
        raise ValueError(f"Python {version} ran with a different allowlist than the reviewed one")
    hosted_ids = [node for r in hosted for node in r["selected"]]
    physical_ids = [node for r in physical for node in r["selected"]]
    overlap = set(hosted_ids) & set(physical_ids)
    if overlap:
        raise ValueError(f"Python {version} ran {len(overlap)} node(s) on both routes: {sorted(overlap)[:5]}")
    union = sorted(hosted_ids + physical_ids)
    if len(union) != receipts[0]["reference_count"] or _digest(union) != receipts[0]["reference_sha256"]:
        raise ValueError(f"Python {version} hosted and physical sets do not equal the reference inventory")
    misrouted = sorted(set(hosted_ids) - allowlisted) + sorted(set(physical_ids) & allowlisted)
    if misrouted:
        raise ValueError(f"Python {version} misrouted nodes: {misrouted[:5]}")
    if not physical_ids:
        raise ValueError(f"Python {version} retains no physical tests")
    print(f"Python {version}: {len(hosted_ids)} hosted + {len(physical_ids)} physical = {len(union)} reference tests")


def _node_results(receipts: list[dict]) -> dict[str, tuple[str, float]]:
    """Outcome and seconds of every selected node."""
    results = {}
    for receipt in receipts:
        cases = {(case.get("classname"), case.get("name")): case
                 for case in ElementTree.parse(receipt["junit"]).iter("testcase")}
        for node in receipt["selected"]:
            case = cases[_junit_address(node)]
            outcome = next((tag for tag in ("failure", "error", "skipped") if case.find(tag) is not None), "passed")
            results[node] = (outcome, float(case.get("time") or 0.0))
    return results


def compare_trial(directory: Path, versions: list[str], run_id: int, allowlist: dict | None = None) -> dict:
    """Evidence record of one trial, for the ``evidence`` list of the hosted allowlist.

    The physical shards ran the complete reference inventory and the hosted
    runner repeated the allowlisted nodes. Physical time after the split is the
    measured reference time without those nodes' own measured physical time.
    """
    allowlist = allowlist if allowlist is not None else load_allowlist()
    nodes = sorted(allowlist["nodes"])
    by_version = _load_receipts(directory, versions)
    record: dict = {"run": run_id, "allowlist_sha256": allowlist_digest(nodes), "versions": {}}
    for version in versions:
        if {route for v, route in by_version if v == version} != {None, HOSTED}:
            raise ValueError(f"Python {version} needs the complete physical reference and the hosted trial")
        physical, hosted = by_version[(version, None)], by_version[(version, HOSTED)]
        if not all(receipt.get("trial") is True for receipt in hosted):
            raise ValueError(f"Python {version} hosted receipts are not from a trial")
        _verify_shards(version, physical)
        _verify_shards(f"{version} hosted trial", hosted)
        reference = physical[0]["eligible_sha256"]
        if any(receipt["reference_sha256"] != reference for receipt in hosted):
            raise ValueError(f"Python {version} hosted and physical runs collected different inventories")
        if any(receipt["allowlist_sha256"] != allowlist_digest(nodes) for receipt in hosted):
            raise ValueError(f"Python {version} ran with a different allowlist than the reviewed one")
        before, trial = _node_results(physical), _node_results(hosted)
        if sorted(trial) != nodes:
            raise ValueError(f"Python {version} trial did not run the complete allowlist: "
                             f"{sorted(set(nodes) ^ set(trial))[:5]}")
        differing = [node for node in nodes if before[node][0] != "passed" or trial[node][0] != "passed"]
        if differing:
            raise ValueError(f"Python {version} outcomes are not equivalent passes: {differing[:5]}")
        total = sum(seconds for _, seconds in before.values())
        moved = sum(before[node][1] for node in nodes)
        record["versions"][version] = {
            "equivalent": True,
            "reference_sha256": reference,
            "physical_minutes_reference": round(total / 60, 2),
            "physical_minutes_split": round((total - moved) / 60, 2),
            "hosted_minutes": round(sum(seconds for _, seconds in trial.values()) / 60, 2),
        }
    if not _proves_split(record, nodes):
        raise ValueError("the trial does not show reduced physical time on every required Python version")
    return record


def _verify_shards(version: str, shards: list[dict], pinned: list[str] | None = None) -> None:
    shards = sorted(shards, key=lambda item: item["index"])
    expected = shards[0]
    count = expected["count"]
    if [shard["index"] for shard in shards] != list(range(1, count + 1)):
        raise ValueError(f"Python {version} has missing or duplicate shards")

    node_ids = sorted(node for shard in shards for node in shard["selected"])
    digest = _digest(node_ids)
    modes = {shard.get("partition", ROUND_ROBIN) for shard in shards}
    if len(modes) != 1 or modes - {ROUND_ROBIN, WEIGHTED, PINNED}:
        raise ValueError(f"Python {version} shards disagree on the partition: {sorted(modes)}")
    weights = None
    if modes == {WEIGHTED}:
        weights = shards[0].get("weights")
        if not isinstance(weights, dict) or any(
            shard.get("weights") != weights
            or shard.get("weights_sha256") != _weights_digest(weights)
            for shard in shards
        ):
            raise ValueError(f"Python {version} shards were balanced with different weights")
    keep = None
    if modes == {PINNED}:
        keep = set(pinned if pinned is not None else load_pinned())
        missing = sorted(keep - set(node_ids))
        if any(shard.get("pinned_sha256") != _digest(list(keep)) or shard.get("pinned_missing") != missing
               for shard in shards):
            raise ValueError(f"Python {version} shards were pinned to different nodes than the recorded ones")
        print(f"Python {version}: shard 1 ran {len(keep) - len(missing)} of {len(keep)} recorded nodes; gone: {missing}")
    expected_split = partition(node_ids, count, weights, keep)
    if len(node_ids) != len(set(node_ids)) or any(
        shard["count"] != count
        or shard["eligible_count"] != len(node_ids)
        or shard["eligible_sha256"] != digest
        or shard["selected"] != expected_split[shard["index"] - 1]
        for shard in shards
    ):
        raise ValueError(f"Python {version} shard reports do not cover the selected suite")
    print(f"Python {version}: {len(node_ids)} tests accounted for across {count} shards")


def _node_id(classname: str, name: str) -> str:
    parts = classname.split(".")
    module = next((i for i, part in enumerate(parts) if part.startswith("test_")), len(parts) - 1)
    return "::".join(["/".join(parts[: module + 1]) + ".py", *parts[module + 1:], name])


def collect_timings(directories: list[Path]) -> dict:
    """Per-version, per-node seconds from full-lane JUnit reports.

    Reports are found as ``python-full-<OS>-<version>[-<shard>]/python-full-junit.xml``;
    the version comes from the artifact directory name.
    """
    import re

    by_version: dict[str, dict[str, float]] = {}
    for directory in directories:
        for junit in sorted(Path(directory).rglob(JUNIT)):
            match = re.search(r"python-full-[A-Za-z]+-(\d+\.\d+)", junit.parent.name)
            if not match:
                continue
            seconds = by_version.setdefault(match.group(1), {})
            for case in ElementTree.parse(junit).iter("testcase"):
                if _is_collection_skip(case):
                    continue
                node = _node_id(case.get("classname", ""), case.get("name", ""))
                seconds[node] = round(seconds.get(node, 0.0) + float(case.get("time") or 0.0), 3)
    return {
        "versions": {version: dict(sorted(nodes.items())) for version, nodes in sorted(by_version.items())},
        "totals_minutes": {version: round(sum(nodes.values()) / 60, 1) for version, nodes in sorted(by_version.items())},
    }


if __name__ == "__main__":
    if sys.argv[1] == "timings":
        report = collect_timings([Path(arg) for arg in sys.argv[3:]])
        Path(sys.argv[2]).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(report["totals_minutes"]))
    elif sys.argv[1] == "trial":
        evidence = compare_trial(Path(sys.argv[2]), json.loads(sys.argv[3]), int(sys.argv[4]))
        Path(sys.argv[5]).write_text(json.dumps(evidence, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(evidence))
    elif sys.argv[1] == "split":
        verify_coverage(Path(sys.argv[2]), json.loads(sys.argv[3]), require_split=True)
    else:
        verify_coverage(Path(sys.argv[1]), json.loads(sys.argv[2]))
