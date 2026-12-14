"""Partition the selected pytest node IDs and verify hosted CI shard coverage.

Routing (P1.4): with ``--forge3d-route=hosted|physical`` and the reviewed
allowlist, the collected Windows inventory (the reference set) is split before
sharding. Allowlisted CPU-only nodes run on a hosted runner and everything else
stays on physical hardware. The verifier proves the two sets are disjoint and
that their union is the reference set for every Python version. The split stays
off until the allowlist records two equivalent runs that reduced physical time.

    python scripts/ci_pytest_shards.py DIR '["3.11", ...]'        verify receipts
    python scripts/ci_pytest_shards.py split DIR '["3.11", ...]'  require both routes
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
# Seconds assumed for a node the weights file does not list (most nodes take
# well under a second; the file lists only measured slow nodes).
DEFAULT_SECONDS = 0.2
HOSTED = "hosted"
PHYSICAL = "physical"
ALLOWLIST = Path(__file__).resolve().parents[1] / "tests" / "ci_hosted_allowlist.json"
# Evidence needed before the split may run: equivalent results to the original
# routing, with less physical time, in this many runs.
REQUIRED_EVIDENCE_RUNS = 2


def _digest(node_ids: list[str]) -> str:
    encoded = json.dumps(sorted(node_ids), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _weights_digest(weights: dict[str, float]) -> str:
    encoded = json.dumps(weights, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def partition(node_ids: list[str], count: int, weights: dict[str, float] | None = None) -> list[list[str]]:
    """Split sorted node IDs into ``count`` shards.

    Without weights this is the historical round-robin split. With weights it
    is a deterministic longest-first balance: nodes in descending measured
    seconds (ties by ID) go to the currently lightest shard (ties by index).
    """
    ordered = sorted(node_ids)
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


def load_allowlist(path: str | Path = ALLOWLIST) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    nodes = data.get("nodes")
    if not isinstance(nodes, list) or len(nodes) != len(set(nodes)):
        raise ValueError("hosted allowlist must list unique node IDs")
    return data


def allowlist_digest(nodes: list[str]) -> str:
    return _digest(list(nodes))


def split_problems(allowlist: dict) -> list[str]:
    """Reasons the reviewed hosted split may not run yet (empty when it may)."""
    problems = []
    if allowlist.get("enabled") is not True:
        problems.append("allowlist is not enabled")
    if not allowlist.get("nodes"):
        problems.append("allowlist names no CPU-only nodes")
    proven = [
        run for run in allowlist.get("evidence") or []
        if run.get("equivalent") is True
        and float(run.get("physical_minutes_split", 1e9)) < float(run.get("physical_minutes_reference", 0))
    ]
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
    if route:
        allowlist = load_allowlist(session.config.getoption("--forge3d-hosted-allowlist") or ALLOWLIST)
        problems = split_problems(allowlist)
        if problems:
            raise UsageError("Hosted/physical split is not enabled: " + "; ".join(problems))
        eligible = route_nodes(reference, route, set(allowlist["nodes"]))
        routing = {
            "route": route,
            "reference_count": len(reference),
            "reference_sha256": _digest(reference),
            "allowlist_sha256": allowlist_digest(allowlist["nodes"]),
        }
    weights_path = session.config.getoption("--forge3d-shard-weights")
    weights = None
    if weights_path:
        table = load_weights(weights_path)
        # Only weights for collected nodes matter; recording them makes every
        # receipt self-contained for the verifier.
        weights = {node: table[node] for node in eligible if node in table}
    selected = partition(eligible, count, weights)[index - 1]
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
        "partition": WEIGHTED if weights is not None else ROUND_ROBIN,
        "selected": selected,
        **routing,
    }
    if weights is not None:
        receipt["weights"] = weights
        receipt["weights_sha256"] = _weights_digest(weights)
    Path(RECEIPT).write_text(json.dumps(receipt) + "\n", encoding="utf-8")


def verify_coverage(directory: Path, versions: list[str], allowlist: dict | None = None,
                    require_split: bool = False) -> None:
    """Require each version's reported shards to cover its complete collection."""
    by_version = {}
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
        by_version.setdefault((receipt["python"], receipt.get("route")), []).append(receipt)

    found = sorted({version for version, _ in by_version})
    if not versions or set(found) != set(versions):
        raise ValueError(f"Expected Python versions {versions}, found {found}")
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
        _verify_shards(version if route is None else f"{version} {route}", shards)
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


def _verify_shards(version: str, shards: list[dict]) -> None:
    shards = sorted(shards, key=lambda item: item["index"])
    expected = shards[0]
    count = expected["count"]
    if [shard["index"] for shard in shards] != list(range(1, count + 1)):
        raise ValueError(f"Python {version} has missing or duplicate shards")

    node_ids = sorted(node for shard in shards for node in shard["selected"])
    digest = _digest(node_ids)
    modes = {shard.get("partition", ROUND_ROBIN) for shard in shards}
    if len(modes) != 1 or modes - {ROUND_ROBIN, WEIGHTED}:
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
    expected_split = partition(node_ids, count, weights)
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
    elif sys.argv[1] == "split":
        verify_coverage(Path(sys.argv[2]), json.loads(sys.argv[3]), require_split=True)
    else:
        verify_coverage(Path(sys.argv[1]), json.loads(sys.argv[2]))
