"""Partition the selected pytest node IDs and verify hosted CI shard coverage."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from xml.etree import ElementTree


RECEIPT = "python-full-shard.json"
JUNIT = "python-full-junit.xml"


def _digest(node_ids: list[str]) -> str:
    encoded = json.dumps(sorted(node_ids), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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

    eligible = sorted(item.nodeid for item in session.items)
    if len(eligible) != len(set(eligible)):
        raise UsageError("Hosted Python collection contains duplicate node IDs")
    selected = eligible[index - 1 :: count]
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
        "selected": selected,
    }
    Path(RECEIPT).write_text(json.dumps(receipt) + "\n", encoding="utf-8")


def verify_coverage(directory: Path, versions: list[str]) -> None:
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
        by_version.setdefault(receipt["python"], []).append(receipt)

    if not versions or set(by_version) != set(versions):
        raise ValueError(f"Expected Python versions {versions}, found {sorted(by_version)}")

    for version in versions:
        shards = sorted(by_version[version], key=lambda item: item["index"])
        expected = shards[0]
        count = expected["count"]
        if [shard["index"] for shard in shards] != list(range(1, count + 1)):
            raise ValueError(f"Python {version} has missing or duplicate shards")

        node_ids = sorted(node for shard in shards for node in shard["selected"])
        digest = _digest(node_ids)
        if len(node_ids) != len(set(node_ids)) or any(
            shard["count"] != count
            or shard["eligible_count"] != len(node_ids)
            or shard["eligible_sha256"] != digest
            or shard["selected"] != node_ids[shard["index"] - 1 :: count]
            for shard in shards
        ):
            raise ValueError(f"Python {version} shard reports do not cover the selected suite")
        print(f"Python {version}: {len(node_ids)} tests accounted for across {count} shards")


if __name__ == "__main__":
    verify_coverage(Path(sys.argv[1]), json.loads(sys.argv[2]))
