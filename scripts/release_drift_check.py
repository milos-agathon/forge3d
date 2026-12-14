#!/usr/bin/env python3
"""Catch release drift before the long physical acceptance matrix starts.

Three checks, each cheap and each naming the review it needs:

``versions``  Cargo.toml, Cargo.lock, pyproject.toml and the Python package
              declare one version.
``physical``  Collecting the selectors in ``scripts/ci_required_nvidia_python.py``
              yields exactly the reviewed per-selector counts (93 in total).
              Needs the exact-head wheel installed: the GPU modules skip at
              import without the native extension.
``shaders``   For every shader label the production assembly covers, each
              committed certificate in ``tests/golden/certificates`` records a
              hash the installed build reproduces. A mismatch means the WGSL
              changed: review the pixels, then refresh the certificates
              through ``certificate-refresh.yml`` on protected main. This check
              never signs or rewrites anything.

    python scripts/release_drift_check.py all
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.ci_required_nvidia_python import REQUIRED_CASES  # noqa: E402

CERTIFICATES = Path("tests/golden/certificates")
PIXEL_REVIEW = ("review the changed pixels, then refresh certificates through "
                "certificate-refresh.yml on protected main")


# ---------------------------------------------------------------------------
# Versions
# ---------------------------------------------------------------------------

def declared_versions(root: Path) -> dict[str, str | None]:
    def first(path: str, pattern: str) -> str | None:
        file = root / path
        match = re.search(pattern, file.read_text(encoding="utf-8")) if file.exists() else None
        return match.group(1) if match else None

    return {
        "Cargo.toml": first("Cargo.toml", r'(?m)^version\s*=\s*"([^"]+)"'),
        "Cargo.lock": first("Cargo.lock", r'(?m)^name = "forge3d"\nversion = "([^"]+)"'),
        "pyproject.toml": first("pyproject.toml", r'(?m)^version\s*=\s*"([^"]+)"'),
        "python/forge3d/__init__.py": first("python/forge3d/__init__.py",
                                            r'(?m)^__version__\s*=\s*"([^"]+)"'),
    }


def version_problems(versions: dict[str, str | None]) -> list[str]:
    missing = [name for name, value in versions.items() if value is None]
    distinct = {value for value in versions.values() if value is not None}
    problems = [f"{name} declares no version" for name in missing]
    if len(distinct) > 1:
        problems.append("versions disagree: " + ", ".join(f"{k}={v}" for k, v in versions.items()))
    return problems


# ---------------------------------------------------------------------------
# Physical case inventory
# ---------------------------------------------------------------------------

def count_cases(node_ids: Iterable[str], required: dict[str, int] = REQUIRED_CASES) -> dict[str, int]:
    """Count collected node IDs per reviewed selector (parameters ignored)."""
    selected = Counter()
    for node in node_ids:
        path, _, rest = node.partition("::")
        selected[(path, rest.split("[", 1)[0])] += 1
    counts = {}
    for selector, _ in required.items():
        path, _, function = selector.partition("::")
        counts[selector] = sum(n for (p, f), n in selected.items()
                               if p == path and (not function or f == function))
    return counts


def physical_problems(node_ids: list[str], required: dict[str, int] = REQUIRED_CASES) -> list[str]:
    counts = count_cases(node_ids, required)
    problems = [f"{selector}: collected {counts[selector]}, reviewed inventory requires {expected}"
                for selector, expected in required.items() if counts[selector] != expected]
    if len(node_ids) != sum(required.values()):
        problems.append(f"collected {len(node_ids)} physical cases, reviewed total is {sum(required.values())}")
    if len(node_ids) != len(set(node_ids)):
        problems.append("collection contains duplicate node IDs")
    return problems


def collect_physical(python: str = sys.executable) -> tuple[list[str], str]:
    env = {**os.environ, "FORGE3D_NO_BOOTSTRAP": "1"}
    run = subprocess.run([python, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                          *REQUIRED_CASES], cwd=ROOT, env=env, capture_output=True, text=True)
    nodes = [line.strip() for line in run.stdout.splitlines() if line.startswith("tests/") and "::" in line]
    errors = "" if run.returncode == 0 else (run.stdout[-2000:] + run.stderr[-2000:])
    return nodes, errors


# ---------------------------------------------------------------------------
# Certificate shader hashes
# ---------------------------------------------------------------------------

def shader_problems(certificates: Path, assembled: dict[str, list[str]]) -> tuple[list[str], dict[str, Any]]:
    problems: list[str] = []
    covered = Counter()
    uncovered = Counter()
    files = sorted(certificates.glob("*.json"))
    if not files:
        problems.append(f"no committed certificates under {certificates}")
    for path in files:
        engine = json.loads(path.read_text(encoding="utf-8")).get("engine") or {}
        for label, recorded in sorted((engine.get("wgsl_module_hashes") or {}).items()):
            if label not in assembled:
                uncovered[label] += 1
                continue
            covered[label] += 1
            if recorded not in assembled[label]:
                problems.append(f"{path.name}: {label} recorded {recorded[:12]}..., this build assembles "
                                + " or ".join(h[:12] + "..." for h in assembled[label]))
    return problems, {"covered": dict(covered), "uncovered": dict(uncovered)}


def assembled_hashes() -> dict[str, list[str]]:
    from forge3d import _forge3d  # the installed exact-head build

    return {label: list(hashes) for label, hashes in _forge3d._certificate_shader_hashes().items()}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _report(name: str, problems: list[str], review: str | None = None) -> bool:
    for problem in problems:
        print(f"::error::{name}: {problem}")
    if problems and review:
        print(f"::error::{name}: {review}")
    print(f"{name}: {'FAIL' if problems else 'ok'}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(f"- **{name}**: {'FAIL — ' + review if problems and review else 'FAIL' if problems else 'ok'}"
                         f"{'' if not problems else ' (' + str(len(problems)) + ' problem(s))'}\n")
    return not problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", choices=("versions", "physical", "shaders", "all"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    ok = True
    if args.check in ("versions", "all"):
        versions = declared_versions(args.root)
        print(json.dumps(versions))
        ok &= _report("versions", version_problems(versions), "bump every version together")
    if args.check in ("physical", "all"):
        nodes, errors = collect_physical()
        problems = physical_problems(nodes)
        if errors:
            problems.insert(0, "collection failed: " + errors.strip().splitlines()[-1] if errors.strip() else "collection failed")
        ok &= _report("physical", problems,
                      "update scripts/ci_required_nvidia_python.py only with an explicitly reviewed inventory change")
    if args.check in ("shaders", "all"):
        problems, coverage = shader_problems(args.root / CERTIFICATES, assembled_hashes())
        print(json.dumps(coverage, sort_keys=True))
        ok &= _report("shaders", problems, PIXEL_REVIEW)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
