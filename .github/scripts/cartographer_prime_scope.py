"""Decide whether a PR needs fresh three-platform label-solver evidence."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


# Keep the solver, its bindings, the plan/hash implementation, packaging and
# evidence harness together. A directory entry includes deletions and new files.
INPUTS = (
    "src/labels", "src/lib.rs", "src/lib_native.rs", "src/py_module",
    "src/py_functions/labels", "src/py_functions.rs", "src/py_functions/mod.rs",
    "src/util", "src/core/mod.rs", "src/core/text_overlay", "src/core/error",
    "src/core/resource_tracker", "src/core/memory_tracker",
    "python/forge3d/label", "python/forge3d/text", "python/forge3d/_native",
    "python/forge3d/__init__.py", "python/forge3d/diagnostics",
    "python/forge3d/_canonical_json", "python/forge3d/_map_scene_common",
    "python/forge3d/_map_scene_labels", "python/forge3d/map_scene.py",
    "assets/fonts/", "python/forge3d/data/fonts/", "tests/golden/labels/",
    "tests/test_label_optimal_solver",
    "tests/test_cartographer_prime", "scripts/assert_junit_zero_skips",
    ".github/scripts/cartographer_prime", ".github/scripts/verify_cartographer_prime",
    ".github/workflows/cartographer-prime.yml", ".cargo/", "Cargo.toml",
    "Cargo.lock", "rust-toolchain", "build.rs", "pyproject.toml", "pytest.ini",
    "conftest.py", "tests/conftest.py",
)


def needs_evidence(paths: list[str]) -> bool:
    # Empty or unusually broad diffs take the full route.
    if not paths or len(paths) >= 300:
        return True
    # Prefix matching also catches __init__.pyi and other type stubs.
    # The native solver and its Python measurement harness only import runtime code.
    return any(
        path.startswith(INPUTS)
        for path in paths
        if not (path.startswith("python/forge3d/") and path.endswith(".pyi"))
    )


def main() -> None:
    base = os.environ["BASE_SHA"]
    # Use the event's immutable base and checked-out head. Listing both sides
    # of renames prevents a move out of an input directory escaping the gate.
    diff = subprocess.run(
        ["git", "diff", "--no-renames", "--name-only", "-z", f"{base}...HEAD", "--"],
        capture_output=True,
    )
    if diff.returncode:
        print("::warning::Could not compare the PR base and head. Running all three platforms.")
        required = True
    else:
        paths = [os.fsdecode(p) for p in diff.stdout.split(b"\0") if p]
        required = needs_evidence(paths)
        print(f"Compared {len(paths)} changed paths. Require three-platform evidence: {required}")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as out:
        print(f"required={str(required).lower()}", file=out)


if __name__ == "__main__":
    main()
