"""Choose hosted evidence for the label solver without relying on another workflow."""
from __future__ import annotations

import json
import os
import subprocess
from fnmatch import fnmatchcase


RUNNERS = [
    {"config": "ubuntu-x64", "runner": "ubuntu-latest"},
    {"config": "macos-arm64", "runner": "macos-15"},
    {"config": "windows-x64", "runner": "windows-latest"},
]

# The Linux leg always builds and tests the PR head. Keep cross-platform
# acceptance for the solver, its bindings, build inputs and proof machinery.
FULL_PATHS = (
    "src/labels/*",
    "src/lib.rs",
    "src/lib_native.rs",
    "src/py_*.rs",
    "src/util/*",
    "python/forge3d/label_plan*.py",
    "python/forge3d/map_scene.py",
    "python/forge3d/_map_scene_common.py",
    "python/forge3d/_map_scene_labels.py",
    "python/forge3d/_native*.py",
    "python/forge3d/__init__.py",
    "tests/conftest.py",
    "tests/test_label_optimal_solver.py",
    "tests/test_cartographer_prime_evidence.py",
    "tests/golden/labels/*",
    ".github/scripts/*cartographer_prime*.py",
    ".github/workflows/cartographer-prime.yml",
    "scripts/assert_junit_zero_skips.py",
    "Cargo.toml",
    "Cargo.lock",
    "build.rs",
    ".cargo/*",
    "rust-toolchain*",
    "pyproject.toml",
)


def needs_full_matrix(base: str, head: str) -> bool:
    if not base or not head:  # Manual acceptance
        return True
    # Compare both immutable trees, including changes on a newer base.
    # No PR file-list limit. Renames expose both the old and new names.
    try:
        paths = subprocess.check_output(
            ["git", "diff", "--name-only", "--no-renames", "-z", base, head, "--"]
        )
    except subprocess.CalledProcessError:
        # Some event checkouts do not include both merge parents.
        return True
    return not paths or any(
        fnmatchcase(os.fsdecode(path), pattern)
        for path in paths.split(b"\0")
        if path
        for pattern in FULL_PATHS
    )


def main() -> None:
    full = needs_full_matrix(os.environ["BASE_SHA"], os.environ["HEAD_SHA"])
    matrix = {"include": RUNNERS if full else RUNNERS[:1]}
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        print(f"full={json.dumps(full)}", file=out)
        print(f"matrix={json.dumps(matrix)}", file=out)


if __name__ == "__main__":
    main()
