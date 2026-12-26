"""Avoid starting Cargo for a known, non-Rust staged diff."""
from __future__ import annotations

import os
import subprocess


def needs_clippy(paths: list[str]) -> bool:
    def independent(path: str) -> bool:
        if path.startswith(("python/", "tests/", "scripts/", "examples/", ".github/scripts/")):
            return path.endswith((".py", ".pyi"))
        if path.startswith(".github/workflows/"):
            return path.endswith((".yml", ".yaml"))
        if "/" not in path or path.startswith("docs/"):
            return path.endswith((".md", ".rst"))
        return False

    return not paths or not all(independent(path) for path in paths)


def main() -> int:
    # Git supplies the actual index to a commit hook, including partial
    # commits. Explicit pre-commit runs, ref comparisons and unknown inputs
    # still get the full lint. Deleted files matter, as do both sides of moves.
    if (
        os.getenv("GIT_INDEX_FILE")
        and os.getenv("PRE_COMMIT")
        and not os.getenv("PRE_COMMIT_FROM_REF")
        and not os.getenv("PRE_COMMIT_TO_REF")
    ):
        result = subprocess.run(
            ["git", "diff", "--cached", "--no-renames", "--name-only", "-z", "--"],
            stdout=subprocess.PIPE,
            check=False,
        )
        if result.returncode == 0:
            paths = [os.fsdecode(p) for p in result.stdout.split(b"\0") if p]
            if not needs_clippy(paths):
                return 0
    return subprocess.call(["cargo", "forge3d-clippy"])


if __name__ == "__main__":
    raise SystemExit(main())
