"""The interpreter a CI job selects before any virtual environment exists.

Controls that must see user site-packages cannot run in a virtual environment,
where Python never enables them. The isolated-python action and the hosted
setup-python steps both start from this base interpreter.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _inside(path: Path, root: Path) -> bool:
    try:
        path.absolute().relative_to(root.absolute())
        return True
    except ValueError:
        return False


def base_interpreter() -> Path:
    """Return a base (non-virtual-environment) interpreter for this Python version."""
    if sys.prefix == sys.base_prefix:
        return Path(sys.executable)
    prefix, base = Path(sys.prefix), Path(sys.base_prefix)
    # A venv's own launcher still resolves to its pyvenv.cfg: never return one
    # that lives inside the environment, even if it symlinks to the base.
    candidates = [Path(getattr(sys, "_base_executable", "") or "")]
    if os.name == "nt":
        candidates.append(base / "python.exe")
    else:
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        candidates += [base / "bin" / f"python{version}", base / "bin" / "python3"]
    for candidate in candidates:
        if str(candidate) not in ("", ".") and candidate.is_file() and not _inside(candidate, prefix):
            return candidate
    raise RuntimeError(f"no base interpreter found for the virtual environment {prefix}")
