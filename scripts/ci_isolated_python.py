"""Create and verify a per-job isolated Python environment for CI runners.

Self-hosted runners keep their interpreters, tool cache and user site between
runs. A package that is damaged there (for example an empty ``numpy`` directory
that imports as a namespace package) then breaks every later job before any
test runs. Each job instead gets a fresh virtual environment keyed by run,
attempt, job and matrix leg under the runner's temp directory:

``create`` builds the environment from the intended interpreter, refuses user
site-packages and ``PYTHONHOME``/``PYTHONPATH`` leakage, and exports it to later
steps through ``GITHUB_PATH``/``GITHUB_ENV`` so that ``python`` and ``pip``
resolve to the environment for wheel installation, probes and tests.

``verify`` runs inside that environment after dependencies are installed. It
proves the interpreter is the environment's, that each required module is
imported from inside it, that NumPy performs a real array computation, and
optionally that the installed forge3d engine reports the expected commit. Any
failure stops the job before expensive tests and records interpreter and module
paths in the receipt.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import site
import subprocess
import sys
from pathlib import Path
from typing import Any

RECEIPT_NAME = "isolated-python.json"
LEAKY_VARIABLES = ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONUSERBASE")


def _bin_dir(env_dir: Path) -> Path:
    return env_dir / ("Scripts" if os.name == "nt" else "bin")


def _python(env_dir: Path) -> Path:
    return _bin_dir(env_dir) / ("python.exe" if os.name == "nt" else "python")


def safe_key(key: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in key).strip("-.")
    if not cleaned:
        raise SystemExit("isolated Python key is empty")
    return cleaned[:120]


def _append(path: str | None, line: str) -> None:
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _write_receipt(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def loader_path_lines(facts: dict[str, Any], env: dict[str, str],
                      platform: str = sys.platform) -> list[str]:
    """Export the interpreter's shared-library directory on Linux.

    ``actions/setup-python`` normally prepends a shared build's ``LIBDIR`` to
    ``LD_LIBRARY_PATH``. The isolated action turns its environment updates off,
    so a Rust test binary that links ``libpython`` (PyO3 without
    ``extension-module``) could not load it. Restore only that directory.
    """
    libdir = facts.get("libdir")
    if not platform.startswith("linux") or not facts.get("shared") or not libdir:
        return []
    current = [part for part in env.get("LD_LIBRARY_PATH", "").split(":") if part]
    return ["LD_LIBRARY_PATH=" + ":".join([libdir, *(part for part in current if part != libdir)])]


def create(base_python: Path, root: Path, key: str, *, github_env: str | None,
           github_path: str | None, receipt: Path | None, env: dict[str, str]) -> Path:
    leaks = {name: env[name] for name in LEAKY_VARIABLES if env.get(name)}
    if leaks:
        raise SystemExit(f"Refusing to build an isolated Python with inherited {sorted(leaks)}")
    base_python = base_python.resolve(strict=True)
    env_dir = (root / f"forge3d-py-{safe_key(key)}").resolve()
    if env_dir.exists():
        # A rerun on the same attempt never reuses a possibly damaged environment.
        shutil.rmtree(env_dir)
    clean_env = {k: v for k, v in env.items() if k not in LEAKY_VARIABLES}
    clean_env["PYTHONNOUSERSITE"] = "1"
    subprocess.run([str(base_python), "-I", "-m", "venv", "--clear", str(env_dir)],
                   check=True, env=clean_env)
    python = _python(env_dir)
    probe = subprocess.run(
        [str(python), "-c", "import json, sys, site, sysconfig; print(json.dumps({'prefix': sys.prefix, "
         "'base_prefix': sys.base_prefix, 'version': sys.version, 'executable': sys.executable, "
         "'user_site_enabled': bool(site.ENABLE_USER_SITE), "
         "'libdir': sysconfig.get_config_var('LIBDIR'), "
         "'shared': bool(sysconfig.get_config_var('Py_ENABLE_SHARED'))}))"],
        check=True, capture_output=True, text=True, env=clean_env,
    )
    facts = json.loads(probe.stdout)
    if Path(facts["prefix"]).resolve() != env_dir:
        raise SystemExit(f"Isolated interpreter prefix {facts['prefix']} is not {env_dir}")
    if facts["user_site_enabled"]:
        raise SystemExit("User site-packages remain enabled inside the isolated environment")
    _append(github_path, str(_bin_dir(env_dir)))
    for line in (f"VIRTUAL_ENV={env_dir}", "PYTHONNOUSERSITE=1", "PIP_REQUIRE_VIRTUALENV=1",
                 "PIP_DISABLE_PIP_VERSION_CHECK=1", f"FORGE3D_ISOLATED_PYTHON={python}",
                 *loader_path_lines(facts, env)):
        _append(github_env, line)
    data = {"status": "created", "key": key, "env_dir": str(env_dir), "python": str(python),
            "base_python": str(base_python), **facts}
    if receipt:
        _append(github_env, f"FORGE3D_ISOLATED_PYTHON_RECEIPT={receipt}")
        _write_receipt(receipt, data)
    print(f"Isolated Python for {key}: {python} ({facts['version'].split()[0]})")
    return env_dir


def _inside(path: str | None, root: Path) -> bool:
    if not path:
        return False
    try:
        Path(path).resolve().relative_to(root)
        return True
    except ValueError:
        return False


def verify(modules: list[str], expect_sha: str | None, receipt: Path | None) -> int:
    prefix = Path(sys.prefix).resolve()
    expected_env = os.environ.get("VIRTUAL_ENV")
    facts: dict[str, Any] = {
        "python": sys.executable, "prefix": str(prefix), "version": sys.version,
        "virtual_env": expected_env, "sys_path": list(sys.path), "modules": {},
        "user_site_enabled": bool(site.ENABLE_USER_SITE),
    }
    problems: list[str] = []
    if sys.prefix == sys.base_prefix:
        problems.append("the interpreter is not inside a virtual environment")
    if expected_env and Path(expected_env).resolve() != prefix:
        problems.append(f"VIRTUAL_ENV {expected_env} differs from the running prefix {prefix}")
    if site.ENABLE_USER_SITE:
        problems.append("user site-packages are enabled")
    user_site = site.getusersitepackages() if hasattr(site, "getusersitepackages") else None
    if user_site and any(Path(p).resolve() == Path(user_site).resolve()
                         for p in sys.path if p and Path(p).exists()):
        problems.append(f"user site {user_site} is on sys.path")
    for name in modules:
        record: dict[str, Any] = {}
        facts["modules"][name] = record
        try:
            module = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - record any import failure verbatim
            record["error"] = f"{type(exc).__name__}: {exc}"
            problems.append(f"{name} failed to import: {record['error']}")
            continue
        record["file"] = getattr(module, "__file__", None)
        record["path"] = [str(p) for p in getattr(module, "__path__", [])]
        record["version"] = str(getattr(module, "__version__", ""))
        if record["file"] is None:
            problems.append(f"{name} imported as a namespace package without files ({record['path']})")
        elif not _inside(record["file"], prefix):
            problems.append(f"{name} was imported from {record['file']}, outside {prefix}")
    if "numpy" in modules and "error" not in facts["modules"].get("numpy", {"error": 1}):
        try:
            import numpy as np

            grid = np.arange(1_000_000, dtype=np.float64).reshape(1000, 1000)
            total = float((grid @ np.ones(1000)).sum())
            facts["numpy_check"] = total
            if total != 499999500000.0:
                problems.append(f"NumPy array computation returned {total}")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"NumPy array computation failed: {type(exc).__name__}: {exc}")
    if expect_sha:
        try:
            import forge3d

            actual = json.loads(forge3d.anamnesis_engine_fingerprint())["git_sha"]
            facts["engine_sha"] = actual
            if actual != expect_sha:
                problems.append(f"installed engine SHA {actual} differs from {expect_sha}")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"engine SHA check failed: {type(exc).__name__}: {exc}")
    facts["status"] = "fail" if problems else "pass"
    facts["problems"] = problems
    if receipt:
        previous: dict[str, Any] = {}
        if receipt.exists():
            previous = json.loads(receipt.read_text(encoding="utf-8"))
        _write_receipt(receipt, {**previous, "verify": facts})
    for problem in problems:
        print(f"::error::Isolated Python check failed: {problem}")
    if problems:
        print(f"interpreter={sys.executable}")
        for name, record in facts["modules"].items():
            print(f"module {name}: {record}")
        return 1
    print(f"Isolated Python verified: {sys.executable}; " + ", ".join(
        f"{name} {facts['modules'][name].get('version', '')}".strip() for name in modules))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("create")
    make.add_argument("--base-python", type=Path, default=Path(sys.executable))
    make.add_argument("--root", type=Path, default=Path(os.environ.get("RUNNER_TEMP", ".")))
    make.add_argument("--key", required=True, help="run-attempt-job-leg")
    make.add_argument("--receipt", type=Path)
    check = sub.add_parser("verify")
    check.add_argument("--module", action="append", dest="modules", default=[])
    check.add_argument("--expect-sha")
    check.add_argument("--receipt", type=Path,
                       default=Path(os.environ["FORGE3D_ISOLATED_PYTHON_RECEIPT"])
                       if os.environ.get("FORGE3D_ISOLATED_PYTHON_RECEIPT") else None)
    args = parser.parse_args(argv)
    if args.command == "create":
        create(args.base_python, args.root, args.key, github_env=os.environ.get("GITHUB_ENV"),
               github_path=os.environ.get("GITHUB_PATH"), receipt=args.receipt,
               env=dict(os.environ))
        return 0
    return verify(args.modules or ["numpy"], args.expect_sha, args.receipt)


if __name__ == "__main__":
    sys.exit(main())
