"""The local hook may skip only a positively identified non-Rust commit."""

import importlib.util
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "pre_commit_clippy", ROOT / "scripts" / "pre_commit_clippy.py"
)
assert SPEC and SPEC.loader
hook = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hook)


@pytest.mark.parametrize("path", [
    "src/lib.rs", "src/labels/shape/generate_unicode_tables.py", "shaders/a.wgsl",
    "Cargo.lock", "Cargo.toml", "build.rs", ".cargo/config.toml",
    "tests/contract.rs", "tests/goldens/data.bin", ".pre-commit-config.yaml",
    "assets/blob\nREADME.md", "unknown",
])
def test_mixed_and_unknown_inputs_run_clippy(path):
    assert hook.needs_clippy(["docs/start.md", path])


def test_hook_uses_the_index_and_preserves_manual_checks(monkeypatch):
    for name in ("GIT_INDEX_FILE", "PRE_COMMIT_FROM_REF", "PRE_COMMIT_TO_REF"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PRE_COMMIT", "1")
    calls = []

    def lint(command):
        calls.append(command)
        return 17

    staged = subprocess.CompletedProcess(
        [], 0, stdout=b"python/forge3d/export.py\0tests/test_export.py\0docs/build.rst\0"
    )

    def diff(command, **kwargs):
        assert command == ["git", "diff", "--cached", "--no-renames", "--name-only", "-z", "--"]
        return staged

    monkeypatch.setattr(hook.subprocess, "call", lint)
    monkeypatch.setattr(hook.subprocess, "run", diff)
    assert hook.main() == 17  # Explicit pre-commit run.
    monkeypatch.setenv("GIT_INDEX_FILE", ".git/index")
    assert hook.main() == 0
    assert len(calls) == 1
    monkeypatch.setenv("PRE_COMMIT_FROM_REF", "main")
    assert hook.main() == 17
    monkeypatch.delenv("PRE_COMMIT_FROM_REF")
    staged.returncode = 1
    assert hook.main() == 17
    staged.returncode = 0
    staged.stdout = b""
    assert hook.main() == 17
    staged.stdout = b"src/removed.rs\0docs/moved.md\0"
    assert hook.main() == 17
    assert calls == [["cargo", "forge3d-clippy"]] * 5


def test_hook_configuration_always_inspects_the_index():
    config = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert "entry: python scripts/pre_commit_clippy.py" in config
    assert "pass_filenames: false" in config
    assert "always_run: true" in config


def test_clippy_hook_uses_pre_commit_managed_python():
    config = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    hook_config = config.split("- id: cargo-clippy\n", 1)[1].split("\n      - id:", 1)[0]
    assert "        language: python\n" in hook_config
