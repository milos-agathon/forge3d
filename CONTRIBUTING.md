# Contributing to forge3d

## Development Setup

1. Install Rust from <https://rustup.rs>.
2. Clone the repo: `git clone https://github.com/milos-agathon/forge3d`
3. Create a Python environment for Python 3.10+.
4. Install build tooling: `python -m pip install -U pip maturin pytest`
5. Build the extension in development mode: `maturin develop`
6. Install git hooks: `pre-commit install`

Optional extras:

- `python -m pip install -e ".[jupyter]"`
- `python -m pip install -e ".[datasets]"`
- `python -m pip install -e ".[all]"`

## Running Tests

```bash
# Python tests
python -m pytest tests/ -v --tb=short

# Rust lint gate used by CI and pre-commit
cargo forge3d-clippy

# Rust tests
cargo test --workspace --all-features

# Run the Unicode bidi algorithm against the complete vendored corpus
cargo test --lib bidi_conformance_corpus -- --nocapture
```

The full Rust suite runs the bidi corpus on Linux, macOS and Windows.
The Python test checks the Unicode fixture digests and table generator.
Run the focused Cargo command above when changing bidirectional text layout.

If `tests/conftest.py` can't import a working native extension, it installs
maturin and builds one before any test runs. Set `FORGE3D_NO_BOOTSTRAP=1` to
skip that, for example for Python-only checks of examples or docs against a
build you already have. With the flag set, conftest no longer adds `python/`
to `sys.path`, so tests import whichever `forge3d` Python finds. To test this
checkout's Python sources, put `python/` on `PYTHONPATH` and make sure a built
`_forge3d` sits next to them:

```bash
FORGE3D_NO_BOOTSTRAP=1 PYTHONPATH=python python -m pytest tests/test_install_smoke.py -v
```

## Code Style

- Python: keep public signatures typed and match the existing module layout.
- Rust: run `cargo fmt` and keep `cargo forge3d-clippy` clean when touching Rust code.
- Docs: keep tutorial snippets copy-pasteable and aligned with the current API.

## Pull Requests

- Keep changes scoped to one feature or fix.
- Include tests for public API changes.
- Update docs when behavior or packaging changes.
- Do not revert unrelated user work in the tree.
