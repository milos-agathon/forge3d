# Contributing to forge3d

## Development Setup

1. Install Rust from <https://rustup.rs>.
2. Clone the repo: `git clone https://github.com/milos-agathon/forge3d`
3. Create a Python environment for Python 3.10+.
4. Install build tooling: `python -m pip install -U pip maturin pytest`
5. Build the extension in development mode: `maturin develop`
6. Install git hooks: `pre-commit install`

The tracked pre-commit hook avoids starting Cargo for staged changes limited
to Python sources, workflow YAML and documentation. Mixed commits, deletions
of Rust inputs and unrecognized files still run Clippy. To force a check
independently of the staged diff, run `cargo forge3d-clippy`.

Optional extras:

- `python -m pip install -e ".[jupyter]"`
- `python -m pip install -e ".[datasets]"`
- `python -m pip install -e ".[all]"`

## Running Tests

For a focused Rust change, batch related library tests in one Cargo invocation.
This example runs two exact tests with up to two compile jobs and one test thread.

```bash
cargo forge3d-test-lib --jobs 2 -- --test-threads=1 --exact \
  geo::projections::merc::tests::mercator_forward_inverse_roundtrip_is_exact \
  geo::projections::merc::tests::epsg_g7_2_web_mercator_worked_example_within_1mm
```

`forge3d-test-lib` uses the lockfile and omits debug symbols. Assertions and
overflow checks stay enabled. Use ordinary `cargo test --lib` for debugging.
Switching symbol settings can require a second build. Keep the same symbol
settings and feature flags across related checks to reuse the compiled library.
For feature-gated code, pass the required features before `--`, for example
`--features extension-module`. Check the output for every expected test name.
Cargo can succeed with zero matches. Run integration tests and doctests separately
when the change affects them. For doctests, `cargo test --doc -- --test-threads=2`
also limits how many examples can launch a compiler at once.

On a shared machine, queue heavy builds and let other agents inspect code or
run Python checks against a matching build. Use a separate `CARGO_TARGET_DIR`
per concurrently building checkout, and reuse it for that checkout's next run.
This avoids target locks. Cargo can still contend for its shared package cache.

```bash
# Broader Python tests
python -m pytest tests/ -v --tb=short

# Rust lint gate used by CI and pre-commit
cargo forge3d-clippy

# Full Rust feature set (requires all system dependencies, including PROJ)
cargo test --workspace --all-features

# Run the Unicode bidi algorithm against the complete vendored corpus
cargo test --lib bidi_conformance_corpus -- --nocapture
```

The scheduled and manual full Rust suites run the bidi corpus on Linux, macOS and Windows.
A manual core run also executes the native bidi corpus on Linux.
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

### Finding the first failure in a long CI run

With the GitHub CLI signed in, run `python scripts/watch_ci.py RUN_ID`.
Use the number after `/actions/runs/` in the workflow URL. The command
follows the current attempt, checks once a minute and prints a link to
the first failed or timed-out job. Set `--interval` to change the delay
in seconds. Start the command again for a rerun.

Exit 3 means a job failed while CI continues. An optional job can fail
even if the workflow succeeds. Check the final result before merging
or releasing. Exit 0 means the workflow succeeded, 1 means it finished
with another conclusion, and 2 means the command could not check it.

After an unsuccessful attempt, the watcher checks up to three cancelled
jobs with empty step lists. If GitHub confirms that a job never received
a hosted runner, the watcher prints a command to retry that job and any
jobs that depend on it. Check the attempt before using the command.
The watcher never starts a rerun.

## Code Style

- Python: keep public signatures typed and match the existing module layout.
- Rust: run `cargo fmt` and keep `cargo forge3d-clippy` clean when touching Rust code.
- Docs: keep tutorial snippets copy-pasteable and aligned with the current API.

## Pull Requests

- Keep changes scoped to one feature or fix.
- Include tests for public API changes.
- Update docs when behavior or packaging changes.
- Do not revert unrelated user work in the tree.

### Following CI

From the PR branch, run `gh pr checks --watch --interval 20` to follow the
checks in one command. Look for `PR Core Success` on the current commit.
If CI never appears, check `gh workflow list --all` before waiting longer.
A missing check gives no evidence that the branch passed.

For several searches of one completed job, download its log once. In
PowerShell, set `$jobId` to the number after `/job/` in the job URL and
run the searches in the same shell.

```powershell
$log = gh api "repos/milos-agathon/forge3d/actions/jobs/$jobId/logs"
if ($LASTEXITCODE -ne 0 -or -not $log) { throw "Could not read the job log" }
$log | Select-String -CaseSensitive -Pattern '\bFAILED\b' -Context 2,3
$log | Select-String -SimpleMatch "test_publication.py"
```

The variable holds a snapshot. Use the new job ID after a rerun.
