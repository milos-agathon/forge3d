# Release process

A release publishes the files a protected `main` full run already accepted. Nothing is built after the release is requested.

## 1. Prepare (before the request)

A scheduled run, or a `workflow_dispatch` of `ci.yml` with `scope=full` on protected `main`, builds the four wheels and the source archive. It smoke-tests them and, when `Full Acceptance Summary` is green, uploads `release-bundle-<sha>-attempt-<n>`. That artifact holds the five files and `release-manifest.json`, and it is kept for seven days.

| Platform | Build |
| --- | --- |
| `windows-x64` | `x86_64-pc-windows-msvc` |
| `linux-x64` | `x86_64-unknown-linux-gnu`, manylinux |
| `linux-arm64` | `aarch64-unknown-linux-gnu`, manylinux |
| `macos-universal2` | `universal2-apple-darwin` |
| `sdist` | `maturin sdist` from the same checkout |

Pull requests, partial scopes and other branches never produce a bundle. A failed build, smoke check or summary leaves no bundle. The preparation jobs have read-only permissions and no publishing credentials.

To keep the scheduled run out of a planned release window, set a reservation first:

```powershell
python -m scripts.gpu_reservation reserve --repository milos-agathon/forge3d --sha <commit> --owner <you> --version 1.54.0 --hours 4
```

Clear it with `python -m scripts.gpu_reservation release --repository milos-agathon/forge3d`. The `resume` subcommand starts a full run for the current `main` if it has no full evidence yet.

### Early drift checks

`Release Drift Checks` runs on hosted Linux before the GPU lease, so drift fails in minutes, not after the physical matrix:

```powershell
python scripts/release_drift_check.py all
```

- **versions**: `Cargo.toml`, `Cargo.lock`, `pyproject.toml` and `python/forge3d/__init__.py` declare one version.
- **physical**: the selectors in `scripts/ci_required_nvidia_python.py` collect exactly their reviewed counts (93 cases). It needs the exact-head wheel installed.
- **shaders**: every committed certificate in `tests/golden/certificates` records a hash this build assembles, for the terrain, shadow, IBL and CONCORDIA geometry/atmosphere/compose modules. The build computes these hashes without a device. A mismatch means the WGSL changed: review the changed pixels, then refresh certificates through `certificate-refresh.yml` on protected `main`. The check never signs or rewrites anything.

Labels the assembly does not cover are listed as `uncovered`; the recipe golden suite still checks them during acceptance.

### Physical job evidence

- The ANAMNESIS 600-frame execution and the GPU restoration checks are separate jobs, so a restoration failure retries without repeating the 600 frames.
- The TESSELLA job writes `memory-trace.jsonl` and `memory-summary.json` (`-p scripts.ci_memory_trace`). They give process and system memory at each test boundary, and classify each failure as host allocation, GPU memory, or other.
- Windows full shards are balanced by measured seconds (`tests/ci_shard_weights.json`). Regenerate the weights from a full run's JUnit reports with `python scripts/ci_pytest_shards.py timings <out.json> <artifact-dir>`.
- Reviewed CPU-only nodes may run on hosted Windows instead of the NVIDIA machine, but only when the repository variable `FORGE3D_HOSTED_SPLIT` is `1` and `tests/ci_hosted_allowlist.json` is enabled with two equivalent runs that reduced physical time. The verifier then requires the hosted and physical sets to be disjoint and their union to equal the reference inventory for every Python version. Missing, duplicate, misrouted and skipped hosted cases fail. Until then every test stays physical.

## 2. Check, then release

```powershell
python scripts/release.py --version 1.54.0 --check
```

Check mode makes no changes. It reports the source run, the bundle expiry and every blocker. Blockers include a missing green summary, an expired, tampered or ambiguous bundle, a conflicting tag, and a file already published with a different digest.

```powershell
python scripts/release.py --version 1.54.0 --record release-1.54.0.json
```

The request clock starts before the readiness check. The command then:

1. Creates an annotated `v1.54.0` tag on the verified commit. An existing matching annotated tag resumes the release instead.
2. Watches the `publish.yml` run started by the tag. It warns at 8 minutes and records a breach at 10 minutes without interrupting the run.
3. Waits until GitHub Releases and PyPI both list all five files with the bundle's SHA-256 values.

`publish.yml` repeats the full-acceptance gate and re-verifies the bundle. It reruns the four smoke checks on those exact files, then rechecks the tag object before each upload. The GitHub upload adds only missing assets. A file already published with a different digest stops the job before upload.

## 3. Recovery

If the bundle is missing or expired, the release stops with its blockers. It does not rebuild silently. To recover:

- Dispatch `ci.yml` with `scope=full` on protected `main` to prepare a new bundle, or
- Dispatch `publish.yml` on protected `main` with `release_tag=v1.54.0`, `rebuild=true` and `dry_run=false`. This rebuilds and smoke-tests the files at the tagged commit and keeps the same destination checks.

A partially published release resumes with the same command. Files that already exist are checked by digest, and only missing files are uploaded.

## 4. Measure

```powershell
python scripts/release_timing.py --version 1.54.0 --run <full run id> --publish-run <publish run id> --request-utc <request time> --json timing.json
```

This reconstructs Target A (request to verified publication) and Target B (first candidate push to verified publication) from GitHub, PyPI and the publish runs. A missed budget stays a miss even when the release succeeded.

## 5. Rehearsal (disposable repository and staging index)

Rehearsals use a disposable copy of the repository and fresh staging versions. Never use the production repository or pypi.org.

```powershell
python scripts/release_rehearsal.py workflow --output <staging-repo>/.github/workflows/publish.yml
python scripts/release.py --repository <owner>/<staging-repo> --pypi-base https://test.pypi.org --version 0.0.1 --record r1.json
python scripts/release_rehearsal.py report r1.json r2.json r3.json
```

The rehearsal passes when three consecutive attempts each finish in 600 seconds or less. A deliberately corrupted bundle must also be rejected (`release_bundle.py verify` or the readiness check). Production performance stays unverified until a real authorized release meets the same threshold.

## 6. Runner restarts

Check the physical runner before you request a release or reserve the GPU:

```powershell
python scripts/runner_readiness.py status
```

| State | Exit code | Meaning |
| --- | --- | --- |
| `READY` | 0 | One runner has the required labels, is online and is idle. |
| `BUSY` | 10 | Online with a job assigned; the job is shown. It drains on its own. |
| `OFFLINE` | 20 | The host needs attention. |
| `MISSING` | 21 | No runner carries the required labels. |
| `AMBIGUOUS` | 22 | More than one runner carries them. |

The runner's scheduled task starts `run.cmd` only inside the interactive desktop session, because the GPU lanes and the M-06 viewer need it. A logon trigger and a 5-minute repeat with `IgnoreNew` keep exactly one listener alive.

Measured on 13 December 2026 (`python scripts/runner_readiness.py host`):

- Every overnight Windows Update restart in the previous 30 days (02:30–03:15 UTC) left the host with nobody logged on. The runner stayed offline for 3 to 17 hours.
- Daytime restarts logged on within a minute.
- After the 13 December restart the host also went to sleep at its 5-hour AC idle timeout. The runner returned only when someone woke the host and logged on.

`scripts/runner_recovery.ps1` reports by default. With `-Apply`, it first exports the task and sleep settings, then:

- turns AC sleep off;
- with `-EnableSignInAfterUpdate`, opts the runner account in to signing in automatically after an update.

`-Restore` puts back an exported task.

Unattended recovery stays unproven until a controlled maintenance restart, outside any release window, shows:

- exactly one listener online within five minutes;
- a real NVIDIA job passing;
- the M-06 viewer check passing.
