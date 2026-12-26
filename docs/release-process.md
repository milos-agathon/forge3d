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

While the reservation is active, only one GPU run is admitted: a run on the reserved commit, when no other admitted run is still active. Every other GPU run is deferred, including manual runs and certificate refreshes on other commits. A deferred run uses no GPU time and cannot pass `Full Acceptance Summary`. Hosted `core` runs are unaffected. A run is admitted when it starts and checked again when it takes the GPU lease after the drift checks, so a reservation set in between still defers it.

`reserve` lists runs that already hold the machine. Wait for them or cancel them before you dispatch the release run, or it is deferred too. "Re-run failed jobs" keeps a run's earlier admission, so reruns are admitted twice more:

- Before assignment. Every GPU job's condition requires, on a rerun while the reservation variable is set, the reserved commit and a run created after the reservation (`reserve` records the newest run ID). GitHub evaluates the condition before it routes the job to a runner, so a stale rerun is skipped and never reaches the machine. An expired reservation keeps blocking such reruns until `release` clears it; the rerun's `Full Acceptance Summary` names the expired reservation and that command. GitHub expressions have no clock, and `GITHUB_TOKEN` cannot clear a repository variable.
- On the machine. Each GPU job first repeats the full admission check, which also covers expiry and a run already holding the machine. A rerun that fails it stops before any GPU work.

Pin the reservation to the release run as soon as you dispatch it:

```powershell
python -m scripts.gpu_reservation bind --repository milos-agathon/forge3d --run-id <run>
```

`bind` accepts only a run on the reserved commit created after the reservation. From then on a competing run on the same commit is deferred too, before GitHub assigns it a runner. Without `bind`, a second run on the reserved commit could take the machine first.

GPU jobs queue in one concurrency group with `queue: max`. GitHub holds at most 100 pending runs there and has no priority, so a reservation, not the queue, is what keeps a release run first.

Clear it with `python -m scripts.gpu_reservation release --repository milos-agathon/forge3d`. The `resume` subcommand starts a full run for the current `main` if it has no full evidence yet. It refuses while a reservation is active and clears an expired one first.

### Early drift checks

Preflight checks the versions before anything is built. `Release Drift Checks` then runs on hosted Linux, and the GPU lease and the hosted acceptance matrix wait for it, including the Rust, ORBIS and slow Python jobs. Only the wheel builds, fixtures and docs can start earlier:

```powershell
python scripts/release_drift_check.py all
```

- **versions**: `Cargo.toml`, `Cargo.lock`, `pyproject.toml` and `python/forge3d/__init__.py` declare one version.
- **physical**: the selectors in `scripts/ci_required_nvidia_python.py` collect exactly their reviewed counts (93 cases). It needs the exact-head wheel installed.
- **shaders**: every committed certificate in `tests/golden/certificates` records a hash this build assembles, for the terrain, shadow, IBL and CONCORDIA geometry/atmosphere/compose modules. The build computes these hashes without a device. A mismatch means the WGSL changed: review the changed pixels, then refresh certificates through `certificate-refresh.yml` on protected `main`. The check never signs or rewrites anything.

Labels the assembly does not cover are listed as `uncovered`; the recipe golden suite still checks them during acceptance.

`tests/test_release_drift_check.py` proves the shader check on a real edit. It copies the source tree, edits a WGSL include that the CONCORDIA geometry shader uses, and reruns the production assembly with the pure Rust builders in `scripts/nephele_shader_builders.py`. The check must then fail and name the pixel review. The same test first requires the unedited assembly to reproduce the signed certificates' hashes, which physical renders recorded. The slow Python lane runs it with the exact-head wheel, and also checks that the wheel and the builders assemble the same shader.

### Physical job evidence

- The ANAMNESIS 600-frame execution and the GPU restoration checks are separate jobs, so a restoration failure retries without repeating the 600 frames.
- The TESSELLA job writes `memory-trace.jsonl` and `memory-summary.json` (`-p scripts.ci_memory_trace`). They give process and system memory at each test boundary, and classify each failure as host allocation, GPU memory, or other.
- Windows full shards are balanced by measured seconds (`tests/ci_shard_weights.json`). Regenerate the weights from a full run's JUnit reports with `python scripts/ci_pytest_shards.py timings <out.json> <artifact-dir>`.
- Reviewed CPU-only nodes may run on hosted Windows instead of the NVIDIA machine, but only when the repository variable `FORGE3D_HOSTED_SPLIT` is `1` and `tests/ci_hosted_allowlist.json` is enabled with two different measured runs of that exact list, each equivalent and faster on all four Python versions. The verifier then requires the hosted and physical sets to be disjoint and their union to equal the reference inventory for every Python version. Missing, duplicate, misrouted and skipped hosted cases fail. Until then every test stays physical.
- To collect that evidence, set `FORGE3D_HOSTED_SPLIT` to `trial` and dispatch a full run. The NVIDIA machine still runs the complete suite. Hosted Windows repeats the allowlisted nodes with the same wheel, fixtures and dependencies. `Compare hosted trial with the physical reference` requires identical inventories and a pass on both sides, then uploads `python-hosted-trial-evidence-attempt-<n>`. The split time in that record is the measured physical time without the allowlisted nodes' own physical time. Copy the records of two different runs into `evidence` before enabling the split. A failed trial leaves no evidence and does not change the acceptance result.
- macOS full runs keep the 1,614 nodes of the Python 3.13 quarter that failed in run 49004640038 together as shard 1 of 4 (`tests/ci_macos_first_quarter.json`), and split every other node over the other three. The verifier reports recorded nodes that no longer exist. Diagnostic runs on the hosted runners traced the in-process render failures (all-zero frames in one process, passes in a fresh process) to the runners' paravirtual Metal GPU. It compiles a pipeline on the GPU the first time it draws, which took 5 to 9 s for the terrain AOV pipeline. Every single `MapScene` render built new pipelines, so each paid that cost again, close to the macOS 10 s GPU watchdog. After the watchdog kills two command buffers, Metal ignores the queue for the rest of the process. wgpu 0.19 does not check command-buffer status, so those renders returned blank buffers without an error. The engine now shares terrain pipelines per device (`src/terrain/renderer/shared_pipelines.rs`), so a new render costs under 1 s. After every wait and texture readback, a sentinel copy through the same queue (`src/core/metal_watchdog.rs`) turns an ignored queue into `device_lost`, and recovery reopens the same GPU on a new queue. Engine waits poll the real fence instead of wgpu's 5 s capped wait (`tests/test_gpu_wait_contract.py`). A single watchdog kill still goes unreported, because detecting it needs wgpu-hal to read command-buffer status. Remove the pin after a full run passes all four macOS quarters.

## 2. Check, then release

```powershell
python scripts/release.py --version 1.54.0 --check
```

Check mode makes no changes and writes no file, even with `--record`. It reports the source run, the bundle expiry and every blocker. Blockers include a missing green summary, an expired, tampered or ambiguous bundle, a file whose name declares a different version from its metadata or the manifest, a conflicting tag, and a file already published with a different digest.

```powershell
python scripts/release.py --version 1.54.0 --candidate-first-push-utc <push time> --record release-1.54.0.json
```

A live release needs `--record`, and the UTC time of the candidate's first push unless the record already holds it. The request clock starts before the readiness check. Every exit records the elapsed wait, so a blocked request that waits longer than ten minutes is a recorded breach. The command then:

1. Creates an annotated `v1.54.0` tag on the verified commit. An existing matching annotated tag resumes the release instead.
2. Watches the `publish.yml` run started by the tag. It warns at 8 minutes and records a breach at 10 minutes without interrupting the run.
3. Waits until GitHub Releases and PyPI both list all five files with the bundle's SHA-256 values, then confirms the tag has not changed. The release finishes when that last check succeeds; the record keeps its time to the microsecond.

`publish.yml` repeats the full-acceptance gate and re-verifies the bundle. It reruns the four smoke checks on those exact files, then rechecks the tag object before each upload. Each upload adds only the files that destination is missing. A file already published with a different digest stops the job before upload.

## 3. Recovery

If the bundle is missing or expired, the release stops with its blockers. It does not rebuild silently. To recover:

- Dispatch `ci.yml` with `scope=full` on protected `main` to prepare a new bundle, or
- Dispatch `publish.yml` on protected `main` with `release_tag=v1.54.0`, `rebuild=true` and `dry_run=false`. This rebuilds and smoke-tests the files at the tagged commit and keeps the same destination checks. Only this input selects rebuild mode for those checks (`release_bundle.py destinations --mode rebuild`). Every other publish runs them in `prepared` mode, which requires the bundle's manifest, so files that lost their manifest are refused instead of being treated as a rebuild.

A failed or partially published release resumes with the same command, including the same `--record` file. The command reruns the failed jobs of the existing `publish.yml` run. Files that already exist are checked by digest, and only missing files are uploaded. The record keeps the first request time, so the failed attempt counts towards the ten minutes. If GitHub or the package index cannot be read, the command stops instead of assuming nothing is published.

If the tag exists but no tag-push `publish.yml` run can be found, the command never moves the tag:

- When both destinations already list every file with the bundle's digests, it rechecks the tag and finishes.
- When files are missing, it follows a protected recovery dispatch for that tag (`publish.yml` names it `Publish v1.54.0`; dry runs are ignored) and reruns its failed jobs if needed.
- With no such dispatch, it stops with exit code 4 and prints the dispatch to run: `gh workflow run publish.yml --ref main -f release_tag=v1.54.0 -f dry_run=false`. Add `-f rebuild=true` only if the bundle has expired. Then run the same command again with the same `--record` file.

## 4. Measure

```powershell
python scripts/release_timing.py --version 1.54.0 --run <full run id> --publish-run <publish run id> --request-utc <request time> --json timing.json
```

This reconstructs Target A (request to verified publication) and Target B (first candidate push to verified publication) from GitHub, PyPI and the publish runs. A missed budget stays a miss even when the release succeeded.

## 5. Rehearsal (disposable repository and staging index)

Rehearsals use a disposable copy of the repository and fresh staging versions. Never use the production repository or pypi.org.

```powershell
python scripts/release_rehearsal.py workflow --output <staging-repo>/.github/workflows/publish.yml
python scripts/release.py --repository <owner>/<staging-repo> --pypi-base https://test.pypi.org --version 0.0.1 --candidate-first-push-utc <push time> --record r1.json
python -m scripts.release_bundle readiness --repository <owner>/<staging-repo> --version 0.0.1 --download bundle
python scripts/release_rehearsal.py corrupt --dist bundle --repository <owner>/<staging-repo> --output corrupt.json
python scripts/release_rehearsal.py report r1.json r2.json r3.json --corrupt-receipt corrupt.json
```

The rehearsal passes when three consecutive attempts each finish in 600 seconds or less: 600.001 seconds fails. An attempt counts only as a publication made for its own request: the record must show no tag, no publish run and no published file when the release was first requested (kept across retries of the same request), and a successful publish run created during the request. The recorded times must be in order: request, initial observation, tag, publish run, verification. The publication must come from the run the tag push started. Rechecking a release finished earlier still verifies it, but never counts. A record that reports a breach or a missed Target A never counts, and its stated duration must match its timestamps within a microsecond. Each attempt needs its own version, request and publish run, both clocks, and a complete check of both destinations. The same record counts once. Durations are recomputed from the recorded times. `corrupt` changes one byte in a copy of a rehearsal bundle and records that the verifier rejects it. The report needs that receipt for one of the counted releases. Production performance stays unverified until a real authorized release meets the same threshold.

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
