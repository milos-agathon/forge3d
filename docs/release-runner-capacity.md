# Physical runner capacity decision (P2)

Status: **declined**. Keep one approved physical runner; record the
single-runner baseline below. No hardware was acquired.

## Evidence

Source: the scheduled full run 49004640038 (2026-12-12, `a09beed7`), replayed
with `scripts/runner_capacity_sim.py`:

```powershell
python scripts/runner_capacity_sim.py fetch --run-id 49004640038 --output jobs.json
python scripts/runner_capacity_sim.py simulate jobs.json --runners 1 2 3
```

The simulator replays the 22 self-hosted jobs that occupied the runner. It uses
their measured durations and ready times, keeps inferred dependency chains, and
pins certificate signing to runner 1. Eleven of those jobs failed or were
cancelled, so their durations are lower bounds: a passing run takes longer.

| Physical runners | Predicted span | Queue wait (sum) | Longest job |
| --- | --- | --- | --- |
| 1 (baseline) | 1,032 min | 8,824 min | Visual Goldens, 167 min |
| 2 | 566 min | 3,969 min | Visual Goldens, 167 min |
| 3 | 430 min | 2,309 min | Visual Goldens, 167 min |

Measured span with one runner: **1,354 min**. The one-runner replay predicts
1,032 min, which is all 1,032 busy minutes back to back. The 322-minute
difference is time the runner was unavailable while jobs waited: the overnight
restart without logon described in `docs/release-process.md` (runner
restarts). Fixing availability recovers that time with no new hardware.

## Predicted benefit against cost

- A second runner shortens a full run by about 466 min (1,032 → 566). A full
  run still takes over nine hours, so a second machine cannot make full
  acceptance fit inside the release window.
- The ten-minute publication path does not depend on full-run length. Full
  acceptance prepares the bundle before release is requested; publication
  only verifies and uploads it.
- Cost: a second NVIDIA machine, its qualification (probes, determinism,
  viewer tests and the recipe suite), and a separate signing boundary.
  Signing must stay on approved infrastructure, so certificate refresh cannot
  use the second machine.
- Cheaper levers come first: runner availability (322 min in this run),
  weighted Windows shards (P0.5), and moving reviewed CPU-only tests to a
  hosted runner (P1.4). The current trial set is 17 nodes, measured at 13–24%
  of each Windows version's physical time; it stays off until two equivalent
  runs show reduced physical time.

## Revisit when

Revisit this decision when the measured one-runner span still delays
preparation after those levers ship. The trigger is two passing full runs
whose preparation finishes after the planned release time. Rerun the
simulation on those runs. A deployment must then show concurrent jobs on
distinct machines and two passing full summaries with unchanged evidence.
