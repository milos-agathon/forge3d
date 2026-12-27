# Regression keepers

These tests caught concrete defects during the 30 days ending December 26,
2026 at 07:16 UTC. Treat their checks as required coverage when pruning or
consolidating the suite.

| Test | What it caught |
| --- | --- |
| `test_pipeline_validation_gate.py::test_every_pipeline_creation_uses_validation_scope` | The ALPHA viewer probe created a GPU pipeline outside the validation scope. The next revision used the scoped helper. [PR #335](https://github.com/milos-agathon/forge3d/pull/335) |
| `test_no_silent_degradation.py::test_c_every_feature_referenced_and_ci_list_curated` | The new device-loss hook feature was absent from CI builds. The next revision added a lane that compiled it. [PR #340](https://github.com/milos-agathon/forge3d/pull/340) |
| `test_world_coord_f32_gate.py::test_exact_production_conversion_inventory_is_frozen` | Changed production `f32` conversions lacked corresponding ledger entries. The ALPHA fix reviewed and recorded the changed sites. [PR #335](https://github.com/milos-agathon/forge3d/pull/335) |
| `test_shadow_techniques.py::test_mapscene_shadows_darken_terrain_behind_a_cliff` | The MapScene renderer produced no shadow on low ground behind a cliff with the sun aimed at its high side. [PR #314](https://github.com/milos-agathon/forge3d/pull/314) |
| `test_dd_arithmetic.py::test_generated_mirrors_are_current` | Hand edits left two generated double-double Rust files out of sync with their templates. [PR #382](https://github.com/milos-agathon/forge3d/pull/382) |
| `test_release_rehearsal.py::test_whole_second_timestamps_cannot_hide_a_fractional_overrun` | A release rehearsal check omitted the contradiction between a 600.001-second recorded duration and a timestamp interval rounded to 600 seconds. [PR #383](https://github.com/milos-agathon/forge3d/pull/383) |

The review used PR CI failures and local test outcomes. Runner failures, stale
fixture expectations, deliberate failures and repeated failures from one shared
assertion did not establish independent regression evidence.
