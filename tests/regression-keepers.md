# Regression keepers

These tests caught defects in pull requests or local runs. The latest review
covered the 30 days ending 29 December 2026 at 08:29 UTC and retained the
earlier findings. Keep these checks when consolidating the suite.

| Test | What it caught |
| --- | --- |
| `test_pipeline_validation_gate.py::test_every_pipeline_creation_uses_validation_scope` | The ALPHA viewer probe created a GPU pipeline outside the validation scope. The next revision used the scoped helper. [PR #335](https://github.com/milos-agathon/forge3d/pull/335) |
| `test_no_silent_degradation.py::test_c_every_feature_referenced_and_ci_list_curated` | The new device-loss hook feature was absent from CI builds. The next revision added a lane that compiled it. [PR #340](https://github.com/milos-agathon/forge3d/pull/340) |
| `test_world_coord_f32_gate.py::test_exact_production_conversion_inventory_is_frozen` | Changed production `f32` conversions lacked corresponding ledger entries. The ALPHA fix reviewed and recorded the changed sites. [PR #335](https://github.com/milos-agathon/forge3d/pull/335) |
| `test_shadow_techniques.py::test_mapscene_shadows_darken_terrain_behind_a_cliff` | The MapScene renderer produced no shadow on low ground behind a cliff with the sun aimed at its high side. [PR #314](https://github.com/milos-agathon/forge3d/pull/314) |
| `test_dd_arithmetic.py::test_generated_mirrors_are_current` | Hand edits left two generated double-double Rust files out of sync with their templates. [PR #382](https://github.com/milos-agathon/forge3d/pull/382) |
| `test_release_rehearsal.py::test_whole_second_timestamps_cannot_hide_a_fractional_overrun` | A release rehearsal check omitted the contradiction between a 600.001-second recorded duration and a timestamp interval rounded to 600 seconds. [PR #383](https://github.com/milos-agathon/forge3d/pull/383) |
| `test_anamnesis_concurrency.py::test_spawned_cache_worker_loads_the_parent_package` | A spawned process imported a different package from its parent. The worker now checks the loaded package path before it shares the cache. [b4b79327d](https://github.com/milos-agathon/forge3d/commit/b4b79327d) |
| `test_ci_cost_controls.py::test_physical_lane_executes_material_vt_runtime_reuse_check` | The physical acceptance command omitted the material virtual-texture reuse check. The job now verifies the test ran by name. [21fea5bc9](https://github.com/milos-agathon/forge3d/commit/21fea5bc9) |
| `test_mapscene_native_pipeline.py::test_concordia_records_the_atlas_fallback_in_each_frame` | Two consecutive native renders omitted the atlas fallback from both certificates. The renderer now reports the fallback on each affected frame. [21fea5bc9](https://github.com/milos-agathon/forge3d/commit/21fea5bc9) |
| `test_release_command.py::test_rechecking_finished_releases_never_counts_as_rehearsals` | Rechecking already published releases could count toward a fresh release streak. The check rejects reused tags, files and runs and accepts a fresh control. [PR #383](https://github.com/milos-agathon/forge3d/pull/383) |
| `test_release_rehearsal.py::test_attempts_are_ordered_by_time_not_text` | Sorting UTC timestamps as text moved a fractional-second miss ahead of the first attempt and inflated the passing streak. [PR #383](https://github.com/milos-agathon/forge3d/pull/383) |

## Additional regression control

| Test | What the control rejects |
| --- | --- |
| `test_api_contracts.py::TestPackageLevelApiContracts::test_package_exports_symbols` | Replacing any of seven picking exports with a different class or None now fails even though the attribute still exists. [PR #461](https://github.com/milos-agathon/forge3d/pull/461) |

The review used PR CI failures and local test outcomes. Runner failures, stale
fixture expectations, deliberate failures and repeated failures from one shared
assertion did not establish independent regression evidence.
