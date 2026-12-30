"""Scene-review apply is a detached, failure-injectable transaction."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "src/viewer/scene_review.rs").read_text(encoding="utf-8")


def _between(start: str, end: str) -> str:
    return SOURCE.split(start, 1)[1].split(end, 1)[0]


def test_staging_never_mutates_live_label_or_stack_allocators():
    labels = _between("fn stage_review_label", "#[cfg(test)]")
    assert "add_label(" not in labels
    assert "add_line_label(" not in labels
    assert "label_manager" not in labels
    raster = (ROOT / "src/viewer/terrain/overlay/stack/core.rs").read_text(encoding="utf-8")
    vector = (ROOT / "src/viewer/terrain/vector_overlay/core.rs").read_text(encoding="utf-8")
    for source in (raster, vector):
        stage = source.split("fn stage_replacement", 1)[1]
        assert "let mut candidate = Self::new" in stage
        assert "candidate.next_id = self.next_id" in stage


def test_old_bvhs_and_labels_are_removed_only_after_staging_succeeds():
    body = _between("pub(crate) fn reapply_scene_review_state", "fn validate_scene_review_effective")
    final_stage = body.index("after_vector_allocation")
    assert final_stage < body.index("remove_layer_bvh")
    assert final_stage < body.index("self.remove_label")


def test_rejected_pbr_preset_precedes_every_scene_review_state_commit():
    body = _between("pub(crate) fn reapply_scene_review_state", "fn validate_scene_review_effective")
    pbr = body.index("self.apply_scene_review_pbr_preset(effective.preset.as_ref())?")
    for mutation in (
        "remove_layer_bvh",
        "commit_review_stacks",
        "commit_scatter_batches",
        "register_layer_bvh",
        "self.remove_label",
        "label.commit(self)",
        "self.apply_scene_review_preset",
        "managed_raster_overlay_ids = raster_ids",
        "managed_vector_overlay_ids = vector_ids",
        "managed_label_ids = label_ids",
    ):
        assert pbr < body.index(mutation), mutation

    fallible = _between(
        "fn apply_scene_review_pbr_preset",
        "fn apply_scene_review_preset",
    )
    assert ".set_terrain_pbr(" in fallible
    assert ".map_err(" in fallible
    assert "?" in fallible
    assert "cam_phi_deg =" not in fallible
    assert "sky_enabled =" not in fallible

    commit_only = _between("fn apply_scene_review_preset", "fn review_label_world_points")
    assert ".set_terrain_pbr(" not in commit_only


def test_direct_pbr_command_propagates_rejection_before_sky_commit():
    command = (
        ROOT / "src" / "viewer" / "cmd" / "terrain_command.rs"
    ).read_text(encoding="utf-8")
    body = command.split("ViewerCmd::SetTerrainPbr", 1)[1].split(
        "ViewerCmd::LoadOverlay", 1
    )[0]
    setter = body.index("terrain_viewer.set_terrain_pbr(")
    reject = body.index("viewer.reject_command(")
    early_return = body.index("return true;", reject)
    sky = body.index("viewer.sky_enabled = cfg.enabled")
    assert setter < reject < early_return < sky
    assert "unchanged_state=true" in body
