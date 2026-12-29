from forge3d.diagnostics import experimental_feature_diagnostic


def test_experimental_warning_can_continue_or_block_by_policy():
    diagnostic = experimental_feature_diagnostic("line labels", layer_id="labels")
    assert diagnostic.code == "experimental_feature"
    assert diagnostic.severity == "warning"
    assert diagnostic.support_level == "experimental"
    assert diagnostic.layer_id == "labels"
