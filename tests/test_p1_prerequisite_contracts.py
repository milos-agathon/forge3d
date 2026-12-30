from __future__ import annotations


def test_p1_product_contracts_are_owned_by_p0_modules():
    import forge3d as f3d
    from forge3d import buildings
    from forge3d import diagnostics, label_plan, map_scene

    assert f3d.Diagnostic is diagnostics.Diagnostic
    assert f3d.ValidationReport is diagnostics.ValidationReport
    assert f3d.LabelPlan is label_plan.LabelPlan
    assert f3d.MapScene is map_scene.MapScene
    assert f3d.LabelLayer is map_scene.LabelLayer
    assert f3d.MapSceneBuildingLayer is map_scene.BuildingLayer
    assert f3d.BuildingLayer is buildings.BuildingLayer
    assert f3d.BuildingLayer is not map_scene.BuildingLayer
