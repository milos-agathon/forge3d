"""Shared native cloud/atmosphere execution and ablation evidence."""
from __future__ import annotations

import numpy as np


def test_terrain_and_building_cloud_coverage_agree_within_one_pixel():
    import os
    from _concordia_measurements import cloud_coupling,write_cloud_evidence
    metrics,masks,frames=cloud_coupling()
    directory=os.environ.get("FORGE3D_CONCORDIA_ARTIFACT_DIR")
    if directory:
        write_cloud_evidence(metrics,masks,frames,directory)
    assert metrics["changed_terrain_fraction"] >= 0.05
    enabled, cloud = frames[True, 1.0]
    disabled, clear = frames[False, 1.0]
    np.testing.assert_array_equal(cloud["depth"], clear["depth"])
    lit_terrain = (cloud["surface_kind"] == 1) & np.any(clear["geometry_hdr"][..., :3] > 0, axis=-1)
    assert lit_terrain.any()
    changed = np.any(enabled.rgba[..., :3] != disabled.rgba[..., :3], axis=-1)
    assert np.mean(changed[lit_terrain]) >= 0.05
    for name in ("terrain","buildings"):
        receiver=metrics["surfaces"][name]
        assert receiver["lit_pixels"] > 0 and receiver["expected_covered"] > 0
        assert receiver["max_displacement_px"] <= 1.0
    reports=metrics["ablation_certificates"]
    assert reports["cloud_True_sun_1.0"]["effects"]["cloud_shadows"]
    assert not reports["cloud_False_sun_1.0"]["effects"]["cloud_shadows"]
