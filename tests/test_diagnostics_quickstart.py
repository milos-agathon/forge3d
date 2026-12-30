from forge3d.diagnostics import (
    ValidationReport,
    crs_mismatch_diagnostic,
    estimated_gpu_memory_diagnostic,
    experimental_feature_diagnostic,
    label_rejection_summary_diagnostic,
    missing_glyphs_diagnostic,
    placeholder_fallback_diagnostic,
    pro_gated_path_diagnostic,
    python_public_3dtiles_incomplete_diagnostic,
    unsupported_style_field_diagnostic,
    unsupported_style_layer_type_diagnostic,
    vt_unsupported_family_diagnostic,
)


def test_quickstart_required_inventory_serializes_stably():
    report = ValidationReport(
        diagnostics=[
            crs_mismatch_diagnostic("EPSG:4326", "EPSG:3857", layer_id="roads"),
            missing_glyphs_diagnostic(["é"], layer_id="labels"),
            unsupported_style_field_diagnostic("roads", ["line-gradient"]),
            unsupported_style_layer_type_diagnostic("heat", "heatmap"),
            pro_gated_path_diagnostic("native CityJSON import", layer_id="buildings"),
            placeholder_fallback_diagnostic("zero geometry fallback", layer_id="buildings"),
            experimental_feature_diagnostic("curved labels", layer_id="labels"),
            vt_unsupported_family_diagnostic("normal", layer_id="terrain.vt"),
            python_public_3dtiles_incomplete_diagnostic(layer_id="tiles.3d"),
            estimated_gpu_memory_diagnostic(4096, 2048, layer_id="terrain"),
            label_rejection_summary_diagnostic({"collision": 1}, layer_id="labels"),
        ]
    )

    payload = report.to_dict()
    restored = ValidationReport.from_dict(payload).to_dict()

    assert restored == payload
