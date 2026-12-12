use super::*;

pub(super) fn register_interactive_py_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_functions! { m;
        open_viewer, open_terrain_viewer, run_interactive_viewer_cli, set_point_shape_mode,
        set_point_lod_threshold, is_weighted_oit_available, vector_oit_and_pick_demo,
        vector_render_oit_py, vector_render_oit_edl_py, vector_render_pick_map_py,
        vector_render_oit_and_pick_py, vector_render_polygons_fill_py, vector_render_analytic_py,
        vector_coverage_primitives_py, _vector_render_coverage_ablation_py, configure_csm,
        set_csm_enabled, set_csm_light_direction, set_csm_pcf_kernel, set_csm_bias_params,
        set_csm_debug_mode, get_csm_cascade_info, validate_csm_peter_panning, _pt_render_gpu_mesh,
        hybrid_render,
    }
    Ok(())
}
