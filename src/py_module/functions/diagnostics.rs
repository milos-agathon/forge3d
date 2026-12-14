use super::*;

pub(super) fn register_diagnostics_py_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_functions!(
        m,
        enumerate_adapters,
        device_probe,
        global_memory_metrics,
        set_memory_budget_policy,
        get_memory_budget_policy,
        request_host_visible_allocation_for_test,
        render_debug_pattern_frame,
        numpy_to_exr,

        engine_info,
        determinism_probe,
        report_device,
        c5_build_framegraph_report,
        c6_mt_record_demo,
        c7_async_compute_demo,
        native_degradations,
        _gpu_error_epoch,
        _certificate_shader_hashes,
        terrain_culling_stats,
        terrain_visibility_stats,
        terrain_vt_stats,
        terrain_seam_stats,
        clear_native_degradations,
        capabilities,
        render_execution_report,
        _calling_thread_execution_report,
        _record_terrain_poster_certificate_inputs,
        _call_render_progress,
        begin_render_execution_capture,
        finish_render_execution_capture,
        abort_render_execution_capture,
        sign_render_certificate_digest,
        shader_report,
    );
    Ok(())
}
