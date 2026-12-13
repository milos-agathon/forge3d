use super::*;

pub(super) fn register_labels_py_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<crate::labels::py_text::PyShapedText>()?;
    add_functions! { m;
        reserve_label_depth_host_allocation_py, declutter_py, declutter_optimal_py,
        layout_label_candidates_py, text_shape_py, rasterize_shaped_run_py,
        compiled_label_svg_path_py, rasterize_svg_path_py, bake_msdf_atlas_py,
        bake_msdf_atlas_shaped_py,
    }
    Ok(())
}
