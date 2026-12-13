use super::*;

pub(super) fn register_geometry_py_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_functions!(
        m,
        crate::geometry::euclidea_predicate_report_py,
        crate::geometry::euclidea_boolean_fuzz_report_py,
        crate::vector::extrude_polygon_py,
        crate::vector::add_polygons_py,
        crate::vector::add_lines_py,
        crate::vector::add_points_py,
        crate::vector::add_graph_py,
        crate::vector::clear_vectors_py,
        crate::vector::get_vector_counts_py,
        crate::vector::api::extrude_polygon_gpu_py,

        crate::geometry::geometry_extrude_polygon_py,
        crate::geometry::geometry_generate_primitive_py,
        crate::geometry::geometry_validate_mesh_py,
        crate::geometry::geometry_weld_mesh_py,
        crate::geometry::geometry_transform_center_py,
        crate::geometry::geometry_transform_scale_py,
        crate::geometry::geometry_transform_flip_axis_py,
        crate::geometry::geometry_transform_swap_axes_py,
        crate::geometry::geometry_transform_bounds_py,
        crate::geometry::geometry_subdivide_py,
        crate::geometry::geometry_displace_heightmap_py,
        crate::geometry::geometry_displace_procedural_py,
        crate::geometry::geometry_generate_ribbon_py,
        crate::geometry::geometry_generate_tube_py,
        crate::geometry::geometry_generate_thick_polyline_py,
        crate::geometry::geometry_generate_tangents_py,
        crate::geometry::geometry_attach_tangents_py,
        crate::geometry::geometry_subdivide_adaptive_py,
        crate::geometry::geometry_simplify_mesh_py,

        crate::render::instancing::geometry_instance_mesh_py,
        crate::render::instancing::gpu_instancing_available_py,
        crate::render::instancing::geometry_instance_mesh_gpu_stub_py,
    );
    #[cfg(feature = "enable-gpu-instancing")]
    {
        add_functions!(
            m,
            crate::render::instancing::geometry_instance_mesh_gpu_py,
            crate::render::instancing::geometry_instance_mesh_gpu_render_py,
        );
    }

    m.add_function(wrap_pyfunction!(crate::geometry::grid::grid_generate, m)?)?;
    Ok(())
}
