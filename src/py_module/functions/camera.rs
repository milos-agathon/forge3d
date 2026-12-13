use super::*;

pub(super) fn register_camera_py_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_functions!(
        m,
        crate::camera::camera_look_at,
        crate::camera::camera_perspective,
        crate::camera::camera_orthographic,
        crate::camera::camera_view_proj,
        crate::camera::camera_dof_params,
        crate::camera::camera_f_stop_to_aperture,
        crate::camera::camera_aperture_to_f_stop,
        crate::camera::camera_hyperfocal_distance,
        crate::camera::camera_depth_of_field_range,
        crate::camera::camera_circle_of_confusion,

        crate::geometry::transforms::translate,
        crate::geometry::transforms::rotate_x,
        crate::geometry::transforms::rotate_y,
        crate::geometry::transforms::rotate_z,
        crate::geometry::transforms::scale,
        crate::geometry::transforms::scale_uniform,
        crate::geometry::transforms::compose_trs,
        crate::geometry::transforms::look_at_transform,
        crate::geometry::transforms::multiply_matrices,
        crate::geometry::transforms::invert_matrix,
        crate::geometry::transforms::compute_normal_matrix,
    );
    Ok(())
}
