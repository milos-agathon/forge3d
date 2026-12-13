use super::*;

pub(crate) fn register_geodesy_py_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_functions!(
        m,
        crate::py_functions::solar_position,
        crate::py_functions::terrain_viewshed,
        crate::py_functions::terrain_shadow_mask,
        crate::py_functions::terrain_shadow_tip,
        crate::py_functions::body_info,
        crate::py_functions::areoid_undulation,
        crate::py_functions::geoid_undulation,
        crate::py_functions::orthometric_to_ellipsoidal,
        crate::py_functions::ellipsoidal_to_orthometric,
        crate::py_functions::geodesic_inverse,
        crate::py_functions::geodesic_direct,
        crate::py_functions::wgs84_to_ecef,
        crate::py_functions::ecef_to_wgs84,
        crate::py_functions::dem_orthometric_to_ellipsoidal,
    );
    Ok(())
}
