use super::*;

pub(super) fn register_astro_py_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_functions! { m;
        astro_body_position, astro_moon_phase, astro_delta_t_seconds, astro_sidereal_time,
        astro_refraction_arcminutes, sky_set_observation, astro_validation_metrics,
        _astro_night_golden_frame,
    }
    Ok(())
}
