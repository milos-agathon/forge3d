use crate::core::error::{OrError as _, value_error};
use super::parse::*;
use super::*;

// Use the Python attribute path for both lookup and validation diagnostics.
macro_rules! setting_attr {
    ($parse:ident, $settings:ident.$field:ident) => {
        $parse(
            $settings.getattr(stringify!($field))?.as_gil_ref(),
            concat!(stringify!($settings), ".", stringify!($field)),
        )
    };
}

pub(super) fn parse_light_settings(light: &Bound<'_, PyAny>) -> PyResult<LightSettingsNative> {
    // The input contract still requires a string for every light type.
    let _light_type: String = extract_attr(light, "light_type")?;
    let azimuth = setting_attr!(to_finite_f32, light.azimuth_deg)?;
    let elevation = setting_attr!(to_finite_f32, light.elevation_deg)?;
    let intensity = setting_attr!(to_finite_f32, light.intensity)?.max(0.0);
    let color: Vec<f32> = light
        .getattr("color")?
        .extract().or_value_error("light.color must be a sequence of three floats")?;
    reject_if!(
        color.len() != 3 => PyValueError::new_err("light.color must contain exactly three components")
    );

    let azimuth_rad = azimuth.to_radians();
    let elevation_rad = elevation.to_radians();
    let cos_el = elevation_rad.cos();
    let sin_el = elevation_rad.sin();
    let direction = normalize_direction(
        cos_el * azimuth_rad.cos(),
        cos_el * azimuth_rad.sin(),
        sin_el,
    );

    Ok(LightSettingsNative {
        direction,
        intensity,
        color: [color[0], color[1], color[2]],
    })
}

pub(super) fn parse_triplanar_settings(
    triplanar: &Bound<'_, PyAny>,
) -> PyResult<TriplanarSettingsNative> {
    Ok(TriplanarSettingsNative {
        scale: setting_attr!(to_finite_f32, triplanar.scale)?,
        blend_sharpness: setting_attr!(to_finite_f32, triplanar.blend_sharpness)?,
        normal_strength: setting_attr!(to_finite_f32, triplanar.normal_strength)?,
    })
}

pub(super) fn parse_pom_settings(pom: &Bound<'_, PyAny>) -> PyResult<PomSettingsNative> {
    Ok(PomSettingsNative {
        enabled: extract_attr(pom, "enabled")?,
        scale: setting_attr!(to_finite_f32, pom.scale)?,
        min_steps: extract_attr::<i64>(pom, "min_steps")? as u32,
        max_steps: extract_attr::<i64>(pom, "max_steps")? as u32,
        refine_steps: extract_attr::<i64>(pom, "refine_steps")? as u32,
        shadow: extract_attr(pom, "shadow")?,
        occlusion: extract_attr(pom, "occlusion")?,
    })
}

pub(super) fn parse_lod_settings(lod: &Bound<'_, PyAny>) -> PyResult<LodSettingsNative> {
    Ok(LodSettingsNative {
        level: extract_attr::<i64>(lod, "level")? as i32,
        bias: setting_attr!(to_finite_f32, lod.bias)?,
        lod0_bias: setting_attr!(to_finite_f32, lod.lod0_bias)?,
    })
}

pub(super) fn parse_clamp_settings(clamp: &Bound<'_, PyAny>) -> PyResult<ClampSettingsNative> {
    Ok(ClampSettingsNative {
        height_range: setting_attr!(tuple_to_f32_pair, clamp.height_range)?,
        slope_range: setting_attr!(tuple_to_f32_pair, clamp.slope_range)?,
        ambient_range: setting_attr!(tuple_to_f32_pair, clamp.ambient_range)?,
        shadow_range: setting_attr!(tuple_to_f32_pair, clamp.shadow_range)?,
        occlusion_range: setting_attr!(tuple_to_f32_pair, clamp.occlusion_range)?,
    })
}

pub(super) fn parse_sampling_settings(
    sampling: &Bound<'_, PyAny>,
) -> PyResult<SamplingSettingsNative> {
    Ok(SamplingSettingsNative {
        mag_filter: parse_filter_mode(sampling, "mag_filter")?,
        min_filter: parse_filter_mode(sampling, "min_filter")?,
        mip_filter: parse_filter_mode(sampling, "mip_filter")?,
        anisotropy: extract_attr::<i64>(sampling, "anisotropy")?.clamp(1, 16) as u32,
        address_u: parse_address_mode(sampling, "address_u")?,
        address_v: parse_address_mode(sampling, "address_v")?,
        address_w: parse_address_mode(sampling, "address_w")?,
    })
}

fn validate_pcss_controls(
    pcss_light_radius: f32,
    pcss_blocker_radius: f32,
    pcss_filter_radius: f32,
    light_size: f32,
) -> PyResult<()> {
    for (name, value, allow_zero) in [
        ("pcss_light_radius", pcss_light_radius, true),
        ("pcss_blocker_radius", pcss_blocker_radius, true),
        ("pcss_filter_radius", pcss_filter_radius, true),
        ("light_size", light_size, false),
    ] {
        reject_if!(!value.is_finite() => PyValueError::new_err(format!("{name} must be finite")));
        if value < 0.0 || (!allow_zero && value == 0.0) {
            let operator = if allow_zero { ">=" } else { ">" };
            return Err(PyValueError::new_err(format!(
                "{name} must be {operator} 0"
            )));
        }
    }
    Ok(())
}

fn validate_shadow_dimensions(resolution: i64, cascades: i64) -> PyResult<(u32, u32)> {
    let resolution = u32::try_from(resolution).or_value_error("resolution must fit in u32")?;
    let cascades =
        u32::try_from(cascades).map_err(|_| PyValueError::new_err("cascades must fit in u32"))?;
    crate::shadows::validate_shadow_dimensions(resolution, cascades).map_err(value_error)?;
    Ok((resolution, cascades))
}

pub(super) fn parse_shadow_settings(shadows: &Bound<'_, PyAny>) -> PyResult<ShadowSettingsNative> {
    let softness = shadows.getattr("softness")?.extract().unwrap_or(0.01);
    let pcss_light_radius = extract_attr(shadows, "pcss_light_radius")
        .ok()
        .unwrap_or(0.0);
    let pcss_blocker_radius = extract_attr(shadows, "pcss_blocker_radius")
        .ok()
        .unwrap_or(crate::shadows::DEFAULT_PCSS_BLOCKER_RADIUS_TEXELS);
    let pcss_filter_radius = extract_attr(shadows, "pcss_filter_radius")
        .ok()
        .unwrap_or(crate::shadows::DEFAULT_PCSS_FILTER_RADIUS_TEXELS);
    let light_size = extract_attr(shadows, "light_size")
        .ok()
        .unwrap_or(crate::shadows::DEFAULT_PCSS_LIGHT_SIZE);
    validate_pcss_controls(
        pcss_light_radius,
        pcss_blocker_radius,
        pcss_filter_radius,
        light_size,
    )?;
    let (resolution, cascades) = validate_shadow_dimensions(
        extract_attr::<i64>(shadows, "resolution")?,
        extract_attr::<i64>(shadows, "cascades")?,
    )?;
    Ok(ShadowSettingsNative {
        enabled: shadows.getattr("enabled")?.extract().unwrap_or(true),
        technique: shadows
            .getattr("technique")?
            .extract::<String>()
            .unwrap_or_else(|_| "PCSS".to_string()),
        resolution,
        cascades,
        max_distance: shadows.getattr("max_distance")?.extract().unwrap_or(3000.0),
        softness,
        pcss_light_radius,
        pcss_blocker_radius,
        pcss_filter_radius,
        light_size,
        intensity: shadows.getattr("intensity")?.extract().unwrap_or(1.0),
        slope_scale_bias: shadows
            .getattr("slope_scale_bias")?
            .extract()
            .unwrap_or(0.001),
        depth_bias: shadows.getattr("depth_bias")?.extract().unwrap_or(0.0005),
        normal_bias: shadows.getattr("normal_bias")?.extract().unwrap_or(0.0002),
    })
}

#[cfg(test)]
mod tests {
    use super::{validate_pcss_controls, validate_shadow_dimensions};

    #[test]
    fn native_pcss_boundary_rejects_non_finite_controls() {
        for values in [
            [f32::NAN, 6.0, 4.0, 1.0],
            [0.0, f32::INFINITY, 4.0, 1.0],
            [0.0, 6.0, f32::NEG_INFINITY, 1.0],
            [0.0, 6.0, 4.0, f32::NAN],
        ] {
            assert!(validate_pcss_controls(values[0], values[1], values[2], values[3]).is_err());
        }
    }

    #[test]
    fn native_shadow_decode_rejects_signed_and_invalid_dimensions() {
        for resolution in [-1, 0, 511, 513, i64::MAX] {
            assert!(validate_shadow_dimensions(resolution, 1).is_err());
        }
        for cascades in [-1, 0, 5, i64::MAX] {
            assert!(validate_shadow_dimensions(512, cascades).is_err());
        }
        assert_eq!(
            validate_shadow_dimensions(512, 1).expect("valid dimensions"),
            (512, 1)
        );
        assert_eq!(
            validate_shadow_dimensions(16_384, 1).expect("large power-of-two resolution"),
            (16_384, 1)
        );
    }
}
