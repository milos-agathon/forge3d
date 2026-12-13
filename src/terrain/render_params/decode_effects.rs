use super::parse::{extract_array_attr, extract_attr, read_attrs, read_settings};
use super::*;

pub(super) fn parse_fog_settings(params: &Bound<'_, PyAny>) -> FogSettingsNative {
    read_settings::<FogSettingsNative>(params, "fog", |fog, settings| {
        settings.inscatter = extract_array_attr(fog, "inscatter", settings.inscatter);
        read_attrs!(fog, settings; density, height_falloff, base_height);
    })
}

pub(super) fn parse_reflection_settings(params: &Bound<'_, PyAny>) -> ReflectionSettingsNative {
    read_settings::<ReflectionSettingsNative>(params, "reflection", |reflection, settings| {
        read_attrs!(reflection, settings;
            enabled, intensity, fresnel_power, wave_strength,
            shore_atten_width, water_plane_height,
        );
    })
}

pub(super) fn parse_detail_settings(params: &Bound<'_, PyAny>) -> PyResult<DetailSettingsNative> {
    if let Ok(det) = params.getattr("detail") {
        let enabled: bool = extract_attr(&det, "enabled").unwrap_or(false);
        let detail_scale: f32 = extract_attr(&det, "detail_scale").unwrap_or(2.0);
        let normal_strength: f32 = extract_attr(&det, "normal_strength").unwrap_or(0.3);
        let albedo_noise: f32 = extract_attr(&det, "albedo_noise").unwrap_or(0.1);
        let fade_start: f32 = extract_attr(&det, "fade_start").unwrap_or(50.0);
        let fade_end: f32 = extract_attr(&det, "fade_end").unwrap_or(200.0);
        let detail_normal_path: Option<String> = if det.hasattr("detail_normal_path")? {
            det.getattr("detail_normal_path")?.extract().map_err(|_| {
                PyValueError::new_err("detail_normal_path must be a non-empty string or None")
            })?
        } else {
            None
        };
        reject_if! {
            detail_normal_path
                .as_ref()
                .is_some_and(|path| path.trim().is_empty()) => PyValueError::new_err(
                "detail_normal_path must not be empty",
            ),
        }
        let detail_sigma_px = if det.hasattr("detail_sigma_px")? {
            super::parse::to_finite_f32(
                det.getattr("detail_sigma_px")?.as_gil_ref(),
                "detail_sigma_px",
            )?
        } else {
            3.0
        };
        reject_if!(detail_sigma_px <= 0.0 => PyValueError::new_err("detail_sigma_px must be > 0"));
        let detail_strength = if det.hasattr("detail_strength")? {
            super::parse::to_finite_f32(
                det.getattr("detail_strength")?.as_gil_ref(),
                "detail_strength",
            )?
        } else {
            0.0
        };
        reject_if! {
            via PyValueError::new_err;
            !(0.0..=1.0).contains(&detail_strength) => "detail_strength must be in [0, 1]",
            enabled && detail_strength > 0.0 && detail_normal_path.is_none() =>
                "detail_normal_path is required when detail is enabled and detail_strength > 0",
        }
        Ok(DetailSettingsNative {
            enabled,
            detail_scale,
            normal_strength,
            albedo_noise,
            fade_start,
            fade_end,
            detail_normal_path,
            detail_sigma_px,
            detail_strength,
        })
    } else {
        Ok(DetailSettingsNative::default())
    }
}

pub(super) fn parse_height_ao_settings(params: &Bound<'_, PyAny>) -> HeightAoSettingsNative {
    read_settings::<HeightAoSettingsNative>(params, "height_ao", |ao, settings| {
        read_attrs!(ao, settings;
            enabled, resolution_scale, directions, steps, max_distance, strength, blur,
        );
    })
}

pub(super) fn parse_sun_visibility_settings(
    params: &Bound<'_, PyAny>,
) -> SunVisibilitySettingsNative {
    read_settings::<SunVisibilitySettingsNative>(params, "sun_visibility", |sun, settings| {
        read_attrs!(sun, settings;
            enabled, mode, resolution_scale, samples, steps, max_distance, softness, bias,
        );
    })
}

pub(super) fn parse_bloom_settings(params: &Bound<'_, PyAny>) -> BloomSettingsNative {
    read_settings::<BloomSettingsNative>(params, "bloom", |bloom, settings| {
        read_attrs!(bloom, settings; enabled, threshold, softness, intensity, radius);
    })
}
