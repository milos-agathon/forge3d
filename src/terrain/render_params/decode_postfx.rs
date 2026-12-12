use super::parse::{
    extract_attr, extract_optional_value, read_attrs, read_optional_settings, read_settings,
};
use super::*;

pub(super) fn parse_tonemap_settings(params: &Bound<'_, PyAny>) -> TonemapSettingsNative {
    read_settings::<TonemapSettingsNative>(params, "tonemap", |tonemap, settings| {
        apply_if!(let Ok(operator) = extract_attr::<String>(tonemap, "operator") =>
            settings.operator_index = TonemapSettingsNative::operator_from_str(&operator));
        read_attrs!(tonemap, settings;
            white_point, lut_enabled, lut_path, lut_strength,
            white_balance_enabled, temperature, tint,
        );
    })
}

pub(super) fn parse_aov_settings(params: &Bound<'_, PyAny>) -> AovSettingsNative {
    read_optional_settings::<AovSettingsNative>(params, "aov", |aov, settings| {
        read_attrs!(aov, settings;
            enabled, albedo, normal, depth, transmittance, in_scatter,
            cloud_shadow, optical_depth, source_id,
        );
        settings.output_dir = extract_optional_value(aov, "output_dir");
        read_attrs!(aov, settings; format, building_id);
    })
}

pub(super) fn parse_screen_space_settings(params: &Bound<'_, PyAny>) -> ScreenSpaceSettingsNative {
    read_optional_settings::<ScreenSpaceSettingsNative>(params, "screen_space", |screen_space, settings| {
        read_attrs!(screen_space, settings;
            ssao_enabled, ssgi_enabled, ssr_enabled, taa_enabled, enabled,
            ssao_radius, ssao_intensity, ssgi_intensity, ssr_intensity, temporal_alpha,
        );
        settings.enabled |= settings.ssao_enabled
            || settings.ssgi_enabled
            || settings.ssr_enabled
            || settings.taa_enabled;
    })
}

pub(super) fn parse_dof_settings(params: &Bound<'_, PyAny>) -> DofSettingsNative {
    read_optional_settings::<DofSettingsNative>(params, "dof", |dof, settings| {
        let method = extract_attr::<String>(dof, "method").ok();
        let quality = extract_attr::<String>(dof, "quality").ok();
        settings.tilt_pitch = extract_attr::<f32>(dof, "tilt_pitch").unwrap_or(0.0).to_radians();
        settings.tilt_yaw = extract_attr::<f32>(dof, "tilt_yaw").unwrap_or(0.0).to_radians();
        read_attrs!(dof, settings; enabled, f_stop, focus_distance, focal_length);
        apply_if!(method.as_deref() == Some("separable") =>
            settings.method = DofMethodNative::Separable);
        settings.quality = match quality.as_deref() {
            Some("low") => DofQualityNative::Low,
            Some("high") => DofQualityNative::High,
            Some("ultra") => DofQualityNative::Ultra,
            _ => DofQualityNative::Medium,
        };
        read_attrs!(dof, settings; show_coc, debug_mode);
    })
}

pub(super) fn parse_motion_blur_settings(params: &Bound<'_, PyAny>) -> MotionBlurSettingsNative {
    read_optional_settings::<MotionBlurSettingsNative>(params, "motion_blur", |motion, settings| {
        settings.seed = extract_optional_value(motion, "seed");
        read_attrs!(motion, settings;
            enabled, samples, shutter_open, shutter_close, cam_phi_delta,
            cam_theta_delta, cam_radius_delta,
        );
    })
}

pub(super) fn parse_lens_effects_settings(params: &Bound<'_, PyAny>) -> LensEffectsSettingsNative {
    read_optional_settings::<LensEffectsSettingsNative>(params, "lens_effects", |lens, settings| {
        read_attrs!(lens, settings;
            enabled, distortion, chromatic_aberration, vignette_strength,
            vignette_radius, vignette_softness,
        );
    })
}

pub(super) fn parse_denoise_settings(params: &Bound<'_, PyAny>) -> DenoiseSettingsNative {
    read_optional_settings::<DenoiseSettingsNative>(params, "denoise", |denoise, settings| {
        let method = extract_attr::<String>(denoise, "method").ok();
        read_attrs!(denoise, settings; enabled);
        settings.method = match method.as_deref() {
            Some("oidn") => DenoiseMethodNative::Oidn,
            Some("none") => DenoiseMethodNative::None,
            _ => DenoiseMethodNative::Atrous,
        };
        read_attrs!(denoise, settings; iterations, sigma_color, sigma_normal, sigma_depth, edge_stopping);
    })
}
