use super::types::ViewerTerrainPbrConfig;
use crate::viewer::viewer_enums::{
    ViewerDenoiseConfig, ViewerDofConfig, ViewerHeightAoConfig, ViewerLensEffectsConfig,
    ViewerMaterialLayerConfig, ViewerMotionBlurConfig, ViewerSunVisConfig, ViewerTonemapConfig,
    ViewerVectorOverlayConfig, ViewerVolumetricsConfig,
};
use std::path::PathBuf;

impl ViewerTerrainPbrConfig {
    #[allow(clippy::too_many_arguments)]
    pub fn apply_updates(
        &mut self,
        enabled: Option<bool>,
        hdr_path: Option<String>,
        ibl_intensity: Option<f32>,
        hdr_rotate_deg: Option<f32>,
        shadow_technique: Option<String>,
        shadow_map_res: Option<u32>,
        exposure: Option<f32>,
        msaa: Option<u32>,
        normal_strength: Option<f32>,
        height_ao: Option<ViewerHeightAoConfig>,
        sun_visibility: Option<ViewerSunVisConfig>,
        materials: Option<ViewerMaterialLayerConfig>,
        vector_overlay: Option<ViewerVectorOverlayConfig>,
        tonemap: Option<ViewerTonemapConfig>,
        denoise: Option<ViewerDenoiseConfig>,
        debug_mode: Option<u32>,
    ) {
        apply_if! {
            let Some(v) = enabled => self.enabled = v,
            let Some(p) = hdr_path => self.hdr_path = Some(PathBuf::from(p)),
            let Some(v) = ibl_intensity => self.ibl_intensity = v.max(0.0),
            let Some(v) = hdr_rotate_deg => self.hdr_rotate_deg = v.rem_euclid(360.0),
        }
        if let Some(t) = shadow_technique {
            let t_lower = t.to_lowercase();
            let supported = t_lower == "none"
                || crate::lighting::types::ShadowTechnique::from_name(&t_lower).is_some_and(
                    |technique| technique != crate::lighting::types::ShadowTechnique::CSM,
                );
            apply_if!(supported => self.shadow_technique = t_lower)
        }
        apply_if! {
            let Some(r) = shadow_map_res => self.shadow_map_res = r.clamp(512, 8192),
            let Some(e) = exposure => self.exposure = e.max(0.0),
            let Some(m) = msaa => self.msaa = match m {
                1 | 4 | 8 => m,
                _ => 1,
            },
            let Some(n) = normal_strength => self.normal_strength = n.clamp(0.0, 10.0),
        }
        if let Some(ao) = height_ao {
            self.height_ao.enabled = ao.enabled;
            self.height_ao.directions = ao.directions.clamp(4, 16);
            self.height_ao.steps = ao.steps.clamp(8, 64);
            self.height_ao.max_distance = ao.max_distance.max(0.0);
            self.height_ao.strength = ao.strength.clamp(0.0, 2.0);
            self.height_ao.resolution_scale = ao.resolution_scale.clamp(0.1, 1.0);
        }
        if let Some(sv) = sun_visibility {
            self.sun_visibility.enabled = sv.enabled;
            self.sun_visibility.mode = select_value!(sv.mode == "hard" =>
                "hard".to_string(); otherwise "soft".to_string());
            self.sun_visibility.samples = sv.samples.clamp(1, 16);
            self.sun_visibility.steps = sv.steps.clamp(8, 64);
            self.sun_visibility.max_distance = sv.max_distance.max(0.0);
            self.sun_visibility.softness = sv.softness.clamp(0.0, 4.0);
            self.sun_visibility.bias = sv.bias.clamp(0.0, 0.1);
            self.sun_visibility.resolution_scale = sv.resolution_scale.clamp(0.1, 1.0);
        }
        if let Some(mat) = materials {
            self.materials.snow_enabled = mat.snow_enabled;
            self.materials.snow_altitude_min = mat.snow_altitude_min.max(0.0);
            self.materials.snow_altitude_blend = mat.snow_altitude_blend.max(0.0);
            self.materials.snow_slope_max = mat.snow_slope_max.clamp(0.0, 90.0);
            self.materials.rock_enabled = mat.rock_enabled;
            self.materials.rock_slope_min = mat.rock_slope_min.clamp(0.0, 90.0);
            self.materials.wetness_enabled = mat.wetness_enabled;
            self.materials.wetness_strength = mat.wetness_strength.clamp(0.0, 1.0);
        }
        if let Some(vo) = vector_overlay {
            self.vector_overlay.depth_test = vo.depth_test;
            self.vector_overlay.depth_bias = vo.depth_bias.max(0.0);
            self.vector_overlay.halo_enabled = vo.halo_enabled;
            self.vector_overlay.halo_width = vo.halo_width.max(0.0);
            self.vector_overlay.halo_color = vo.halo_color;
        }
        if let Some(tm) = tonemap {
            let valid_ops = [
                "reinhard",
                "reinhard_extended",
                "aces",
                "uncharted2",
                "exposure",
            ];
            apply_if!(valid_ops.contains(&tm.operator.to_lowercase().as_str()) =>
                self.tonemap.operator = tm.operator.to_lowercase());
            self.tonemap.white_point = tm.white_point.max(0.1);
            self.tonemap.white_balance_enabled = tm.white_balance_enabled;
            self.tonemap.temperature = tm.temperature.clamp(2000.0, 12000.0);
            self.tonemap.tint = tm.tint.clamp(-1.0, 1.0);
        }
        if let Some(dn) = denoise {
            assign_fields!(self.denoise; from dn => enabled, method);
            self.denoise.iterations = dn.iterations.clamp(1, 8);
            self.denoise.sigma_color = dn.sigma_color.max(0.1);
        }
        apply_if!(let Some(d) = debug_mode => self.debug_mode = d)
    }

    pub fn apply_lens_effects(&mut self, config: ViewerLensEffectsConfig) {
        self.lens_effects.enabled = config.enabled;
        self.lens_effects.vignette_strength = config.vignette_strength.clamp(0.0, 1.0);
        self.lens_effects.vignette_radius = config.vignette_radius.clamp(0.1, 1.0);
        self.lens_effects.vignette_softness = config.vignette_softness.clamp(0.1, 1.0);
        self.lens_effects.distortion = config.distortion.clamp(-0.5, 0.5);
        self.lens_effects.chromatic_aberration = config.chromatic_aberration.clamp(0.0, 0.1);
    }

    pub fn apply_dof(&mut self, config: ViewerDofConfig) {
        self.dof.enabled = config.enabled;
        let clamped_f_stop = config.f_stop.clamp(1.4, 22.0);
        self.dof.f_stop = clamped_f_stop;
        self.dof.focus_distance = config.focus_distance.max(1.0);
        self.dof.focal_length = config.focal_length.clamp(10.0, 200.0);
        self.dof.quality = match config.quality.to_lowercase().as_str() {
            "low" => 4,
            "medium" => 8,
            "high" => 16,
            "ultra" => 32,
            _ => 8,
        };
        self.dof.tilt_pitch = config.tilt_pitch.to_radians();
        self.dof.tilt_yaw = config.tilt_yaw.to_radians();

        let base_strength = 50.0;
        let reference_f_stop = 1.4;
        self.dof.blur_strength = base_strength * (reference_f_stop / clamped_f_stop);
    }

    pub fn apply_motion_blur(&mut self, config: ViewerMotionBlurConfig) {
        self.motion_blur.enabled = config.enabled;
        self.motion_blur.samples = config.samples.clamp(1, 64);
        self.motion_blur.shutter_open = config.shutter_open.clamp(0.0, 1.0);
        self.motion_blur.shutter_close = config.shutter_close.clamp(0.0, 1.0);
        self.motion_blur.cam_phi_delta = config.cam_phi_delta;
        self.motion_blur.cam_theta_delta = config.cam_theta_delta;
        self.motion_blur.cam_radius_delta = config.cam_radius_delta;
    }

    pub fn apply_volumetrics(&mut self, config: ViewerVolumetricsConfig) {
        assign_fields!(self.volumetrics; from config => enabled, mode);
        self.volumetrics.density = config.density.clamp(0.0, 0.5);
        self.volumetrics.height_falloff = config.height_falloff.clamp(0.0, 4.0);
        self.volumetrics.scattering = config.scattering.clamp(0.0, 1.0);
        self.volumetrics.absorption = config.absorption.clamp(0.0, 1.0);
        self.volumetrics.light_shafts = config.light_shafts;
        self.volumetrics.shaft_intensity = config.shaft_intensity.clamp(0.0, 10.0);
        self.volumetrics.steps = config.steps.clamp(8, 128);
        self.volumetrics.half_res = config.half_res;
        self.volumetrics.density_volumes = crate::util::map_collect(
            config.density_volumes.into_iter(),
            |volume| record_fields!(super::types::DensityVolumeConfig; (from volume;
                preset, center, size, resolution, density_scale, edge_softness, noise_strength,
                floor_offset, ceiling, plume_spread, wind, seed,
            )),
        );
    }

    pub fn to_display_string(&self) -> String {
        let mut parts = vec![
            format!("PBR: {}", if self.enabled { "ON" } else { "OFF" }),
            format!(
                "shadow={} res={}",
                self.shadow_technique, self.shadow_map_res
            ),
            format!(
                "IBL={:.2} rot={:.1} exp={:.2}",
                self.ibl_intensity, self.hdr_rotate_deg, self.exposure
            ),
            format!("msaa={} normal={:.2}", self.msaa, self.normal_strength),
        ];
        apply_if! {
            self.height_ao.enabled => parts.push(format!(
                "height_ao=ON dirs={} steps={}",
                self.height_ao.directions, self.height_ao.steps
            )),
            self.sun_visibility.enabled => parts.push(format!(
                "sun_vis={} samples={} steps={}",
                self.sun_visibility.mode, self.sun_visibility.samples, self.sun_visibility.steps
            )),
            self.materials.snow_enabled || self.materials.rock_enabled => parts.push(format!(
                "materials: snow={} rock={}",
                self.materials.snow_enabled, self.materials.rock_enabled
            )),
            self.vector_overlay.depth_test || self.vector_overlay.halo_enabled =>
                parts.push(format!(
                    "overlay: depth={} halo={}",
                    self.vector_overlay.depth_test, self.vector_overlay.halo_enabled
                )),
            !self.volumetrics.density_volumes.is_empty() => parts.push(format!(
                "hetero_volumes={}",
                self.volumetrics.density_volumes.len()
            )),
        }
        parts.push(format!("tonemap={}", self.tonemap.operator));
        parts.join(" | ")
    }
}
