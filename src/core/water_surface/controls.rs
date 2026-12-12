use crate::core::gpu_types::{DeviceSetup as _, QueueUpload as _};
use super::*;
use crate::core::{error::RenderResult, gpu_types::binding};

impl WaterSurfaceRenderer {
    pub fn update_params(&mut self, params: WaterSurfaceParams) {
        self.params = params;
        self.update_uniforms();
    }

    pub fn set_mode(&mut self, mode: WaterSurfaceMode) {
        self.params.mode = mode;
        self.enabled = mode != WaterSurfaceMode::Disabled;
        self.update_uniforms();
    }

    pub fn set_height(&mut self, height: f32) {
        self.params.height = height;
        self.update_uniforms();
    }

    pub fn set_size(&mut self, size: f32) {
        self.params.size = size;
        self.update_uniforms();
    }

    pub fn set_base_color(&mut self, color: Vec3) {
        self.params.base_color = color;
        self.update_uniforms();
    }

    pub fn set_hue_shift(&mut self, hue_shift: f32) {
        self.params.hue_shift = hue_shift;
        self.update_uniforms();
    }

    pub fn set_tint(&mut self, tint_color: Vec3, tint_strength: f32) {
        assign_fields!(self.params; locals => tint_color, tint_strength);
        self.update_uniforms();
    }

    pub fn set_alpha(&mut self, alpha: f32) {
        self.params.alpha = alpha.clamp(0.0, 1.0);
        self.update_uniforms();
    }

    pub fn set_wave_params(&mut self, amplitude: f32, frequency: f32, speed: f32) {
        self.params.wave_amplitude = amplitude;
        self.params.wave_frequency = frequency;
        self.params.wave_speed = speed;
        self.update_uniforms();
    }

    pub fn set_flow_direction(&mut self, direction: Vec2) {
        self.params.flow_direction = direction.normalize();
        self.update_uniforms();
    }

    pub fn set_lighting_params(
        &mut self,
        reflection_strength: f32,
        refraction_strength: f32,
        fresnel_power: f32,
        roughness: f32,
    ) {
        assign_fields!(self.params; locals =>
            reflection_strength, refraction_strength, fresnel_power, roughness,
        );
        self.update_uniforms();
    }

    pub fn set_foam_params(&mut self, width_px: f32, intensity: f32, noise_scale: f32) {
        self.params.foam_width_px = width_px.max(0.0);
        self.params.foam_intensity = intensity.clamp(0.0, 1.0);
        self.params.foam_noise_scale = noise_scale.max(1.0);
        self.update_uniforms();
    }

    pub fn set_foam_enabled(&mut self, enabled: bool) {
        self.params.foam_enabled = enabled;
        self.update_uniforms();
    }

    pub fn set_debug_mode(&mut self, mode: u32) {
        self.params.debug_mode = mode;
        self.update_uniforms();
    }

    pub fn upload_water_mask(
        &mut self,
        device: &Device,
        queue: &Queue,
        data: &[u8],
        width: u32,
        height: u32,
    ) -> RenderResult<()> {
        assert_eq!(
            data.len() as u32,
            width * height,
            "mask data must be width*height bytes"
        );
        self.mask_size = (width, height);
        self.mask_texture = device.tracked_sampled_upload(
            "water_mask_texture", [width, height], TextureFormat::R8Unorm,
        )?;
        self.mask_view = self.mask_texture.default_view();
        self.mask_bind_group = device.bind_group(
            "water_surface_mask_bind_group", &self.mask_bind_group_layout,
            &binding::texture_sampler(&self.mask_view, &self.mask_sampler),
        );
        queue.write_image_2d(&self.mask_texture, data, width, width, height);
        self.uniforms.foam_params[3] = 1.0;
        Ok(())
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.params.mode = WaterSurfaceMode::Disabled;
        } else if self.params.mode == WaterSurfaceMode::Disabled {
            self.params.mode = WaterSurfaceMode::Transparent;
        }
        self.update_uniforms();
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled && self.params.mode != WaterSurfaceMode::Disabled
    }

    pub fn set_camera(&mut self, view_proj: Mat4) {
        self.uniforms.view_proj = view_proj.to_cols_array_2d();
    }

    pub fn update(&mut self, delta_time: f32) {
        self.animation_time += delta_time;
        self.uniforms.wave_params[3] = self.animation_time;
    }
}
