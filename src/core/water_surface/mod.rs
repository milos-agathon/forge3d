// B11: Water Surface Color Toggle - Configurable water surface rendering system
// Provides pipeline uniform controlling water albedo/hue with Python setter
// Supports water tint toggling, transparency, and basic wave animation

use glam::{Mat4, Vec2, Vec3};
use wgpu::{
    BindGroup, BindGroupLayout, Device, Queue, RenderPipeline,
    Sampler, TextureFormat, TextureView,
};

use crate::core::resource_tracker::{TrackedBuffer, TrackedTexture};

mod constructor;
mod controls;
mod render;
mod uniforms;

/// Water surface rendering modes
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WaterSurfaceMode {
    Disabled,
    Transparent,
    Reflective,
    Animated,
}

settings_with_defaults! {
    /// Water surface configuration parameters
    #[derive(Debug, Clone)]
    pub struct WaterSurfaceParams {
        pub mode: WaterSurfaceMode = WaterSurfaceMode::Transparent,
        pub size: f32 = 1000.0,
        pub height: f32 = 0.0,
        pub alpha: f32 = 0.7,
        pub base_color: Vec3 = Vec3::new(0.1, 0.3, 0.6),
        pub hue_shift: f32 = 0.0,
        pub tint_color: Vec3 = Vec3::new(0.0, 0.8, 1.0),
        pub tint_strength: f32 = 0.2,
        pub wave_amplitude: f32 = 0.1,
        pub wave_frequency: f32 = 2.0,
        pub wave_speed: f32 = 1.0,
        pub ripple_scale: f32 = 1.0,
        pub ripple_speed: f32 = 0.5,
        pub flow_direction: Vec2 = Vec2::new(1.0, 0.0),
        pub reflection_strength: f32 = 0.8,
        pub refraction_strength: f32 = 0.3,
        pub fresnel_power: f32 = 5.0,
        pub roughness: f32 = 0.1,
        pub foam_enabled: bool = false,
        pub foam_width_px: f32 = 2.0,
        pub foam_intensity: f32 = 0.85,
        pub foam_noise_scale: f32 = 20.0,
        pub debug_mode: u32 = 0,
    }
}

/// Water surface uniforms structure (must match WGSL exactly)
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WaterSurfaceUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub world_transform: [[f32; 4]; 4],
    pub surface_params: [f32; 4],
    pub color_params: [f32; 4],
    pub wave_params: [f32; 4],
    pub tint_params: [f32; 4],
    pub lighting_params: [f32; 4],
    pub animation_params: [f32; 4],
    pub foam_params: [f32; 4],
    pub debug_params: [f32; 4],
}

impl Default for WaterSurfaceUniforms {
    fn default() -> Self {
        let params = WaterSurfaceParams::default();
        // Keep the configured foam intensity until the first live update.
        Self::from_params(&params, 1.0, params.foam_intensity)
    }
}

impl WaterSurfaceUniforms {
    fn from_params(p: &WaterSurfaceParams, enabled: f32, foam_intensity: f32) -> Self {
        let world = Mat4::from_translation(Vec3::new(0.0, p.height, 0.0));
        Self {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            world_transform: world.to_cols_array_2d(),
            surface_params: [p.size, p.height, enabled, p.alpha],
            color_params: p.base_color.extend(p.hue_shift).to_array(),
            wave_params: [p.wave_amplitude, p.wave_frequency, p.wave_speed, 0.0],
            tint_params: p.tint_color.extend(p.tint_strength).to_array(),
            lighting_params: [
                p.reflection_strength,
                p.refraction_strength,
                p.fresnel_power,
                p.roughness,
            ],
            animation_params: [p.ripple_scale, p.ripple_speed, p.flow_direction.x, p.flow_direction.y],
            foam_params: [p.foam_width_px, foam_intensity, p.foam_noise_scale, 0.0],
            debug_params: [0.0; 4],
        }
    }
}

/// Main water surface rendering system
pub struct WaterSurfaceRenderer {
    pub uniforms: WaterSurfaceUniforms,
    pub params: WaterSurfaceParams,
    pub uniform_buffer: TrackedBuffer,
    pub water_pipeline: RenderPipeline,
    pub bind_group_layout: BindGroupLayout,
    pub bind_group: BindGroup,
    pub mask_bind_group_layout: BindGroupLayout,
    pub mask_bind_group: BindGroup,
    pub mask_texture: TrackedTexture,
    pub mask_view: TextureView,
    pub mask_sampler: Sampler,
    pub mask_size: (u32, u32),
    pub vertex_buffer: TrackedBuffer,
    pub index_buffer: TrackedBuffer,
    pub index_count: u32,
    pub animation_time: f32,
    pub enabled: bool,
}
