// src/core/reflections.rs
// Planar Reflections implementation with render-to-texture and clip plane support (B5)
// RELEVANT FILES: shaders/planar_reflections.wgsl, python/forge3d/lighting.py, tests/test_b5_reflections.py

use crate::core::{gpu_types::DeviceSetup as _, error::RenderResult};
use crate::core::gpu_types::{RenderPassExt as _, color_attachment as gpu_color_attachment};
use crate::core::resource_tracker::{tracked_empty_uniform_buffer, TrackedBuffer, TrackedTexture};
use glam::{Mat4, Vec3};
use wgpu::{
    BindGroup, CommandEncoder, Device, Queue, RenderPass, Sampler, TextureFormat, TextureView,
};

// Re-export types and math helpers
pub use super::reflections_math::{
    calculate_fresnel, clip_frustum_to_plane, create_reflection_matrix, distance_to_plane,
    is_above_plane, reflect_point_across_plane,
};
pub use super::reflections_types::{
    PlanarReflectionUniforms, ReflectionPlane, ReflectionQuality, REFLECTION_DISABLED,
    REFLECTION_ENABLED, REFLECTION_PASS,
};

/// Planar reflection renderer
pub struct PlanarReflectionRenderer {
    /// Configuration
    pub uniforms: PlanarReflectionUniforms,
    /// Uniform buffer
    pub uniform_buffer: TrackedBuffer,
    /// Reflection render target (color)
    pub reflection_texture: TrackedTexture,
    /// Reflection depth buffer
    pub reflection_depth: TrackedTexture,
    /// Reflection texture view for sampling
    pub reflection_view: TextureView,
    /// Reflection depth view for rendering
    pub reflection_depth_view: TextureView,
    /// Reflection render target view for rendering
    pub reflection_render_view: TextureView,
    /// Reflection sampler
    pub reflection_sampler: Sampler,
    /// Bind group for reflection resources
    pub bind_group: Option<BindGroup>,
    /// Quality setting
    pub quality: ReflectionQuality,
}

impl PlanarReflectionRenderer {
    /// Create a new planar reflection renderer
    pub fn new(device: &Device, quality: ReflectionQuality) -> RenderResult<Self> {
        let resolution = quality.resolution();

        // Create uniform buffer
        let uniform_buffer = tracked_empty_uniform_buffer::<PlanarReflectionUniforms>(
            device,
            "planar_reflection_uniforms",
        )?;

        // Create reflection render target
        // Use 8-bit UNORM for performance; reflection pass content does not require HDR
        let reflection_texture = device.tracked_sampled_target(
            "planar_reflection_texture", [resolution, resolution], TextureFormat::Rgba8Unorm,
        )?;

        // Create reflection depth buffer
        let reflection_depth = device.tracked_sampled_target(
            "planar_reflection_depth", [resolution, resolution], TextureFormat::Depth32Float,
        )?;

        // Create texture views
        let reflection_view = reflection_texture.default_view();
        let reflection_depth_view = reflection_depth.default_view();
        let reflection_render_view =
            reflection_texture.default_view();

        // Create reflection sampler with linear filtering for smooth reflections
        let reflection_sampler =
            device.linear_sampler("planar_reflection_sampler", wgpu::FilterMode::Linear);

        let mut uniforms = PlanarReflectionUniforms::default();
        uniforms.reflection_resolution = resolution as f32;
        uniforms.blur_kernel_size = quality.blur_kernel_size();
        uniforms.max_blur_radius = quality.max_blur_radius();
        uniforms.camera_position = [0.0, 0.0, 0.0, 1.0];

        Ok(Self {
            uniforms,
            uniform_buffer,
            reflection_texture,
            reflection_depth,
            reflection_view,
            reflection_depth_view,
            reflection_render_view,
            reflection_sampler,
            bind_group: None,
            quality,
        })
    }

    /// Set reflection plane
    pub fn set_reflection_plane(&mut self, normal: Vec3, point: Vec3, size: Vec3) {
        self.uniforms.reflection_plane = ReflectionPlane::new(normal, point, size);
    }

    /// Update reflection camera matrices
    pub fn update_reflection_camera(
        &mut self,
        camera_pos: Vec3,
        camera_target: Vec3,
        camera_up: Vec3,
        projection: Mat4,
    ) {
        self.uniforms.reflection_plane.update_matrices(
            camera_pos,
            camera_target,
            camera_up,
            projection,
        );
        self.uniforms.camera_position = [camera_pos.x, camera_pos.y, camera_pos.z, 1.0];
    }

    /// Set reflection intensity
    pub fn set_intensity(&mut self, intensity: f32) {
        self.uniforms.reflection_intensity = intensity.clamp(0.0, 1.0);
    }

    /// Set Fresnel power
    pub fn set_fresnel_power(&mut self, power: f32) {
        self.uniforms.fresnel_power = power.max(0.1);
    }

    /// Set distance fade parameters
    pub fn set_distance_fade(&mut self, start: f32, end: f32) {
        self.uniforms.distance_fade_start = start;
        self.uniforms.distance_fade_end = end.max(start);
    }

    /// Enable/disable reflections
    pub fn set_enabled(&mut self, enabled: bool) {
        self.uniforms.enable_reflections = select_value!(enabled =>
            REFLECTION_ENABLED; otherwise REFLECTION_DISABLED);
    }

    /// Mark uniforms for reflection render pass (clip plane active, no sampling)
    pub fn set_reflection_pass_mode(&mut self) {
        self.uniforms.enable_reflections = REFLECTION_PASS;
    }

    /// Set debug mode
    pub fn set_debug_mode(&mut self, mode: u32) {
        self.uniforms.debug_mode = mode;
    }

    /// Upload uniform data to GPU
    pub fn upload_uniforms(&self, queue: &Queue) {
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&self.uniforms));
    }

    /// Begin reflection render pass
    pub fn begin_reflection_pass<'a>(&'a self, encoder: &'a mut CommandEncoder) -> RenderPass<'a> {
        use crate::core::gpu_types::depth_attachment;
        encoder.render_pass(
            "planar_reflection_pass",
            &[Some(gpu_color_attachment(
                &self.reflection_render_view,
                wgpu::LoadOp::Clear(record_fields!(wgpu::Color; (value 0.0; r, g, b, a))),
            ))],
            Some(depth_attachment(
                &self.reflection_depth_view,
                wgpu::LoadOp::Clear(1.0),
            )),
        )
    }

    /// Create bind group for reflection resources
    pub fn create_bind_group(&mut self, device: &Device, layout: &wgpu::BindGroupLayout) {
        let bind_group = device.bind_buffer_texture_pair(
            "planar_reflection_bind_group", layout,
            &self.uniform_buffer,
            &self.reflection_view,
            &self.reflection_sampler,
            &self.reflection_depth_view,
        );

        self.bind_group = Some(bind_group);
    }

    /// Get bind group for rendering
    pub fn bind_group(&self) -> Option<&BindGroup> {
        self.bind_group.as_ref()
    }

    /// Calculate estimated frame cost percentage
    pub fn estimate_frame_cost(&self) -> f32 {
        let resolution_factor = (self.quality.resolution() as f32 / 1024.0).powi(2);
        let blur_factor = self.uniforms.blur_kernel_size as f32 / 5.0;

        // Base cost is ~5% for medium quality
        let base_cost = 5.0;
        base_cost * resolution_factor * blur_factor
    }

    /// Check if estimated frame cost meets B5 requirement (<= 15%).
    pub fn meets_performance_requirement(&self) -> bool {
        self.estimate_frame_cost() <= 15.0
    }

    /// Get reflection texture resolution
    pub fn resolution(&self) -> u32 {
        self.quality.resolution()
    }

    /// Get WGSL shader source
    pub fn shader_source() -> &'static str {
        include_str!("../shaders/planar_reflections.wgsl")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reflection_matrix_creation() {
        let normal = Vec3::new(0.0, 1.0, 0.0);
        let distance = 0.0;

        let reflection_matrix = create_reflection_matrix(normal, distance);
        let point = Vec3::new(1.0, 2.0, 3.0);
        let reflected = reflection_matrix.transform_point3(point);

        assert!((reflected.x - 1.0).abs() < f32::EPSILON);
        assert!((reflected.y - (-2.0)).abs() < f32::EPSILON);
        assert!((reflected.z - 3.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_reflect_point_across_plane() {
        let point = Vec3::new(1.0, 2.0, 3.0);
        let plane_normal = Vec3::new(0.0, 1.0, 0.0);
        let plane_distance = 0.0;

        let reflected = reflect_point_across_plane(point, plane_normal, plane_distance);

        assert!((reflected.x - 1.0).abs() < f32::EPSILON);
        assert!((reflected.y - (-2.0)).abs() < f32::EPSILON);
        assert!((reflected.z - 3.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_distance_to_plane() {
        let point = Vec3::new(0.0, 5.0, 0.0);
        let plane_normal = Vec3::new(0.0, 1.0, 0.0);
        let plane_distance = -2.0;

        let distance = distance_to_plane(point, plane_normal, plane_distance);
        assert!((distance - 3.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_fresnel_calculation() {
        let view_dir = Vec3::new(0.0, 1.0, 0.0);
        let surface_normal = Vec3::new(0.0, 1.0, 0.0);
        let fresnel_power = 5.0;

        let fresnel = calculate_fresnel(view_dir, surface_normal, fresnel_power);
        assert!(fresnel < 0.1);

        let grazing_view = Vec3::new(1.0, 0.01, 0.0).normalize();
        let grazing_fresnel = calculate_fresnel(grazing_view, surface_normal, fresnel_power);
        assert!(grazing_fresnel > 0.8);
    }

    #[test]
    fn test_quality_settings() {
        assert_eq!(ReflectionQuality::Low.resolution(), 512);
        assert!(
            ReflectionQuality::Ultra.blur_kernel_size() > ReflectionQuality::Low.blur_kernel_size()
        );
    }
}
