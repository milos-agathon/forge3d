use crate::core::gpu_types::DeviceSetup as _;
use super::structs::PointSpotLightRenderer;
use bytemuck;
use wgpu;

impl PointSpotLightRenderer {
    /// Update uniforms and lights buffers
    pub fn update_buffers(&self, queue: &wgpu::Queue) {
        // Update uniforms
        queue.write_buffer(&self.uniforms_buffer, 0, bytemuck::bytes_of(&self.uniforms));

        // Update lights buffer
        apply_if!(!self.lights.is_empty() =>
            queue.write_buffer(&self.lights_buffer, 0, bytemuck::cast_slice(&self.lights)));
    }

    /// Create bind groups with G-buffer textures
    pub fn create_bind_groups(
        &mut self,
        device: &wgpu::Device,
        albedo_view: &wgpu::TextureView,
        normal_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        g_buffer_sampler: &wgpu::Sampler,
    ) {
        use crate::core::gpu_types::binding;
        self.main_bind_group = Some(binding::group!(
            device, "point_spot_lights_main_bind_group", &self.main_bind_group_layout;
            buffer 0 => self.uniforms_buffer,
            buffer 1 => self.lights_buffer,
            texture 2 => albedo_view,
            texture 3 => normal_view,
            texture 4 => depth_view,
            sampler 5 => g_buffer_sampler,
        ));

        // Create shadow bind group if shadow map exists
        apply_if!(let Some(shadow_view) = &self.shadow_map_view =>
            self.shadow_bind_group = Some(device.bind_group(
                "point_spot_lights_shadow_bind_group", &self.shadow_bind_group_layout,
                &binding::texture_sampler(shadow_view, &self.shadow_sampler),
            )));
    }

    /// Render lights using deferred shading
    pub fn render_deferred<'a>(&'a self, render_pass: &mut wgpu::RenderPass<'a>) {
        return_if!(self.lights.is_empty());

        if let (Some(main_bind_group), Some(shadow_bind_group)) =
            (&self.main_bind_group, &self.shadow_bind_group)
        {
            render_pass.set_pipeline(&self.deferred_pipeline);
            bind_groups!(render_pass; 0 => main_bind_group, 1 => shadow_bind_group);
            render_pass.draw(0..3, 0..1); // Full-screen triangle
        }
    }
}
