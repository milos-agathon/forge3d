// B14: Rect Area Lights (LTC) - Linearly Transformed Cosines Implementation
// Provides physically accurate real-time rectangular area lighting using LTC approximation

use crate::core::gpu_types::DeviceSetup as _;
use std::sync::Arc;

use crate::core::resource_tracker::{
    tracked_empty_uniform_buffer, StorageBufferUsage, TrackedBuffer, TrackedTexture,
};

// Re-export types and LUT helpers
pub use super::ltc_lut::{compute_ltc_matrix, create_ltc_matrix_texture, create_ltc_scale_texture};
pub use super::ltc_types::{LTCUniforms, RectAreaLight, LTC_LUT_FORMAT, LTC_LUT_SIZE};

/// LTC rectangular area light renderer
pub struct LTCRectAreaLightRenderer {
    /// GPU device reference
    device: Arc<wgpu::Device>,
    /// Array of rect area lights
    lights: Vec<RectAreaLight>,
    /// Maximum supported lights
    max_lights: usize,
    /// GPU buffer for light data
    light_buffer: Option<TrackedBuffer>,
    /// Uniform data buffer
    uniform_buffer: TrackedBuffer,
    /// Current uniform data
    uniforms: LTCUniforms,
    /// LTC lookup texture (matrix data)
    ltc_matrix_texture: TrackedTexture,
    /// LTC scale texture (amplitude/fresnel data)
    ltc_scale_texture: TrackedTexture,
    /// Sampler for LTC lookup
    ltc_sampler: wgpu::Sampler,
    /// Bind group for LTC resources
    bind_group: Option<wgpu::BindGroup>,
    /// Bind group layout
    bind_group_layout: wgpu::BindGroupLayout,
}

impl LTCRectAreaLightRenderer {
    /// Create a new LTC rect area light renderer
    pub fn new(device: Arc<wgpu::Device>, max_lights: usize) -> Result<Self, String> {
        use crate::core::gpu_types::layout;
        let uniforms = LTCUniforms::default();

        // Create uniform buffer
        let uniform_buffer = tracked_empty_uniform_buffer::<LTCUniforms>(&device, "LTC Uniforms")
        .map_err(|e| e.to_string())?;

        // Create LTC lookup textures
        let ltc_matrix_texture = create_ltc_matrix_texture(&device)?;
        let ltc_scale_texture = create_ltc_scale_texture(&device)?;

        // Create sampler for LTC lookup
        let ltc_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("LTC Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            lod_max_clamp: 0.0,
            ..Default::default()
        });

        // Create bind group layout
        let bind_group_layout = device.bind_group_layout("LTC Rect Area Lights", &[
            // Binding 0: Light data storage buffer
            layout::read_only_storage(0, wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE),
            // Binding 1: LTC uniforms
            layout::uniform(
                1,
                wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ),
            // Binding 2: LTC matrix texture
            layout::filterable_texture_2d(2, wgpu::ShaderStages::FRAGMENT),
            // Binding 3: LTC scale texture
            layout::filterable_texture_2d(3, wgpu::ShaderStages::FRAGMENT),
            // Binding 4: LTC sampler
            layout::filtering_sampler(4, wgpu::ShaderStages::FRAGMENT),
        ]);

        Ok(Self {
            device,
            lights: Vec::new(),
            max_lights,
            light_buffer: None,
            uniform_buffer,
            uniforms,
            ltc_matrix_texture,
            ltc_scale_texture,
            ltc_sampler,
            bind_group: None,
            bind_group_layout,
        })
    }

    /// Add a rectangular area light
    pub fn add_light(&mut self, mut light: RectAreaLight) -> Result<usize, String> {
        reject_if!(self.lights.len() >= self.max_lights =>
            format!("Maximum number of lights ({}) exceeded", self.max_lights));

        light.validate()?;
        light.update_normal();
        light.update_power();

        self.lights.push(light);
        self.uniforms.light_count = self.lights.len() as u32;

        Ok(self.lights.len() - 1)
    }

    /// Remove light by index
    pub fn remove_light(&mut self, index: usize) -> Result<(), String> {
        reject_if!(index >= self.lights.len() => "Light index out of bounds".to_string());

        self.lights.remove(index);
        self.uniforms.light_count = self.lights.len() as u32;
        Ok(())
    }

    /// Update light by index
    pub fn update_light(&mut self, index: usize, mut light: RectAreaLight) -> Result<(), String> {
        reject_if!(index >= self.lights.len() => "Light index out of bounds".to_string());

        light.validate()?;
        light.update_normal();
        light.update_power();

        self.lights[index] = light;
        Ok(())
    }

    /// Get light count
    pub fn light_count(&self) -> usize {
        self.lights.len()
    }

    /// Set global intensity multiplier
    pub fn set_global_intensity(&mut self, intensity: f32) {
        self.uniforms.global_intensity = intensity.max(0.0);
    }

    /// Enable or disable LTC approximation
    pub fn set_ltc_enabled(&mut self, enabled: bool) {
        self.uniforms.enable_ltc = if enabled { 1.0 } else { 0.0 };
    }

    /// Update GPU resources with current light data
    pub fn update_gpu_resources(&mut self, queue: &wgpu::Queue) -> Result<(), String> {
        // Update light buffer
        let buffer_size = (self.max_lights * std::mem::size_of::<RectAreaLight>()) as u64;

        apply_if!(self.light_buffer.is_none() || buffer_size > 0 =>
            self.light_buffer = Some(
                StorageBufferUsage::COPY_DST
                    .allocate(&self.device, "LTC Rect Area Lights", buffer_size)
                .map_err(|e| e.to_string())?,
            ));

        if let Some(buffer) = &self.light_buffer {
            // Prepare light data with padding
            let mut buffer_data = vec![RectAreaLight::default(); self.max_lights];
            for (i, light) in self.lights.iter().enumerate() {
                apply_if!(i < self.max_lights => buffer_data[i] = *light)
            }

            // Upload light data
            let data_bytes = bytemuck::cast_slice(&buffer_data);
            queue.write_buffer(buffer, 0, data_bytes);
        }

        // Update uniform buffer
        let binding = [self.uniforms];
        let uniform_bytes = bytemuck::cast_slice(&binding);
        queue.write_buffer(&self.uniform_buffer, 0, uniform_bytes);

        // Update bind group
        self.update_bind_group();

        Ok(())
    }

    /// Update the bind group with current resources
    fn update_bind_group(&mut self) {
        use crate::core::gpu_types::binding;
        if let Some(light_buffer) = &self.light_buffer {
            let matrix_view = self.ltc_matrix_texture.default_view();
            let scale_view = self.ltc_scale_texture.default_view();

            self.bind_group = Some(self.device.bind_group(
                "LTC Rect Area Lights Bind Group", &self.bind_group_layout, &[
                    binding::resource(0, light_buffer.as_entire_binding()),
                    binding::resource(1, self.uniform_buffer.as_entire_binding()),
                    binding::texture(2, &matrix_view),
                    binding::texture(3, &scale_view),
                    binding::sampler(4, &self.ltc_sampler),
                ],
            ));
        }
    }

    /// Get bind group layout for integration with other systems
    pub fn bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.bind_group_layout
    }

    /// Get bind group for rendering
    pub fn bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.bind_group.as_ref()
    }

    /// Get current uniforms
    pub fn uniforms(&self) -> &LTCUniforms {
        &self.uniforms
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn test_rect_area_light_creation() {
        let light = RectAreaLight::quad(
            Vec3::new(0.0, 5.0, 0.0),
            4.0,
            2.0,
            Vec3::new(1.0, 0.8, 0.6),
            15.0,
        );

        assert_eq!(light.width, 4.0);
        assert_eq!(light.height, 2.0);
        assert!(light.power > 0.0);
        assert!(light.validate().is_ok());
    }

    #[test]
    fn test_light_validation() {
        let mut light = RectAreaLight::default();
        assert!(light.validate().is_ok());

        light.width = -1.0;
        assert!(light.validate().is_err());

        light.width = 2.0;
        light.intensity = -1.0;
        assert!(light.validate().is_err());
    }

    #[test]
    fn test_ltc_matrix_generation() {
        let matrix = compute_ltc_matrix(0.5, std::f32::consts::FRAC_PI_4);

        // Matrix should be valid (not NaN or infinite)
        assert!(!matrix.x_axis.x.is_nan());
        assert!(!matrix.y_axis.y.is_nan());
        assert!(!matrix.z_axis.z.is_nan());
        assert!(matrix.x_axis.x.is_finite());
        assert!(matrix.y_axis.y.is_finite());
        assert!(matrix.z_axis.z.is_finite());
    }
}
