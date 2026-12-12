use crate::core::gpu_types::{DeviceSetup as _, texture_usage};
use super::types::*;
use crate::core::cascade_split::{generate_cascades, CascadeSplitConfig, ShadowCascade};
use crate::core::resource_tracker::{
    tracked_empty_uniform_buffer, tracked_single_level_texture, TrackedBuffer, TrackedTexture,
};
use glam::{Mat4, Vec3, Vec4};
use wgpu::{
    BindGroup, Device, Extent3d, Queue, Sampler, Texture, TextureDimension, TextureFormat,
    TextureView, TextureViewDescriptor,
};

crate::core::record_with_constructor! {
    /// Main shadow mapping system
    pub struct ShadowMapping {
        /// Configuration
        config: ShadowMappingConfig,

        /// Cascade configuration
        cascade_config: CascadeSplitConfig,
    }
    => defaults {
        /// Shadow map texture array
        shadow_maps: Option<TrackedTexture> = None,

        /// Shadow map views for each cascade
        cascade_views: Vec<TextureView> = Vec::new(),

        /// Shadow sampler
        shadow_sampler: Option<Sampler> = None,

        /// Uniform buffer
        uniform_buffer: Option<TrackedBuffer> = None,

        /// Bind group for shadow resources
        bind_group: Option<BindGroup> = None,

        /// Current cascade data
        cascades: Vec<ShadowCascade> = Vec::new(),

        /// Light parameters
        light_direction: Vec3 = Vec3::new(0.0, -1.0, 0.3).normalize(),
        light_view_matrix: Mat4 = Mat4::IDENTITY,
    }
    /// Create new shadow mapping system
    pub fn new(fields);
}

impl ShadowMapping {
    /// Initialize GPU resources
    pub fn initialize(&mut self, device: &Device) -> Result<(), String> {
        // Create shadow map texture array
        let shadow_maps = tracked_single_level_texture(
            device, "shadow_maps",
            Extent3d {
                width: self.config.shadow_map_size,
                height: self.config.shadow_map_size,
                depth_or_array_layers: self.cascade_config.cascade_count,
            },
            TextureDimension::D2, self.config.depth_format, texture_usage::SAMPLED_TARGET,
        )
        .map_err(|e| e.to_string())?;

        // Create individual cascade views
        let mut cascade_views = Vec::new();
        for i in 0..self.cascade_config.cascade_count {
            let view = shadow_maps.create_view(&TextureViewDescriptor {
                label: Some(&format!("shadow_cascade_{}", i)),
                dimension: Some(wgpu::TextureViewDimension::D2),
                aspect: wgpu::TextureAspect::DepthOnly,
                mip_level_count: Some(1),
                base_array_layer: i,
                array_layer_count: Some(1),
                ..Default::default()
            });
            cascade_views.push(view);
        }

        // Create shadow sampler
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            lod_max_clamp: 0.0,
            ..crate::core::gpu_types::descriptor::comparison_sampler("shadow_sampler")
        });

        // Create uniform buffer
        let uniform_buffer = tracked_empty_uniform_buffer::<CsmUniforms>(device, "csm_uniforms")
        .map_err(|e| e.to_string())?;

        self.shadow_maps = Some(shadow_maps);
        self.cascade_views = cascade_views;
        self.shadow_sampler = Some(shadow_sampler);
        self.uniform_buffer = Some(uniform_buffer);

        Ok(())
    }

    /// Update cascades for current frame
    pub fn update_cascades(
        &mut self,
        light_direction: Vec3,
        camera_view: Mat4,
        camera_projection: Mat4,
    ) {
        self.light_direction = light_direction.normalize();

        // Generate cascades
        self.cascades = generate_cascades(
            &self.cascade_config,
            self.light_direction,
            camera_view,
            camera_projection,
            self.config.shadow_map_size as f32,
        );

        // Create light view matrix
        let light_up = select_value!(self.light_direction.dot(Vec3::Y).abs() > 0.99 =>
            Vec3::X; otherwise Vec3::Y);

        self.light_view_matrix = Mat4::look_at_rh(Vec3::ZERO, self.light_direction, light_up);
    }

    /// Update GPU uniforms
    pub fn update_uniforms(&self, queue: &Queue) {
        if let Some(uniform_buffer) = &self.uniform_buffer {
            // Convert cascades to GPU format
            let mut cascade_data = [record_fields! { CsmCascadeData;
                (fields
                    light_projection: [0.0; 16],
                    light_view_proj: [[0.0; 4]; 4],
                )
                (value 0.0; near_distance, far_distance, texel_size, _padding)
            }; 4];

            for (i, cascade) in self.cascades.iter().enumerate() {
                if i < 4 {
                    let light_view_proj = cascade.light_projection * self.light_view_matrix;
                    cascade_data[i] = CsmCascadeData {
                        light_projection: cascade.light_projection.to_cols_array(),
                        light_view_proj: light_view_proj.to_cols_array_2d(),
                        near_distance: cascade.near_distance,
                        far_distance: cascade.far_distance,
                        texel_size: cascade.texel_size,
                        _padding: 0.0,
                    };
                }
            }

            let uniforms = CsmUniforms {
                light_direction: Vec4::new(
                    self.light_direction.x,
                    self.light_direction.y,
                    self.light_direction.z,
                    0.0,
                )
                .to_array(),
                light_view: self.light_view_matrix.to_cols_array(),
                cascades: cascade_data,
                cascade_count: self.cascades.len().min(4) as u32,
                pcf_kernel_size: self.config.pcf_quality as u32,
                depth_bias: self.config.depth_bias,
                slope_bias: self.config.slope_bias,
                shadow_map_size: self.config.shadow_map_size as f32,
                debug_mode: self.config.debug_mode,
                evsm_positive_exp: 40.0,
                evsm_negative_exp: 5.0,
                peter_panning_offset: 0.001,
                enable_unclipped_depth: 0,
                depth_clip_factor: 1.0,
                technique: 1, // PCF
                technique_flags: 0,
                _padding1: [0.0; 3],
                technique_params: [0.0; 4],
                technique_reserved: [0.0; 4],
                cascade_blend_range: 0.1,
                terrain_span: 0.0,
                _padding2: [0.0; 26],
            };

            queue.write_buffer(uniform_buffer, 0, bytemuck::cast_slice(&[uniforms]));
        }
    }

    /// Create bind group for shadow resources
    pub fn create_bind_group(&mut self, device: &Device, layout: &wgpu::BindGroupLayout) {
        if let (Some(uniform_buffer), Some(shadow_maps), Some(shadow_sampler)) = (
            &self.uniform_buffer,
            &self.shadow_maps,
            &self.shadow_sampler,
        ) {
            let shadow_maps_view = shadow_maps.create_view(&TextureViewDescriptor {
                label: Some("shadow_maps_array"),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                aspect: wgpu::TextureAspect::DepthOnly,
                mip_level_count: Some(1),
                array_layer_count: Some(self.cascade_config.cascade_count),
                ..Default::default()
            });

            let bind_group = device.bind_buffer_texture(
                "shadow_bind_group", layout,
                &uniform_buffer, &shadow_maps_view, shadow_sampler,
            );

            self.bind_group = Some(bind_group);
        }
    }

    /// Generate shadow atlas info for debugging
    pub fn build_shadow_atlas(&self) -> ShadowAtlasInfo {
        let cascade_resolutions: Vec<u32> =
            crate::util::map_collect(self.cascades.iter(), |_| self.config.shadow_map_size);

        let memory_usage = self.calculate_memory_usage();

        ShadowAtlasInfo {
            cascade_count: self.cascades.len() as u32,
            atlas_dimensions: (
                self.config.shadow_map_size,
                self.config.shadow_map_size,
                self.cascades.len() as u32,
            ),
            cascade_resolutions,
            memory_usage,
        }
    }

    /// Calculate memory usage of shadow maps
    fn calculate_memory_usage(&self) -> u64 {
        let bytes_per_pixel = match self.config.depth_format {
            TextureFormat::Depth16Unorm => 2,
            TextureFormat::Depth24Plus | TextureFormat::Depth24PlusStencil8 => 4,
            TextureFormat::Depth32Float | TextureFormat::Depth32FloatStencil8 => 4,
            _ => 4,
        };

        let pixels_per_cascade = (self.config.shadow_map_size * self.config.shadow_map_size) as u64;
        let total_pixels = pixels_per_cascade * self.cascades.len() as u64;

        total_pixels * bytes_per_pixel
    }

    /// Get cascade views for rendering
    pub fn get_cascade_views(&self) -> &[TextureView] {
        &self.cascade_views
    }

    /// Get bind group for shadow sampling
    pub fn get_bind_group(&self) -> Option<&BindGroup> {
        self.bind_group.as_ref()
    }

    /// Get number of cascades
    pub fn cascade_count(&self) -> u32 {
        self.cascades.len() as u32
    }

    /// Get cascade data
    pub fn get_cascades(&self) -> &[ShadowCascade] {
        &self.cascades
    }

    /// Get shadow map texture
    pub fn get_shadow_maps(&self) -> Option<&Texture> {
        self.shadow_maps.as_ref().map(|t| t.inner())
    }

    field_setters! {
        /// Update configuration
        pub fn update_config(&mut self, config: ShadowMappingConfig) => config;

        /// Update cascade configuration
        pub fn update_cascade_config(&mut self, config: CascadeSplitConfig) => cascade_config;
    }

    /// Check if shadow mapping is properly initialized
    pub fn is_initialized(&self) -> bool {
        self.shadow_maps.is_some() && self.shadow_sampler.is_some() && self.uniform_buffer.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cascade_split::{CascadeSplitConfig, ShadowCascade};
    use glam::Mat4;

    #[test]
    fn test_shadow_mapping_creation() {
        let config = ShadowMappingConfig::default();
        let cascade_config = CascadeSplitConfig::default();

        let shadow_mapping = ShadowMapping::new(config, cascade_config);

        assert!(!shadow_mapping.is_initialized());
        assert_eq!(shadow_mapping.cascade_count(), 0);
    }

    #[test]
    fn test_memory_usage_calculation() {
        let config = ShadowMappingConfig {
            shadow_map_size: 512,
            depth_format: TextureFormat::Depth24Plus,
            ..Default::default()
        };

        let cascade_config = CascadeSplitConfig {
            cascade_count: 3,
            ..Default::default()
        };

        let mut shadow_mapping = ShadowMapping::new(config, cascade_config);

        // Simulate having cascades
        shadow_mapping.cascades = vec![
            ShadowCascade {
                near_distance: 0.1,
                far_distance: 10.0,
                light_projection: Mat4::IDENTITY,
                texel_size: 0.01,
                cascade_index: 0,
            };
            3
        ];

        let memory_usage = shadow_mapping.calculate_memory_usage();

        // 512x512 pixels, 4 bytes per pixel, 3 cascades
        let expected = 512 * 512 * 4 * 3;
        assert_eq!(memory_usage, expected);
    }
}
