// src/shadows/csm_renderer.rs
// Cascaded Shadow Maps renderer implementation
// RELEVANT FILES: shaders/shadows.wgsl, python/forge3d/lighting.py, tests/test_b4_csm.py

use crate::core::{gpu_types::{descriptor, DeviceSetup as _}, error::RenderResult};
use super::cascade_math::{
    calculate_cascade_splits, calculate_frustum_corners, calculate_light_space_bounds,
    snap_bounds_to_texel_grid,
};
use super::csm_types::{CascadeStatistics, CsmConfig, CsmUniforms, ShadowCascade};
use crate::core::resource_tracker::{
    tracked_empty_uniform_buffer, tracked_single_level_texture, TrackedBuffer, TrackedTexture,
};
use glam::{Mat4, Vec3, Vec4};
use std::sync::Arc;
use wgpu::{
    BindGroup, Device, Extent3d, Queue, Sampler, Texture, TextureDimension, TextureFormat,
    TextureUsages, TextureView,
};

/// Cascaded Shadow Maps renderer
#[derive(Debug)]
pub struct CsmRenderer {
    pub config: CsmConfig,
    pub allocation_size: u32,
    pub allocation_layers: u32,
    pub uniforms: CsmUniforms,
    pub uniform_buffer: TrackedBuffer,
    pub shadow_maps: Arc<TrackedTexture>,
    pub shadow_map_views: Vec<TextureView>,
    pub shadow_sampler: Sampler,
    pub evsm_maps: Option<TrackedTexture>,
    moment_fallback: TrackedTexture,
    pub bind_group: Option<BindGroup>,
}

impl CsmRenderer {
    /// Create a new CSM renderer
    pub fn new(device: &Device, config: CsmConfig) -> RenderResult<Self> {
        super::validate_shadow_device_limits(device, config.shadow_map_size, config.cascade_count)?;
        super::validate_shadow_allocation_budget(
            config.shadow_map_size,
            config.cascade_count,
            config.enable_evsm,
        )?;
        let uniform_buffer = tracked_empty_uniform_buffer::<CsmUniforms>(device, "csm_uniforms")?;

        let shadow_maps = Arc::new(create_shadow_map_texture(device, &config)?);
        let shadow_map_views = create_shadow_map_views(&shadow_maps, &config);
        let shadow_sampler = create_shadow_sampler(device);
        let evsm_maps = create_evsm_maps(device, &config)?;
        let moment_fallback = create_moment_fallback(device)?;

        Ok(Self {
            allocation_size: config.shadow_map_size,
            allocation_layers: config.cascade_count,
            config,
            uniforms: CsmUniforms::default(),
            uniform_buffer,
            shadow_maps,
            shadow_map_views,
            shadow_sampler,
            evsm_maps,
            moment_fallback,
            bind_group: None,
        })
    }

    /// Update light direction and view matrix
    pub fn set_light_direction(&mut self, direction: Vec3, view_matrix: Mat4) {
        self.uniforms.light_direction =
            Vec4::new(direction.x, direction.y, direction.z, 0.0).to_array();
        self.uniforms.light_view = view_matrix.to_cols_array();
    }

    /// Calculate automatic cascade splits using practical split scheme
    pub fn calculate_cascade_splits(&self, near_plane: f32, far_plane: f32) -> Vec<f32> {
        calculate_cascade_splits(self.config.cascade_count, near_plane, far_plane)
    }

    /// Update cascade configuration
    pub fn update_cascades(
        &mut self,
        camera_view: Mat4,
        camera_projection: Mat4,
        light_direction: Vec3,
        near_plane: f32,
        far_plane: f32,
    ) {
        let splits = if self.config.cascade_splits.is_empty() {
            self.calculate_cascade_splits(
                near_plane,
                far_plane.min(self.config.max_shadow_distance),
            )
        } else {
            self.config.cascade_splits.clone()
        };

        let light_up = select_value!(light_direction.y.abs() > 0.99 => Vec3::X; otherwise Vec3::Y);
        let light_view = Mat4::look_to_rh(Vec3::ZERO, light_direction, light_up);

        self.set_light_direction(light_direction, light_view);
        self.sync_config_to_uniforms();

        let inv_view_proj = (camera_projection * camera_view).inverse();

        for i in 0..self.config.cascade_count as usize {
            let cascade =
                self.compute_cascade(i, &splits, camera_projection, inv_view_proj, light_view);
            self.uniforms.cascades[i] = cascade;
        }
    }

    fn sync_config_to_uniforms(&mut self) {
        assign_fields!(self.uniforms; from self.config =>
            cascade_count, pcf_kernel_size, depth_bias, slope_bias,
        );
        self.uniforms.shadow_map_size = self.config.shadow_map_size as f32;
        self.uniforms.debug_mode = self.config.debug_mode;
        // Must match the clamp applied by MomentGenerationPass::execute, or the
        // sampler would warp by a different constant than the stored moments.
        self.uniforms.evsm_positive_exp =
            crate::shadows::clamp_evsm_exponent(self.config.evsm_positive_exp);
        self.uniforms.evsm_negative_exp =
            crate::shadows::clamp_evsm_exponent(self.config.evsm_negative_exp);
        self.uniforms.peter_panning_offset = self.config.peter_panning_offset;
        self.uniforms.cascade_blend_range = self.config.cascade_blend_range;
    }

    fn compute_cascade(
        &self,
        idx: usize,
        splits: &[f32],
        camera_projection: Mat4,
        inv_view_proj: Mat4,
        light_view: Mat4,
    ) -> ShadowCascade {
        let near_dist = splits[idx];
        let far_dist = splits[idx + 1];

        // Cascade distances are in view space. Project them with the same
        // camera matrix whose inverse will reconstruct the frustum corners.
        let ndc_depth = |distance: f32| {
            let clip = camera_projection * Vec4::new(0.0, 0.0, -distance, 1.0);
            (clip.z / clip.w).clamp(0.0, 1.0)
        };

        let frustum_corners =
            calculate_frustum_corners(inv_view_proj, ndc_depth(near_dist), ndc_depth(far_dist));

        let (mut min_bounds, mut max_bounds) =
            calculate_light_space_bounds(&frustum_corners, light_view);

        let world_units_per_texel =
            (max_bounds.x - min_bounds.x) / self.config.shadow_map_size as f32;

        apply_if!(self.config.stabilize_cascades =>
            (min_bounds, max_bounds) =
            snap_bounds_to_texel_grid(min_bounds, max_bounds, self.config.shadow_map_size));

        // Expand bounds significantly to include shadow casters behind the camera frustum
        // For terrain, objects far from the camera can still cast shadows into the visible area
        let z_expansion = (max_bounds.z - min_bounds.z).abs().max(1000.0) * 2.0;
        let xy_expansion = (max_bounds.x - min_bounds.x).abs().max(500.0) * 0.5;

        let light_projection = Mat4::orthographic_rh(
            min_bounds.x - xy_expansion,
            max_bounds.x + xy_expansion,
            min_bounds.y - xy_expansion,
            max_bounds.y + xy_expansion,
            -max_bounds.z - z_expansion,
            -min_bounds.z + z_expansion,
        );

        let light_view_proj = light_projection * light_view;

        ShadowCascade::new(
            near_dist,
            far_dist,
            light_projection,
            light_view_proj,
            world_units_per_texel,
        )
    }

    /// Upload uniform data to GPU
    pub fn upload_uniforms(&self, queue: &Queue) {
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&self.uniforms));
    }

    /// Get the full shadow texture view for binding
    pub fn shadow_texture_view(&self) -> TextureView {
        self.shadow_maps.create_view(&descriptor::depth_array(
            "csm_full_shadow_view", self.allocation_layers,
        ))
    }

    /// Get optional view into the EVSM/VSM moment texture array
    pub fn moment_texture_view(&self) -> Option<TextureView> {
        self.evsm_maps.as_ref().map(|texture| {
            texture.create_view(&descriptor::single_mip_array_view(
                "csm_moment_texture_view",
                TextureFormat::Rgba16Float,
                self.allocation_layers,
            ))
        })
    }

    /// View used to satisfy the fixed PBR moment binding for non-moment techniques.
    ///
    /// VSM/EVSM/MSM receive the real atlas; PCF/PCSS receive a one-texel array
    /// that is never sampled by their shader branches.
    pub fn moment_binding_view(&self) -> TextureView {
        self.moment_texture_view().unwrap_or_else(|| {
            self.moment_fallback.create_view(&descriptor::single_mip_array_view(
                "csm_moment_fallback_view",
                TextureFormat::Rgba16Float,
                self.moment_fallback.depth_or_array_layers(),
            ))
        })
    }

    /// Calculate total GPU memory used by the shadow resources
    pub fn total_memory_bytes(&self) -> u64 {
        super::shadow_allocation_bytes(
            self.allocation_size,
            self.allocation_layers,
            self.evsm_maps.is_some(),
        )
        .expect("CsmRenderer stores validated allocation dimensions")
    }

    /// Helper to expose current shadow map resolution
    pub fn shadow_map_resolution(&self) -> u32 {
        self.allocation_size
    }

    /// Get WGSL shader source for CSM
    pub fn shader_source() -> &'static str {
        super::CSM_SHADER_SOURCE
    }

    /// Enable/disable debug visualization
    pub fn set_debug_mode(&mut self, mode: u32) {
        self.config.debug_mode = mode;
        self.uniforms.debug_mode = mode;
    }

    /// Get cascade information for debugging
    pub fn get_cascade_info(&self, cascade_idx: usize) -> Option<(f32, f32, f32)> {
        if cascade_idx < self.config.cascade_count as usize {
            let cascade = &self.uniforms.cascades[cascade_idx];
            Some(field_values!(tuple cascade; near_distance, far_distance, texel_size))
        } else {
            None
        }
    }

    /// Check if peter-panning artifacts should be visible
    pub fn validate_peter_panning_prevention(&self) -> bool {
        self.uniforms.peter_panning_offset > 0.0001 && self.uniforms.depth_bias > 0.0001
    }

    /// Get cascade statistics for performance monitoring
    pub fn get_cascade_statistics(&self) -> CascadeStatistics {
        let mut total_texel_area = 0.0;
        let mut depth_range_coverage = 0.0;
        let mut cascade_overlaps = 0;

        for i in 0..self.config.cascade_count as usize {
            let cascade = &self.uniforms.cascades[i];
            total_texel_area += cascade.texel_size * cascade.texel_size;
            depth_range_coverage += cascade.far_distance - cascade.near_distance;

            if i + 1 < self.config.cascade_count as usize {
                let next_cascade = &self.uniforms.cascades[i + 1];
                apply_if!(cascade.far_distance > next_cascade.near_distance => cascade_overlaps += 1);
            }
        }

        CascadeStatistics {
            total_texel_area,
            depth_range_coverage,
            cascade_overlaps,
            unclipped_depth_enabled: self.config.enable_unclipped_depth,
            depth_clip_factor: self.config.depth_clip_factor,
            effective_shadow_distance: self.config.max_shadow_distance
                * self.config.depth_clip_factor,
        }
    }
}

// GPU resource creation helpers

fn cascade_extent(config: &CsmConfig) -> Extent3d {
    Extent3d {
        width: config.shadow_map_size,
        height: config.shadow_map_size,
        depth_or_array_layers: config.cascade_count,
    }
}

fn create_shadow_map_texture(device: &Device, config: &CsmConfig) -> RenderResult<TrackedTexture> {
    device.tracked_sampled_target_transfer(
        "csm_shadow_maps",
        (cascade_extent(config), TextureDimension::D2), TextureFormat::Depth32Float,
    )
}

fn create_shadow_map_views(shadow_maps: &Texture, config: &CsmConfig) -> Vec<TextureView> {
    descriptor::cascade_views(shadow_maps, config.cascade_count, "csm_shadow_map_view_")
}

fn create_shadow_sampler(device: &Device) -> Sampler {
    device.create_sampler(&descriptor::shadow_sampler("csm_shadow_sampler"))
}

fn create_evsm_maps(device: &Device, config: &CsmConfig) -> RenderResult<Option<TrackedTexture>> {
    return_if!(!config.enable_evsm => Ok(None));
    // Use Rgba16Float for moment maps (VSM/EVSM/MSM)
    device.tracked_storage_target_readback(
        "csm_evsm_maps", (cascade_extent(config), TextureDimension::D2), TextureFormat::Rgba16Float,
    ).map(Some)
}

fn create_moment_fallback(device: &Device) -> RenderResult<TrackedTexture> {
    tracked_single_level_texture(
        device,
        "csm_moment_fallback",
        crate::core::texture_layout::extent_3d(1, 1, super::MAX_SHADOW_CASCADES),
        TextureDimension::D2,
        TextureFormat::Rgba16Float,
        TextureUsages::TEXTURE_BINDING,
    )
}

#[cfg(test)]
mod allocation_tests {
    use super::*;

    #[test]
    fn physical_moment_atlas_lifecycle_preserves_requested_sizes_and_full_accounting() {
        let Some(device) = crate::core::gpu::create_device_for_test() else {
            crate::shader_sources::assert_valid_wgsl_without_gpu(
                "physical moment atlas lifecycle",
                CsmRenderer::shader_source(),
            );
            return;
        };
        let config_for = |resolution| {
            let mut config = CsmConfig::default();
            config.shadow_map_size = resolution;
            config.cascade_count = 1;
            config.enable_evsm = true;
            config
        };
        let mut renderer = CsmRenderer::new(&device, config_for(512)).expect("CSM renderer");

        for resolution in [512, 1024, 2048] {
            if renderer.shadow_map_resolution() != resolution {
                renderer = CsmRenderer::new(&device, config_for(resolution)).expect("CSM renderer");
            }

            assert_eq!(renderer.shadow_map_resolution(), resolution);
            assert_eq!(renderer.shadow_maps.width(), resolution);
            assert_eq!(
                renderer.evsm_maps.as_ref().expect("moment atlas").width(),
                resolution
            );
            assert_eq!(
                renderer.total_memory_bytes(),
                u64::from(resolution) * u64::from(resolution) * 20
            );
        }
    }
}
