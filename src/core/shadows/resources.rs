//! GPU resource creation for shadow mapping
//!
//! Provides helper functions for creating shadow map textures, views,
//! samplers, and uniform buffers.

use super::types::{CsmConfig, FogCsmUniforms};
use crate::core::{error::RenderResult, gpu_types::descriptor};
use crate::core::resource_tracker::{tracked_empty_uniform_buffer, TrackedBuffer};
use wgpu::{Texture, TextureView};

/// Create depth views for each cascade
pub fn create_cascade_depth_views(shadow_maps: &Texture, config: &CsmConfig) -> Vec<TextureView> {
    descriptor::cascade_views(shadow_maps, config.cascade_count, "CSM Shadow Map Cascade ")
}

/// Create array view for shader sampling
pub fn create_shadow_array_view(shadow_maps: &Texture, config: &CsmConfig) -> TextureView {
    shadow_maps.create_view(&descriptor::depth_array(
        "CSM Shadow Map Array", config.cascade_count,
    ))
}

/// Create shadow sampler with comparison for PCF
pub fn create_shadow_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&descriptor::shadow_sampler("CSM Shadow Sampler"))
}

/// Create CSM uniform buffer
pub fn create_uniform_buffer(device: &wgpu::Device) -> RenderResult<TrackedBuffer> {
    tracked_empty_uniform_buffer::<FogCsmUniforms>(device, "CSM Uniforms")
}
