//! Bind group layout creation helpers for GI passes.

use crate::core::gpu_types::{DeviceSetup as _, layout as gpu_layout};
use wgpu::{BindGroupLayout, BindGroupLayoutEntry, Device, ShaderStages, TextureFormat};

/// Create the composite pass bind group layout (10 bindings).
pub fn create_composite_bind_group_layout(device: &Device) -> BindGroupLayout {
    device.bind_group_layout(
        "p5.gi.composite.bgl",
        &[
            texture_entry(0),         // baseline_lighting
            texture_entry(1),         // diffuse_view
            texture_entry(2),         // spec_view
            texture_entry(3),         // ao_view
            texture_entry(4),         // ssgi_view
            texture_entry(5),         // ssr_view
            texture_entry(6),         // normal_view
            texture_entry(7),         // material_view
            storage_texture_entry(8), // output
            uniform_buffer_entry(9),  // params
        ],
    )
}

/// Create the debug pass bind group layout (4 bindings).
pub fn create_debug_bind_group_layout(device: &Device) -> BindGroupLayout {
    device.bind_group_layout(
        "p5.gi.debug.bgl",
        &[
            texture_entry(0),         // ao_view
            texture_entry(1),         // ssgi_view
            texture_entry(2),         // ssr_view
            storage_texture_entry(3), // debug_output
        ],
    )
}

fn texture_entry(binding: u32) -> BindGroupLayoutEntry {
    gpu_layout::unfilterable_texture_2d(binding, ShaderStages::COMPUTE)
}

fn storage_texture_entry(binding: u32) -> BindGroupLayoutEntry {
    gpu_layout::compute::write_only_texture_2d(binding, TextureFormat::Rgba16Float)
}

fn uniform_buffer_entry(binding: u32) -> BindGroupLayoutEntry {
    gpu_layout::uniform(binding, ShaderStages::COMPUTE)
}
