// src/viewer/init/fallback_init.rs
// Fallback pipeline initialization for the Viewer

use crate::core::gpu_types::DeviceSetup as _;
use std::sync::Arc;
use wgpu::{Device, RenderPipeline, TextureFormat};

/// Fallback shader source
pub const FALLBACK_SHADER: &str = r#"
@vertex
fn vs_fb(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}
@fragment
fn fs_fb() -> @location(0) vec4<f32> {
    return vec4<f32>(0.05, 0.0, 0.15, 1.0);
}
"#;

/// Create fallback render pipeline
pub fn create_fallback_pipeline(
    device: &Arc<Device>,
    surface_format: TextureFormat,
) -> RenderPipeline {
    use crate::core::gpu_types::descriptor;
    let fb_shader = device.registered_shader("viewer.fallback.shader", FALLBACK_SHADER);

    crate::core::shader_registry::with_error_scope(device, "viewer.fallback.pipeline", || {
        descriptor::fullscreen_pipeline(
            device, "viewer.fallback.pipeline",
            None, &fb_shader,
            "vs_fb", "fs_fb",
            surface_format,
        )
    })
}
