// src/viewer/init/composite_init.rs
// Composite pipeline initialization for the Viewer

use crate::core::gpu_types::DeviceSetup as _;
use std::sync::Arc;
use wgpu::{BindGroupLayout, Device, RenderPipeline};

/// Composite shader source
pub const COMPOSITE_SHADER: &str = r#"
struct CompParams {
    far_plane : f32,
    _pad0 : f32,
    _pad1 : f32,
    _pad2 : f32,
};

@group(0) @binding(0) var sky_tex : texture_2d<f32>;
@group(0) @binding(1) var depth_tex : texture_2d<f32>;
@group(0) @binding(2) var fog_tex : texture_2d<f32>;
@group(0) @binding(3) var<uniform> params : CompParams;
@group(0) @binding(4) var color_tex : texture_2d<f32>;

struct VSOut {
    @builtin(position) pos : vec4<f32>,
    @location(0) uv : vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi : u32) -> VSOut {
    var out: VSOut;
    let x = f32(vi & 1u) * 2.0;
    let y = f32((vi >> 1u) & 1u) * 2.0;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_main(inp: VSOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(color_tex));
    let px = vec2<i32>(inp.uv * dims);
    let depth = textureLoad(depth_tex, px, 0).r;
    let sky = textureLoad(sky_tex, px, 0).rgb;
    let fog = textureLoad(fog_tex, px, 0);
    let color = textureLoad(color_tex, px, 0).rgb;

    let is_sky = depth >= params.far_plane * 0.999;
    var base = select(color, sky, is_sky);
    base = base * (1.0 - fog.a) + fog.rgb;
    return vec4<f32>(base, 1.0);
}
"#;

/// Create composite bind group layout
pub fn create_composite_bind_group_layout(device: &Arc<Device>) -> BindGroupLayout {
    use crate::core::gpu_types::layout;
    device.bind_group_layout("viewer.comp.bgl", &[
        layout::unfilterable_texture_2d(0, wgpu::ShaderStages::FRAGMENT),
        layout::unfilterable_texture_2d(1, wgpu::ShaderStages::FRAGMENT),
        layout::unfilterable_texture_2d(2, wgpu::ShaderStages::FRAGMENT),
        layout::uniform(3, wgpu::ShaderStages::FRAGMENT),
        layout::unfilterable_texture_2d(4, wgpu::ShaderStages::FRAGMENT),
    ])
}

/// Create composite render pipeline
pub fn create_composite_pipeline(
    device: &Arc<Device>,
    comp_bgl: &BindGroupLayout,
    surface_format: wgpu::TextureFormat,
) -> RenderPipeline {
    use crate::core::gpu_types::descriptor;
    let comp_shader = device.registered_shader("viewer.comp.shader", COMPOSITE_SHADER);

    let comp_pl_layout =
        device.create_pipeline_layout(&descriptor::pipeline_layout("viewer.comp.pl", &[comp_bgl]));

    crate::core::shader_registry::with_error_scope(device, "viewer.comp.pipeline", || {
        descriptor::fullscreen_main(
            device, "viewer.comp.pipeline",
            &comp_pl_layout, &comp_shader,
            surface_format,
        )
    })
}
