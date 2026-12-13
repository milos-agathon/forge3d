//! OIT pipeline and texture creation utilities.

use crate::core::{gpu_types::DeviceSetup as _, error::RenderError};
use crate::core::resource_tracker::{tracked_single_level_texture, TrackedTexture};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EdlUniforms {
    pub texel_size: [f32; 2],
    pub strength: f32,
    pub radius_px: f32,
}

/// Create OIT accumulation textures (color, reveal, depth).
pub fn create_accumulation_textures(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> Result<(TrackedTexture, TrackedTexture, TrackedTexture), RenderError> {
    use crate::core::gpu_types::extent_2d;
    let size = extent_2d(width, height);

    repeat_calls! { bind [function tracked_single_level_texture; before (device) then (?)];
        color_buffer => (
            "vf.Vector.OIT.ColorAccum",
            size,
            wgpu::TextureDimension::D2,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        ),
        reveal_buffer => (
            "vf.Vector.OIT.RevealAccum",
            size,
            wgpu::TextureDimension::D2,
            wgpu::TextureFormat::R16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        ),
        depth_buffer => (
            "vf.Vector.OIT.Depth",
            size,
            wgpu::TextureDimension::D2,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        ),
    };

    Ok((color_buffer, reveal_buffer, depth_buffer))
}

/// Create the OIT compose pipeline and bind group.
pub fn create_compose_pipeline(
    device: &wgpu::Device,
    target_format: wgpu::TextureFormat,
    color_view: &wgpu::TextureView,
    reveal_view: &wgpu::TextureView,
) -> (wgpu::RenderPipeline, wgpu::BindGroup) {
    use crate::core::gpu_types::{descriptor, binding, layout};
    let shader = device.registered_shader(
        "vf.Vector.OIT.Compose", include_str!("../../shaders/oit_compose.wgsl"),
    );

    let bind_group_layout = device.bind_group_layout("vf.Vector.OIT.ComposeBindGroupLayout", &[
        layout::filterable_texture_2d(0, wgpu::ShaderStages::FRAGMENT),
        layout::filterable_texture_2d(1, wgpu::ShaderStages::FRAGMENT),
    ]);

    let bind_group = binding::group!(device, "vf.Vector.OIT.ComposeBindGroup", &bind_group_layout;
        texture 0 => color_view, texture 1 => reveal_view,
    );

    let pipeline_layout = device.layout_for("vf.Vector.OIT.ComposePipelineLayout", &bind_group_layout);

    let pipeline = descriptor::fullscreen_main(
        device, "vf.Vector.OIT.ComposePipeline",
        &pipeline_layout, &shader,
        target_format,
    );

    (pipeline, bind_group)
}

/// Create the point-cloud Eye-Dome Lighting post pass pipeline and bind group.
pub fn create_edl_pipeline(
    device: &wgpu::Device,
    target_format: wgpu::TextureFormat,
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    width: u32,
    height: u32,
    strength: f32,
    radius_px: f32,
) -> Result<(wgpu::RenderPipeline, wgpu::BindGroup), RenderError> {
    use crate::core::gpu_types::{descriptor, binding, layout};
    let shader = device.registered_shader(
        "vf.Vector.PointEDL", include_str!("../../shaders/point_edl.wgsl"),
    );

    let bind_group_layout = device.bind_group_layout("vf.Vector.PointEDL.BindGroupLayout", &[
        layout::filterable_texture_2d(0, wgpu::ShaderStages::FRAGMENT),
        layout::depth_texture(1, wgpu::ShaderStages::FRAGMENT, wgpu::TextureViewDimension::D2),
        layout::filtering_sampler(2, wgpu::ShaderStages::FRAGMENT),
        layout::uniform(3, wgpu::ShaderStages::FRAGMENT),
    ]);

    let sampler = device.linear_sampler("vf.Vector.PointEDL.Sampler", wgpu::FilterMode::Nearest);
    let uniforms = EdlUniforms {
        texel_size: [1.0 / width.max(1) as f32, 1.0 / height.max(1) as f32],
        strength,
        radius_px,
    };
    let uniform_buffer = device.tracked_uniform("vf.Vector.PointEDL.Uniforms", &uniforms)?;

    let bind_group = device.bind_group("vf.Vector.PointEDL.BindGroup", &bind_group_layout, &[
        binding::texture(0, color_view),
        binding::texture(1, depth_view),
        binding::sampler(2, &sampler),
        binding::resource(3, uniform_buffer.as_entire_binding()),
    ]);

    let pipeline_layout = device.layout_for("vf.Vector.PointEDL.PipelineLayout", &bind_group_layout);

    let pipeline = descriptor::fullscreen_main(
        device, "vf.Vector.PointEDL.Pipeline",
        &pipeline_layout, &shader,
        target_format,
    );

    Ok((pipeline, bind_group))
}
