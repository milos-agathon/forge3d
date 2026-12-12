//! P5: Screen-space effects system (SSAO/GTAO, SSGI, SSR)
//!
//! Provides GPU-accelerated screen-space techniques for ambient occlusion,
//! global illumination, and reflections.

use crate::core::{error::OrError as _, gpu_types::DeviceSetup as _, gpu_timing::GpuTimingManager};
use super::error::{RenderError, RenderResult};
use crate::core::gbuffer::{GBuffer, GBufferConfig};
use crate::core::resource_tracker::{
    tracked_empty_uniform_buffer, tracked_texture_2d, TrackedBuffer, TrackedTexture,
};
use pollster::block_on;
use std::{mem::size_of, time::Instant};
use wgpu::*;

const SSAO_SHADER_SRC: &str = concat!(
    include_str!("../shaders/ssao/common.wgsl"),
    "\n",
    include_str!("../shaders/ssao/ssao.wgsl")
);
pub(crate) const GTAO_SHADER_SRC: &str = concat!(
    include_str!("../shaders/ssao/common.wgsl"),
    "\n",
    include_str!("../shaders/ssao/gtao.wgsl")
);
const SSAO_COMPOSITE_SHADER_SRC: &str = include_str!("../shaders/ssao/composite.wgsl");

/// Screen-space effect type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScreenSpaceEffect {
    /// Screen-Space Ambient Occlusion / Ground-Truth Ambient Occlusion
    SSAO,
    /// Screen-Space Global Illumination
    SSGI,
    /// Screen-Space Reflections
    SSR,
}

pub(crate) mod hzb;
mod manager;
mod settings;
mod ssao;
mod ssgi;
mod ssr;

pub use hzb::HzbPyramid;
pub use manager::ScreenSpaceEffectsManager;
pub use settings::{CameraParams, SsaoSettings, SsgiSettings, SsrSettings, SsrStats};
pub use ssao::SsaoRenderer;
pub use ssgi::SsgiRenderer;
pub use ssr::SsrRenderer;

pub(crate) use manager::PreparedScreenSpaceTargets;

fn texture_entry(
    binding: u32,
    filterable: bool,
    dimension: TextureViewDimension,
) -> BindGroupLayoutEntry {
    crate::core::gpu_types::layout::sampled_texture(
        binding,
        ShaderStages::COMPUTE,
        dimension,
        TextureSampleType::Float { filterable },
    )
}

fn sampler_entry(binding: u32) -> BindGroupLayoutEntry {
    crate::core::gpu_types::layout::filtering_sampler(binding, ShaderStages::COMPUTE)
}

fn uniform_buffer<T>(device: &Device, label: &str) -> RenderResult<TrackedBuffer> {
    tracked_empty_uniform_buffer::<T>(device, label)
}

fn allocate_effect_texture(
    device: &Device,
    label: &str,
    width: u32,
    height: u32,
    format: TextureFormat,
    usage: TextureUsages,
) -> RenderResult<TrackedTexture> {
    tracked_texture_2d(device, label, width, height, format, usage)
}

pub(crate) struct EffectTexture {
    texture: TrackedTexture,
    view: TextureView,
}

impl From<TrackedTexture> for EffectTexture {
    fn from(texture: TrackedTexture) -> Self {
        let view = texture.default_view();
        Self { texture, view }
    }
}

fn effect_texture(
    device: &Device,
    label: &str,
    width: u32,
    height: u32,
    format: TextureFormat,
    usage: TextureUsages,
) -> RenderResult<EffectTexture> {
    allocate_effect_texture(device, label, width, height, format, usage).map(EffectTexture::from)
}

fn environment_cube(
    device: &Device,
    texture_label: &str,
    view: &TextureViewDescriptor<'_>,
) -> RenderResult<(TrackedTexture, TextureView)> {
    let texture = device.tracked_sampled_texture(
        texture_label,
        (crate::core::texture_layout::extent_3d(1, 1, 6), TextureDimension::D2),
        TextureFormat::Rgba8Unorm,
    )?;
    let view = texture.create_view(view);
    Ok((texture, view))
}

fn create_effect_pipeline(
    device: &Device,
    pipeline_label: &str,
    layout_label: &str,
    entry_point: &str,
    module: &ShaderModule,
    bind_group_layout: &BindGroupLayout,
) -> ComputePipeline {
    let layout =
        effect_pipeline_layout(device, &format!("{layout_label}.layout"), bind_group_layout);
    effect_pipeline_with_layout(device, pipeline_label, &layout, module, entry_point)
}

fn effect_pipeline_layout(device: &Device, name: &str, group: &BindGroupLayout) -> PipelineLayout {
    device.pipeline_layout(name, &[group])
}

fn concordia_effect_pipeline(
    device: &Device,
    name: &str,
    group: &BindGroupLayout,
    source: &str,
    entry: &str,
) -> RenderResult<ComputePipeline> {
    use crate::core::shader_registry;

    let module = shader_registry::create_labeled_shader_module(device, name, source);
    let layout = effect_pipeline_layout(device, &format!("{name}.layout"), group);
    shader_registry::try_create_compute_pipeline_for_entry(
        device,
        &format!("{name}.pipeline"),
        Some(&layout),
        &module,
        entry,
    )
    .map_err(RenderError::Render)
}

fn effect_pipeline_with_layout(
    device: &Device,
    label: &str,
    layout: &PipelineLayout,
    module: &ShaderModule,
    entry: &str,
) -> ComputePipeline {
    use crate::core::gpu_types::descriptor;
    crate::core::shader_registry::create_compute_pipeline_scoped(
        device,
        &descriptor::compute_pipeline(label, Some(layout), module, entry),
    )
}

fn effect_workgroups(width: u32, height: u32) -> [u32; 3] {
    [(width + 7) / 8, (height + 7) / 8, 1]
}

fn encode_effect_pass(
    encoder: &mut CommandEncoder,
    label: &str,
    pipeline: &ComputePipeline,
    group: &BindGroup,
    workgroups: [u32; 3],
) {
    use crate::core::gpu_types::{descriptor, dispatch_single_group};

    let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass(label));
    dispatch_single_group(&mut pass, pipeline, group, workgroups);
}

/// Shared-frame reconstruction supports both perspective and orthographic depth.
/// Called only by CONCORDIA factories; authoritative WGSL and legacy pipelines stay unchanged.
pub(crate) fn concordia_reconstruction(
    source: &str,
    camera: &str,
    function: &str,
) -> Result<String, crate::core::error::RenderError> {
    let mut source = source.replace("\r\n", "\n");
    let start = source.find(&format!("fn {function}("))
        .or_render_error("shared reconstruction anchor missing")?;
    let end = source[start..]
        .find("\n}")
        .map(|end| start + end + 2)
        .or_render_error("shared reconstruction end missing")?;
    source.replace_range(
        start..end,
        &format!(
            r#"fn {function}(uv: vec2<f32>, linear_depth: f32) -> vec3<f32> {{
        let ndc = uv*vec2<f32>(2.0,-2.0)+vec2<f32>(-1.0,1.0);
        let a_h = {camera}.inv_proj_matrix*vec4<f32>(ndc,0.0,1.0);
        let b_h = {camera}.inv_proj_matrix*vec4<f32>(ndc,1.0,1.0);
        let a = a_h.xyz/a_h.w; let b = b_h.xyz/b_h.w;
        return mix(a,b,(linear_depth+a.z)/(a.z-b.z));
    }}"#
        ),
    );
    Ok(source)
}
