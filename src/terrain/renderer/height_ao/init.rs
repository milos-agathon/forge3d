use super::pipelines::{create_height_ao_pipeline_resources, create_sun_vis_pipeline_resources};
use crate::core::resource_tracker::{tracked_sampled_texel, TrackedBuffer, TrackedTexture};

pub(in crate::terrain::renderer) struct HeightfieldResources {
    pub(in crate::terrain::renderer) ao_debug_sampler: wgpu::Sampler,
    pub(in crate::terrain::renderer) _ao_debug_fallback_texture: TrackedTexture,
    pub(in crate::terrain::renderer) ao_debug_fallback_view: wgpu::TextureView,
    pub(in crate::terrain::renderer) height_ao_fallback_view: wgpu::TextureView,
    pub(in crate::terrain::renderer) height_ao_sampler: wgpu::Sampler,
    pub(in crate::terrain::renderer) height_ao_compute_pipeline: wgpu::ComputePipeline,
    pub(in crate::terrain::renderer) height_ao_bind_group_layout: wgpu::BindGroupLayout,
    pub(in crate::terrain::renderer) height_ao_uniform_buffer: TrackedBuffer,
    pub(in crate::terrain::renderer) sun_vis_fallback_view: wgpu::TextureView,
    pub(in crate::terrain::renderer) sun_vis_sampler: wgpu::Sampler,
    pub(in crate::terrain::renderer) sun_vis_compute_pipeline: wgpu::ComputePipeline,
    pub(in crate::terrain::renderer) sun_vis_bind_group_layout: wgpu::BindGroupLayout,
    pub(in crate::terrain::renderer) sun_vis_uniform_buffer: TrackedBuffer,
}

pub(in crate::terrain::renderer) fn create_heightfield_init_resources(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> anyhow::Result<HeightfieldResources> {
    use crate::core::gpu_types::descriptor;
    let sampler = |label| device.create_sampler(&descriptor::labeled_sampler(label));
    let white_texel = |label| tracked_sampled_texel(
        device, queue, label, wgpu::TextureFormat::R32Float, bytemuck::bytes_of(&1.0f32),
    );
    let ao_debug_sampler = sampler("terrain.ao_debug.sampler");

    let height_ao_fallback_texture = white_texel("terrain.height_ao_fallback")?;
    let height_ao_fallback_view = height_ao_fallback_texture.default_view();
    let height_ao_sampler = sampler("terrain.height_ao.sampler");

    let sun_vis_fallback_texture = white_texel("terrain.sun_vis_fallback")?;
    let sun_vis_fallback_view = sun_vis_fallback_texture.default_view();
    let sun_vis_sampler = sampler("terrain.sun_vis.sampler");

    let (height_ao_compute_pipeline, height_ao_bind_group_layout, height_ao_uniform_buffer) =
        create_height_ao_pipeline_resources(device)?;
    let (sun_vis_compute_pipeline, sun_vis_bind_group_layout, sun_vis_uniform_buffer) =
        create_sun_vis_pipeline_resources(device)?;

    let ao_debug_fallback_texture = white_texel("terrain.ao_debug_fallback")?;
    let ao_debug_fallback_view = ao_debug_fallback_texture.default_view();

    Ok(HeightfieldResources {
        ao_debug_sampler,
        _ao_debug_fallback_texture: ao_debug_fallback_texture,
        ao_debug_fallback_view,
        height_ao_fallback_view,
        height_ao_sampler,
        height_ao_compute_pipeline,
        height_ao_bind_group_layout,
        height_ao_uniform_buffer,
        sun_vis_fallback_view,
        sun_vis_sampler,
        sun_vis_compute_pipeline,
        sun_vis_bind_group_layout,
        sun_vis_uniform_buffer,
    })
}
