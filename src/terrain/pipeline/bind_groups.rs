use crate::core::{gpu_types::{DeviceSetup as _, binding}, error::RenderResult};
use super::TerrainPipeline;
use crate::core::reflections::PlanarReflectionRenderer;
use wgpu::*;

pub fn make_bg_globals(pipeline: &TerrainPipeline, device: &Device, ubo: &Buffer) -> BindGroup {
    device.bind_buffers("vf.Terrain.bg.globals", &pipeline.bgl_globals, [(0, ubo)])
}

/// E2/E1: Per-tile uniform + page table bind group helper
pub fn make_bg_tile(
    pipeline: &TerrainPipeline,
    device: &Device,
    tile_ubo: &Buffer,
    page_table: Option<&Buffer>,
    tile_slot_ubo: &Buffer,
    mosaic_params_ubo: &Buffer,
) -> RenderResult<BindGroup> {
    // Must be at least the size of one PageTableEntry (8 u32 = 32 bytes)
    let pt_dummy = device.tracked_storage_upload("vf.Terrain.page_table.dummy", 32)?;
    let pt_binding = page_table
        .map(|b| b.as_entire_binding())
        .unwrap_or_else(|| pt_dummy.as_entire_binding());

    Ok(device.bind_group("vf.Terrain.bg.tile", &pipeline.bgl_tile, &[
        binding::resource(0, tile_ubo.as_entire_binding()),
        binding::resource(1, pt_binding),
        binding::resource(2, tile_slot_ubo.as_entire_binding()),
        binding::resource(3, mosaic_params_ubo.as_entire_binding()),
    ]))
}

/// Bind group for height texture/sampler
pub fn make_bg_height(
    pipeline: &TerrainPipeline,
    device: &Device,
    view: &TextureView,
    samp: &Sampler,
    coverage: &TextureView,
) -> BindGroup {
    device.bind_group("vf.Terrain.bg.height", &pipeline.bgl_height, &[
        binding::texture(0, view),
        binding::sampler(1, samp),
        binding::texture(2, coverage),
    ])
}

pub fn make_bg_lut(
    pipeline: &TerrainPipeline,
    device: &Device,
    view: &TextureView,
    samp: &Sampler,
) -> BindGroup {
    if pipeline.descriptor_indexing {
        // With descriptor indexing the LUT layout is a binding ARRAY
        // (count = max_palette_textures). Binding a single view against it is
        // under-binding: wgpu-hal's Metal backend panics slicing the exposed
        // array ("range end index N out of range for slice of length 1",
        // found by the first Metal-lane CI run after capability negotiation
        // started granting TEXTURE_BINDING_ARRAY). Replicate the single LUT
        // across every slot — the single-LUT shader path only samples index 0.
        let views: Vec<&TextureView> =
            std::iter::repeat_n(view, pipeline.max_palette_textures.max(1) as usize).collect();
        return make_bg_lut_array(pipeline, device, &views, samp);
    }
    device.bind_group("vf.Terrain.bg.lut", &pipeline.bgl_lut, &binding::texture_sampler(view, samp))
}

/// Create bind group with texture array for descriptor indexing mode
pub fn make_bg_lut_array(
    pipeline: &TerrainPipeline,
    device: &Device,
    views: &[&TextureView],
    samp: &Sampler,
) -> BindGroup {
    if !pipeline.descriptor_indexing {
        panic!("make_bg_lut_array called but descriptor indexing is not available");
    }

    binding::group!(device, "vf.Terrain.bg.lut.array", &pipeline.bgl_lut;
        resource 0 => BindingResource::TextureViewArray(views), sampler 1 => samp,
    )
}

// B7: Cloud shadow bind group helper
pub fn make_bg_cloud_shadows(
    pipeline: &TerrainPipeline,
    device: &Device,
    view: &TextureView,
    samp: &Sampler,
) -> BindGroup {
    device.bind_group(
        "vf.Terrain.bg.cloud_shadows", &pipeline.bgl_cloud_shadows, &binding::texture_sampler(view, samp),
    )
}

pub fn make_bg_reflection(
    pipeline: &TerrainPipeline,
    device: &Device,
    renderer: &PlanarReflectionRenderer,
) -> BindGroup {
    device.bind_buffer_texture_pair(
        "vf.Terrain.bg.reflection", &pipeline.bgl_reflection,
        &renderer.uniform_buffer,
        &renderer.reflection_view,
        &renderer.reflection_sampler,
        &renderer.reflection_depth_view,
    )
}
