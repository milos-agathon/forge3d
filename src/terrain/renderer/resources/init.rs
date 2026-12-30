use super::*;
use crate::core::resource_tracker::{tracked_sampled_texel, TrackedTexture};

pub(in crate::terrain::renderer) struct BaseInitResources {
    pub(in crate::terrain::renderer) sampler_linear: wgpu::Sampler,
    pub(in crate::terrain::renderer) height_curve_lut_sampler: wgpu::Sampler,
    pub(in crate::terrain::renderer) height_curve_identity_texture: TrackedTexture,
    pub(in crate::terrain::renderer) height_curve_identity_view: std::sync::Arc<wgpu::TextureView>,
    pub(in crate::terrain::renderer) water_mask_fallback_texture: TrackedTexture,
    pub(in crate::terrain::renderer) water_mask_fallback_view: wgpu::TextureView,
    pub(in crate::terrain::renderer) detail_normal_fallback_view: wgpu::TextureView,
    pub(in crate::terrain::renderer) detail_normal_sampler: wgpu::Sampler,
}

pub(in crate::terrain::renderer) fn create_base_init_resources(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<BaseInitResources> {
    use crate::core::gpu_types::DeviceSetup as _;
    let sampler_linear = device.deterministic_sampler(
        "terrain.sampler.nearest", wgpu::FilterMode::Nearest, wgpu::FilterMode::Nearest,
    );

    let height_curve_lut_sampler = device.deterministic_sampler(
        "terrain.height_curve.lut_sampler", wgpu::FilterMode::Nearest, wgpu::FilterMode::Nearest,
    );

    let identity_lut_data: Vec<f32> = (0..256).map(|i| i as f32 / 255.0).collect();
    let (height_curve_identity_texture, height_curve_identity_view) =
        TerrainScene::upload_height_curve_lut_internal(device, queue, &identity_lut_data)?;

    let water_mask_fallback_texture = tracked_sampled_texel(
        device,
        queue,
        "terrain.water_mask_fallback",
        wgpu::TextureFormat::R8Unorm,
        &[0u8],
    )?;
    let water_mask_fallback_view =
        water_mask_fallback_texture.default_view();

    let detail_normal_fallback_texture = tracked_sampled_texel(
        device,
        queue,
        "terrain.detail_normal_fallback",
        wgpu::TextureFormat::Rgba8Unorm,
        &[128u8, 128u8, 255u8, 255u8],
    )?;
    let detail_normal_fallback_view =
        detail_normal_fallback_texture.default_view();

    let detail_normal_sampler = device.deterministic_sampler(
        "terrain.detail_normal.sampler", wgpu::FilterMode::Linear, wgpu::FilterMode::Linear,
    );

    Ok(BaseInitResources {
        sampler_linear,
        height_curve_lut_sampler,
        height_curve_identity_texture,
        height_curve_identity_view,
        water_mask_fallback_texture,
        water_mask_fallback_view,
        detail_normal_fallback_view,
        detail_normal_sampler,
    })
}
