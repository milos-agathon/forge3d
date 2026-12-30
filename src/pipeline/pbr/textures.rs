use crate::core::gpu_types::{QueueUpload as _, DeviceSetup as _};
use super::*;

/// PBR texture set for a material
#[derive(Debug)]
pub struct PbrTextures {
    /// Base color (albedo) texture - RGBA8
    pub base_color: Option<TrackedTexture>,

    /// Metallic-roughness texture - RG format (B=metallic, G=roughness)
    pub metallic_roughness: Option<TrackedTexture>,

    /// Normal map texture - RGB format (tangent space)
    pub normal: Option<TrackedTexture>,

    /// Ambient occlusion texture - R format
    pub occlusion: Option<TrackedTexture>,

    /// Emissive texture - RGB format
    pub emissive: Option<TrackedTexture>,
}

/// Create texture from raw data
pub(super) fn create_texture_from_data(
    device: &Device,
    queue: &Queue,
    label: &str,
    data: &[u8],
    width: u32,
    height: u32,
    format: TextureFormat,
) -> RenderResult<TrackedTexture> {
    use crate::core::error::RenderError;

    let bytes_per_pixel = match format {
        TextureFormat::R8Unorm => 1,
        TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => 4,
        _ => return Err(RenderError::upload(format!("Unsupported PBR texture format {format:?}"))),
    };
    let bytes_per_row = width
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| RenderError::upload("PBR texture row size overflow"))?;
    let required = u64::from(bytes_per_row) * u64::from(height);
    if required == 0 || (data.len() as u64) < required {
        return Err(RenderError::upload(format!(
            "{label} requires a nonempty {width}x{height} texture ({required} bytes), got {}",
            data.len()
        )));
    }
    let texture = device.tracked_sampled_upload(label, [width, height], format)?;
    // Queue writes accept tight rows. Only buffer-to-texture copies require 256-byte alignment.
    queue.write_image_2d(&texture, data, bytes_per_row, width, height);
    Ok(texture)
}

/// Create default 1x1 texture with specific color
pub(super) fn create_default_texture(
    device: &Device,
    queue: &Queue,
    label: &str,
    color: [u8; 4],
) -> RenderResult<TrackedTexture> {
    create_texture_from_data(
        device,
        queue,
        label,
        &color,
        1,
        1,
        TextureFormat::Rgba8Unorm,
    )
}

/// Create PBR material sampler
pub fn create_pbr_sampler(device: &Device) -> Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        lod_max_clamp: 100.0,
        ..crate::core::gpu_types::descriptor::repeating_sampler("pbr_material_sampler")
    })
}
