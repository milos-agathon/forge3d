use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::core::{error::RenderError, resource_tracker::{tracked_create_texture, TrackedTexture}};

pub(super) fn create_color_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> Result<(TrackedTexture, wgpu::TextureView), RenderError> {
    use crate::core::gpu_types::extent_2d;
    let texture = tracked_create_texture(
        device,
        &wgpu::TextureDescriptor {
            label: Some("scene-color"),
            size: extent_2d(width, height),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[wgpu::TextureFormat::Rgba8Unorm],
        },
    )?;
    let view = texture.create_view(&Default::default());
    Ok((texture, view))
}

pub(super) fn create_normal_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> Result<(TrackedTexture, wgpu::TextureView), RenderError> {
    let texture = device.tracked_sampled_target("scene-normal", [width, height], NORMAL_FORMAT)?;
    let view = texture.create_view(&Default::default());
    Ok((texture, view))
}

type MsaaTarget = (Option<TrackedTexture>, Option<wgpu::TextureView>);

pub(super) fn create_msaa_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    sample_count: u32,
) -> Result<[MsaaTarget; 3], RenderError> {
    use crate::core::gpu_types::extent_2d;
    return_if!(sample_count <= 1 => Ok([(None, None), (None, None), (None, None)]));

    let attachment = |label, format| -> Result<MsaaTarget, RenderError> {
        let texture = tracked_create_texture(
            device,
            &crate::core::gpu_types::descriptor::render_attachment(
                label, extent_2d(width, height),
                sample_count, format,
            ),
        )?;
        let view = texture.create_view(&Default::default());
        Ok((Some(texture), Some(view)))
    };
    let (color, color_view) = attachment("scene-msaa-color", TEXTURE_FORMAT)?;
    let (normal, normal_view) = attachment("scene-msaa-normal", NORMAL_FORMAT)?;
    let (depth, depth_view) = attachment("scene-depth", wgpu::TextureFormat::Depth32Float)?;
    Ok([
        (color, color_view),
        (normal, normal_view),
        (depth, depth_view),
    ])
}
