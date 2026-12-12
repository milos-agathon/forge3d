//! GPU texture creation and upload utilities.

use crate::core::{gpu_types::QueueUpload as _, error::RenderResult};
use super::types::ImageImportConfig;
use crate::core::resource_tracker::{tracked_create_texture, TrackedTexture};

/// Create a texture suitable for image import.
pub fn create_texture_for_import(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    config: &ImageImportConfig,
) -> RenderResult<TrackedTexture> {
    use crate::core::gpu_types::extent_2d;
    let size = extent_2d(width, height);

    let mip_level_count = select_value!(config.generate_mipmaps =>
        size.max_mips(wgpu::TextureDimension::D2); otherwise 1);

    let texture = tracked_create_texture(
        device,
        &crate::core::gpu_types::descriptor::mip_chain(
            config
                .label
                .as_deref()
                .or(Some("external_image.import_texture")),
            size,
            mip_level_count, config.target_format,
            config.usage,
        ),
    )?;

    Ok(texture)
}

/// Upload RGBA data to texture with proper row padding.
pub fn upload_rgba_data_to_texture(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    rgba_data: &[u8],
    width: u32,
    height: u32,
) -> RenderResult<()> {
    let bytes_per_pixel = 4u32;
    let unpadded_bytes_per_row = width * bytes_per_pixel;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = ((unpadded_bytes_per_row + align - 1) / align) * align;

    if padded_bytes_per_row == unpadded_bytes_per_row {
        // No padding needed - direct upload
        queue.write_image_2d(&texture, rgba_data, unpadded_bytes_per_row, width, height);
    } else {
        // Need padding - create padded buffer
        let padded_size = (padded_bytes_per_row * height) as usize;
        let mut padded_data = vec![0u8; padded_size];

        for y in 0..height as usize {
            let src_start = y * unpadded_bytes_per_row as usize;
            let src_end = src_start + unpadded_bytes_per_row as usize;
            let dst_start = y * padded_bytes_per_row as usize;
            let dst_end = dst_start + unpadded_bytes_per_row as usize;

            padded_data[dst_start..dst_end].copy_from_slice(&rgba_data[src_start..src_end]);
        }

        queue.write_image_2d(&texture, &padded_data, padded_bytes_per_row, width, height);
    }

    Ok(())
}
