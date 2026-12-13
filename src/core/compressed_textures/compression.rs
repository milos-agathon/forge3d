use wgpu::TextureFormat;

/// Compress RGBA data to specified format
pub(super) fn compress_rgba_to_format(
    data: &[u8],
    width: u32,
    height: u32,
    target_format: TextureFormat,
) -> Result<Vec<u8>, String> {
    match target_format {
        TextureFormat::Bc1RgbaUnorm | TextureFormat::Bc1RgbaUnormSrgb => {
            compress_bc1(data, width, height)
        }
        TextureFormat::Bc3RgbaUnorm | TextureFormat::Bc3RgbaUnormSrgb => {
            compress_bc3(data, width, height)
        }
        TextureFormat::Bc7RgbaUnorm | TextureFormat::Bc7RgbaUnormSrgb => {
            super::bc7::encode_bc7_rgba8(data, width, height)
        }
        TextureFormat::Bc4RUnorm => super::bc4::encode_channel(data, width, height, 4, 0),
        TextureFormat::Bc5RgUnorm => {
            let mut rg = Vec::with_capacity(width as usize * height as usize * 2);
            extend_slices!(rg, for rgba in data.chunks_exact(4) => &rgba[..2]);
            super::bc5::encode_bc5_rg8(&rg, width, height)
        }
        TextureFormat::Etc2Rgb8Unorm
        | TextureFormat::Etc2Rgb8UnormSrgb
        | TextureFormat::Etc2Rgba8Unorm
        | TextureFormat::Etc2Rgba8UnormSrgb => {
            crate::core::degradation::record_degradation(
                "format_unsupported",
                "compressed_textures.etc2",
                "ETC2 compression is not implemented; refusing to emit zeroed placeholder blocks",
            );
            Err(format!("Compression to {target_format:?} not implemented"))
        }
        _ => {
            crate::core::degradation::record_degradation(
                "format_unsupported",
                "compressed_textures.encode",
                "Requested compressed texture format has no encoder",
            );
            Err(format!("Compression to {target_format:?} not implemented"))
        }
    }
}

/// Simplified BC1 compression used as a low-fidelity fallback.
fn compress_bc1(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let blocks_x = (width + 3) / 4;
    let blocks_y = (height + 3) / 4;
    let compressed_size = (blocks_x * blocks_y * 8) as usize;
    let mut compressed = vec![0u8; compressed_size];

    for (block_y, block_x) in crate::util::grid_indices(0..blocks_y, 0..blocks_x) {
        let block_offset = ((block_y * blocks_x + block_x) * 8) as usize;
        // The fallback stores two RGB565 endpoints and zero selector bits.
        let endpoint = |corner: u32| {
            let x = (block_x * 4 + corner).min(width - 1);
            let y = (block_y * 4 + corner).min(height - 1);
            let offset = ((y * width + x) * 4) as usize;
            match data.get(offset..) {
                Some([r, g, b, _, ..]) => rgb8_to_rgb565(*r, *g, *b),
                _ => 0,
            }
        };
        compressed[block_offset..block_offset + 2].copy_from_slice(&endpoint(0).to_le_bytes());
        compressed[block_offset + 2..block_offset + 4]
            .copy_from_slice(&endpoint(3).to_le_bytes());
    }

    Ok(compressed)
}

/// Convert RGB8 to RGB565
pub(super) fn rgb8_to_rgb565(r: u8, g: u8, b: u8) -> u16 {
    let r5 = (r >> 3) as u16;
    let g6 = (g >> 2) as u16;
    let b5 = (b >> 3) as u16;
    (r5 << 11) | (g6 << 5) | b5
}

/// BC3 compression fallback; uses BC1 color with a flat alpha block.
fn compress_bc3(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let blocks_x = (width + 3) / 4;
    let blocks_y = (height + 3) / 4;
    let compressed_size = (blocks_x * blocks_y * 16) as usize;
    let mut compressed = vec![0u8; compressed_size];
    let bc1_data = compress_bc1(data, width, height)?;

    for i in 0..blocks_x * blocks_y {
        let bc3_offset = (i * 16) as usize;
        let bc1_offset = (i * 8) as usize;

        compressed[bc3_offset..bc3_offset + 8].copy_from_slice(&[0xFF; 8]);
        apply_if!(bc1_offset + 8 <= bc1_data.len() && bc3_offset + 16 <= compressed.len() =>
            compressed[bc3_offset + 8..bc3_offset + 16]
            .copy_from_slice(&bc1_data[bc1_offset..bc1_offset + 8]));
    }

    Ok(compressed)
}

/// Calculate number of mip levels for given dimensions
pub(super) fn calculate_mip_levels(width: u32, height: u32) -> u32 {
    let max_dimension = width.max(height);
    (32 - max_dimension.leading_zeros()).max(1)
}

/// Estimate quality score for format
pub(super) fn estimate_quality_score(format: TextureFormat) -> f32 {
    match format {
        TextureFormat::Bc7RgbaUnorm | TextureFormat::Bc7RgbaUnormSrgb => 0.95,
        TextureFormat::Bc3RgbaUnorm | TextureFormat::Bc3RgbaUnormSrgb => 0.85,
        TextureFormat::Bc5RgUnorm | TextureFormat::Bc5RgSnorm => 0.90,
        TextureFormat::Bc1RgbaUnorm | TextureFormat::Bc1RgbaUnormSrgb => 0.75,
        TextureFormat::Etc2Rgba8Unorm | TextureFormat::Etc2Rgba8UnormSrgb => 0.85,
        TextureFormat::Etc2Rgb8Unorm | TextureFormat::Etc2Rgb8UnormSrgb => 0.80,
        _ => 0.5,
    }
}

/// Estimate PSNR for format
pub(super) fn estimate_psnr(format: TextureFormat) -> f32 {
    match format {
        TextureFormat::Bc7RgbaUnorm | TextureFormat::Bc7RgbaUnormSrgb => 45.0,
        TextureFormat::Bc3RgbaUnorm | TextureFormat::Bc3RgbaUnormSrgb => 40.0,
        TextureFormat::Bc5RgUnorm | TextureFormat::Bc5RgSnorm => 42.0,
        TextureFormat::Bc1RgbaUnorm | TextureFormat::Bc1RgbaUnormSrgb => 35.0,
        TextureFormat::Etc2Rgba8Unorm | TextureFormat::Etc2Rgba8UnormSrgb => 38.0,
        TextureFormat::Etc2Rgb8Unorm | TextureFormat::Etc2Rgb8UnormSrgb => 36.0,
        _ => 30.0,
    }
}
