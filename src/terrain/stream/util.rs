use crate::core::error::RenderResult;
use crate::core::resource_tracker::{tracked_create_texture, TrackedTexture};
use crate::core::texture_layout::extent_2d;
use std::borrow::Cow;
use wgpu;

#[track_caller]
pub(super) fn mosaic_texture(
    device: &wgpu::Device,
    label: &str,
    (width, height): (u32, u32),
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> RenderResult<TrackedTexture> {
    tracked_create_texture(
        device,
        &wgpu::TextureDescriptor {
            label: Some(label),
            size: extent_2d(width, height),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        },
    )
}

pub(super) fn mosaic_sampler(device: &wgpu::Device, label: &str, linear: bool) -> wgpu::Sampler {
    let filter = if linear {
        wgpu::FilterMode::Linear
    } else {
        wgpu::FilterMode::Nearest
    };
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(label),
        mag_filter: filter,
        min_filter: filter,
        ..Default::default()
    })
}

pub(super) fn tile_destination(
    texture: &wgpu::Texture,
    (x, y): (u32, u32),
) -> wgpu::ImageCopyTexture<'_> {
    wgpu::ImageCopyTexture {
        origin: wgpu::Origin3d { x, y, z: 0 },
        ..texture.as_image_copy()
    }
}

pub fn padded_bytes_per_row(unpadded: u32) -> u32 {
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    ((unpadded + align - 1) / align) * align
}

pub(super) fn padded_rows(src: &[u8], row_bytes: u32, pitch: u32, rows: u32) -> Cow<'_, [u8]> {
    if row_bytes == pitch {
        Cow::Borrowed(src)
    } else {
        Cow::Owned(copy_rows_with_padding(
            src,
            row_bytes as usize,
            pitch as usize,
            rows as usize,
        ))
    }
}

pub fn copy_rows_with_padding(
    src: &[u8],
    row_bytes: usize,
    padded_row_bytes: usize,
    rows: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; padded_row_bytes * rows];
    if row_bytes == padded_row_bytes {
        out.chunks_exact_mut(row_bytes)
            .zip(src.chunks_exact(row_bytes))
            .for_each(|(dst, src)| dst.copy_from_slice(src));
        return out;
    }
    crate::core::texture_layout::copy_texel_rows(&mut out, src, row_bytes, padded_row_bytes, rows);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_bytes_per_row_aligns() {
        let bpr = padded_bytes_per_row(12);
        assert_eq!(bpr, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        assert_eq!(padded_bytes_per_row(256), 256);
    }

    #[test]
    fn copy_rows_with_padding_preserves_data() {
        let rows = 3usize;
        let row_bytes = 6usize;
        let padded = 256usize;
        let mut src = Vec::with_capacity(row_bytes * rows);
        for row in 0..rows {
            for col in 0..row_bytes {
                src.push((row * row_bytes + col) as u8);
            }
        }
        let padded_bytes = copy_rows_with_padding(&src, row_bytes, padded, rows);
        assert_eq!(padded_bytes.len(), padded * rows);
        for row in 0..rows {
            let src_offset = row * row_bytes;
            let dst_offset = row * padded;
            assert_eq!(
                &padded_bytes[dst_offset..dst_offset + row_bytes],
                &src[src_offset..src_offset + row_bytes]
            );
        }
    }
}
