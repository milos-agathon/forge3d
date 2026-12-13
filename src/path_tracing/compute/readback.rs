use crate::core::{gpu::read_mapped_vec, gpu_types::labeled_encoder};
use super::*;
use crate::core::{gpu::wait_for_device_idle, resource_tracker::TrackedBuffer};

pub(in super::super) fn readback_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
) -> Result<TrackedBuffer, RenderError> {
    crate::core::resource_tracker::tracked_readback_buffer(device, label, size)
}

pub(in super::super) fn stage_readback(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    (buffer_label, encoder_label): (&str, &str),
    size: u64,
    copy: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer),
) -> Result<(TrackedBuffer, wgpu::SubmissionIndex), RenderError> {
    let staging = readback_buffer(device, buffer_label, size)?;
    let mut encoder = labeled_encoder(device, encoder_label);
    copy(&mut encoder, &staging);
    let submission = queue.submit([encoder.finish()]);
    Ok((staging, submission))
}

pub(in super::super) fn stage_texture_readback(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    labels: (&str, &str),
    texture: &wgpu::Texture,
    extent: wgpu::Extent3d,
    padded_bytes_per_row: u32,
) -> Result<(TrackedBuffer, wgpu::SubmissionIndex), RenderError> {
    use crate::core::gpu_types::descriptor::image_copy_buffer;

    let size = u64::from(padded_bytes_per_row) * u64::from(extent.height);
    stage_readback(device, queue, labels, size, |encoder, staging| {
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            image_copy_buffer(staging, padded_bytes_per_row, extent.height),
            extent,
        );
    })
}

pub(in super::super) fn copy_readback_rows(
    data: &[u8],
    padded: usize,
    unpadded: usize,
    height: usize,
    capacity: usize,
) -> Vec<u8> {
    let mut rows = Vec::with_capacity(capacity);
    for y in 0..height {
        let start = y * padded;
        rows.extend_from_slice(&data[start..start + unpadded]);
    }
    rows
}

pub(in super::super) fn map_idle_readback<'a>(
    device: &wgpu::Device,
    buffer: &'a wgpu::Buffer,
) -> wgpu::BufferSlice<'a> {
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    wait_for_device_idle(device);
    slice
}

pub(in super::super) fn map_readback<'a>(
    device: &wgpu::Device,
    buffer: &'a wgpu::Buffer,
) -> Result<wgpu::BufferSlice<'a>, RenderError> {
    let slice = buffer.slice(..);
    let rx = crate::core::gpu::map_read_channel(&slice);
    wait_for_device_idle(device);
    rx.recv()
        .map_err(|_| RenderError::readback("map_async channel closed"))?
        .map_err(|e| RenderError::Readback(format!("MapAsync failed: {:?}", e)))?;
    Ok(slice)
}

pub(super) fn read_output_rgba8(
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, RenderError> {
    let data = read_texture_bytes(texture, width, height, 8)?;
    let padded_bpr = align_copy_bpr(width * 8) as usize;
    Ok(decode_rgba16f_as_opaque_rgba8(
        &data, width, height, padded_bpr,
    ))
}

fn rgba16f_pixels<const N: usize>(data: &[u8]) -> impl Iterator<Item = [f32; N]> + '_ {
    data.chunks_exact(8).map(|pixel| {
        std::array::from_fn(|i| f16::from_le_bytes([pixel[i * 2], pixel[i * 2 + 1]]).to_f32())
    })
}

pub(in super::super) fn rgba16f_channels<const N: usize>(data: &[u8]) -> Vec<f32> {
    let mut values = Vec::with_capacity(data.len() / 8 * N);
    values.extend(rgba16f_pixels::<N>(data).flatten());
    values
}

fn rgb16f_rows(
    data: &[u8],
    width: u32,
    height: u32,
    padded_bpr: usize,
) -> impl Iterator<Item = [f32; 3]> + '_ {
    (0..height as usize).flat_map(move |y| {
        let start = y * padded_bpr;
        rgba16f_pixels(&data[start..start + width as usize * 8])
    })
}

pub(in super::super) fn decode_rgba16f_as_opaque_rgba8(
    data: &[u8],
    width: u32,
    height: u32,
    padded_bpr: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for rgb in rgb16f_rows(data, width, height, padded_bpr) {
        let [r, g, b] = rgb.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        out.extend_from_slice(&[r, g, b, 255]);
    }
    out
}

pub(super) fn read_aov(
    kind: AovKind,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, RenderError> {
    let format = kind.texture_format();
    let (bytes_per_pixel, convert_rgba16f_to_rgb_f32): (u32, bool) = match format {
        wgpu::TextureFormat::Rgba16Float => (8, true),
        wgpu::TextureFormat::R32Float => (4, false),
        wgpu::TextureFormat::R8Unorm => (1, false),
        _ => return Err(RenderError::readback("Unsupported AOV format")),
    };
    let data = read_texture_bytes(texture, width, height, bytes_per_pixel)?;
    let padded_bpr = align_copy_bpr(width * bytes_per_pixel) as usize;

    if convert_rgba16f_to_rgb_f32 {
        let mut out = Vec::with_capacity((width as usize) * (height as usize) * 12);
        for rgb in rgb16f_rows(&data, width, height, padded_bpr) {
            extend_slices!(out, for value in rgb => &value.to_le_bytes());
        }
        Ok(out)
    } else {
        let row_bytes = width as usize * bytes_per_pixel as usize;
        Ok(copy_readback_rows(
            &data,
            padded_bpr,
            row_bytes,
            height as usize,
            row_bytes * height as usize,
        ))
    }
}

fn read_texture_bytes(
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    bytes_per_pixel: u32,
) -> Result<Vec<u8>, RenderError> {
    use crate::core::gpu_types::extent_2d;
    let g = try_ctx()?;
    let row_bytes = width * bytes_per_pixel;
    let padded_bpr = align_copy_bpr(row_bytes);
    let (read_buf, _) = stage_readback(
        &g.device,
        &g.queue,
        ("pt-readback", "pt-readback-encoder"),
        (padded_bpr as u64) * (height as u64),
        |encoder, staging| {
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::ImageCopyBuffer {
                buffer: staging,
                layout: crate::core::gpu_types::descriptor::nonzero_image_data_layout(padded_bpr, height),
            },
            extent_2d(width, height),
        );
        },
    )?;
    crate::core::gpu::wait_for_device_idle(&g.device);

    let slice = map_readback(&g.device, &read_buf)?;

    Ok(read_mapped_vec(&read_buf, &slice))
}
