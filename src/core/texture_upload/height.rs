use crate::core::{gpu_types::DeviceSetup as _, error::{RenderError, RenderResult}};
use crate::core::{memory_tracker::MEMORY_BUDGET_LIMIT, resource_tracker::TrackedTexture};
use crate::core::texture_layout::{copy_texel_rows, extent_2d, resident_2d_size, TransferLayout};

pub fn create_r32f_height_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    data: &[f32],
    width: u32,
    height: u32,
) -> RenderResult<(TrackedTexture, wgpu::TextureView)> {
    let size = (width * height) as usize;
    reject_if!(data.len() != size =>
        RenderError::upload(format!("Data length {} != {} (width*height)", data.len(), size)));

    let texture_bytes = resident_2d_size(width, height, wgpu::TextureFormat::R32Float);
    let limit_bytes = MEMORY_BUDGET_LIMIT;
    reject_if!(texture_bytes > limit_bytes =>
        RenderError::upload(format!(
            "Height texture {width}x{height} ({texture_bytes} bytes) exceeds 512 MiB limit"
        )));

    let texture = allocate_height_texture(device, width, height)?;
    let extent = extent_2d(width, height);
    let layout = height_layout(extent)?;
    {
        let staged;
        let bytes = if layout.bytes_per_row == layout.row_bytes {
            bytemuck::cast_slice(data)
        } else {
            staged = stage_height_data(layout, data);
            &staged
        };
        write_height(queue, &texture, extent, layout, bytes);
    }
    let view = texture.default_view();
    Ok((texture, view))
}

pub fn create_r32f_height_texture_padded(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    data: &[f32],
    width: u32,
    height: u32,
) -> RenderResult<(TrackedTexture, wgpu::TextureView)> {
    let expected = (width as usize) * (height as usize);
    reject_if!(data.len() != expected =>
        RenderError::upload(format!("data length {} != {} (width*height)", data.len(), expected)));

    let extent = extent_2d(width, height);
    let layout = height_layout(extent)?;
    let staged = stage_height_data(layout, data);
    let texture = allocate_height_texture(device, width, height)?;
    write_height(queue, &texture, extent, layout, &staged);
    let view = texture.default_view();
    Ok((texture, view))
}

#[track_caller]
fn allocate_height_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> RenderResult<TrackedTexture> {
    device.tracked_sampled_transfer("height_r32f", [width, height], wgpu::TextureFormat::R32Float)
}

fn height_layout(extent: wgpu::Extent3d) -> RenderResult<TransferLayout> {
    TransferLayout::buffer_copy(
        wgpu::TextureFormat::R32Float,
        wgpu::TextureAspect::All,
        extent,
    )
    .map_err(RenderError::upload)
}

fn stage_height_data(layout: TransferLayout, data: &[f32]) -> Vec<u8> {
    let mut staged = vec![0; layout.transfer_bytes as usize];
    copy_texel_rows(
        &mut staged,
        bytemuck::cast_slice(data),
        layout.row_bytes as usize,
        layout.bytes_per_row as usize,
        layout.rows_per_image as usize,
    );
    staged
}

fn write_height(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    extent: wgpu::Extent3d,
    layout: TransferLayout,
    bytes: &[u8],
) {
    queue.write_texture(
        texture.as_image_copy(),
        bytes,
        layout.image_data_layout(),
        extent,
    );
}
