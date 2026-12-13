use crate::core::gpu_types::labeled_encoder;
use super::*;
use numpy::PyArray1;

fn wait_for_buffer_map(
    device: &wgpu::Device,
    slice: &wgpu::BufferSlice<'_>,
    cancel_message: &'static str,
) -> PyResult<()> {
    let receiver = crate::core::gpu::map_read_oneshot(&slice);
    crate::core::gpu::wait_for_device_idle(&device);
    let recv = pollster::block_on(receiver.receive())
        .ok_or_else(|| PyRuntimeError::new_err(cancel_message))?;
    apply_if!(let Err(error) = recv =>
        return Err(PyRuntimeError::new_err(format!("map_async error: {:?}", error))));
    Ok(())
}

#[cfg(not(feature = "weighted-oit"))]
pub(super) fn weighted_oit_not_enabled_err() -> PyErr {
    PyRuntimeError::new_err("Weighted OIT feature not enabled. Build with --features weighted-oit")
}

fn read_texture<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    [width, height]: [u32; 2],
    row_elements: u32,
    copy_label: &'static str,
    read_label: &'static str,
    cancel_message: &'static str,
) -> PyResult<Vec<T>> {
    use crate::core::gpu_types::{descriptor, extent_2d};
    let tight_row = row_elements * std::mem::size_of::<T>() as u32;
    let bytes_per_row = (tight_row + 255) / 256 * 256;
    let size = (bytes_per_row * height) as u64;
    let buffer = crate::core::resource_tracker::tracked_readback_buffer(device, read_label, size)?;
    let mut encoder = labeled_encoder(device, copy_label);
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        descriptor::image_copy_buffer(&buffer, bytes_per_row, height),
        extent_2d(width, height),
    );
    queue.submit(Some(encoder.finish()));
    crate::core::gpu::wait_for_device_idle(&device);

    let slice = buffer.slice(..);
    wait_for_buffer_map(device, &slice, cancel_message)?;
    let data = slice.get_mapped_range();
    let mut values = vec![T::zeroed(); (height * row_elements) as usize];
    let output: &mut [u8] = bytemuck::cast_slice_mut(&mut values);
    for row in 0..height as usize {
        let src = &data[row * bytes_per_row as usize..][..tight_row as usize];
        let dst = &mut output[row * tight_row as usize..][..tight_row as usize];
        dst.copy_from_slice(src);
    }
    drop(data);
    buffer.unmap();
    Ok(values)
}

pub(super) fn read_rgba_texture_to_py(
    py: Python<'_>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    copy_label: &'static str,
    read_label: &'static str,
    cancel_message: &'static str,
) -> PyResult<Py<PyAny>> {
    let linear_light = texture.format() == wgpu::TextureFormat::Rgba16Float;
    let pixel_bytes = if linear_light { 8 } else { 4 };
    let rgba = read_texture::<u8>(
        device,
        queue,
        texture,
        [width, height],
        width * pixel_bytes,
        copy_label,
        read_label,
        cancel_message,
    )?;
    let shape = [height as usize, width as usize, 4];
    if linear_light {
        let linear: Vec<f32> = crate::util::map_collect(rgba.chunks_exact(2), |pair| {
            half::f16::from_le_bytes([pair[0], pair[1]]).to_f32()
        });
        let array = PyArray1::<f32>::from_vec_bound(py, linear).reshape(shape)?;
        Ok(array.into_py(py))
    } else {
        let array = PyArray1::<u8>::from_vec_bound(py, rgba).reshape(shape)?;
        Ok(array.into_py(py))
    }
}

pub(super) fn read_u32_texture_to_py(
    py: Python<'_>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    copy_label: &'static str,
    read_label: &'static str,
    cancel_message: &'static str,
) -> PyResult<Py<PyAny>> {
    let ids = read_texture::<u32>(
        device,
        queue,
        texture,
        [width, height],
        width,
        copy_label,
        read_label,
        cancel_message,
    )?;
    let array =
        PyArray1::<u32>::from_vec_bound(py, ids).reshape([height as usize, width as usize])?;
    Ok(array.into_py(py))
}

#[cfg(feature = "weighted-oit")]
pub(super) fn read_single_u32_pixel(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    x: u32,
    y: u32,
    copy_label: &'static str,
    read_label: &'static str,
    cancel_message: &'static str,
) -> PyResult<u32> {
    use crate::core::{gpu::read_mapped, gpu_types::extent_2d};
    let buffer = crate::core::resource_tracker::tracked_readback_buffer(device, read_label, 4)?;
    let mut encoder = labeled_encoder(device, copy_label);
    encoder.copy_texture_to_buffer(
        wgpu::ImageCopyTexture {
            origin: wgpu::Origin3d { x, y, z: 0 },
            ..texture.as_image_copy()
        },
        wgpu::ImageCopyBuffer {
            buffer: &buffer,
            layout: wgpu::ImageDataLayout::default(),
        },
        extent_2d(1, 1),
    );
    queue.submit(Some(encoder.finish()));
    crate::core::gpu::wait_for_device_idle(&device);

    let slice = buffer.slice(..);
    wait_for_buffer_map(device, &slice, cancel_message)?;
    Ok(read_mapped(&buffer, &slice, |data| bytemuck::from_bytes::<u32>(&data[..4]).to_owned()))
}
