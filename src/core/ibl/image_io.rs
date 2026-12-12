use crate::core::error::error_string;
use crate::core::gpu_types::{QueueUpload as _, DeviceSetup as _, labeled_encoder};
use crate::core::gpu_types::descriptor::{cube_view_descriptor, labeled_view_descriptor};
use super::*;
use crate::core::resource_tracker::{tracked_create_texture, TrackedTexture};

impl IBLRenderer {
    pub(super) fn upload_cubemap(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        base_size: u32,
        mip_levels: u32,
        bytes: &[u8],
    ) -> Result<(TrackedTexture, wgpu::TextureView), String> {
        use crate::core::gpu_types::{descriptor, extent_2d};
        let expected_len = cubemap_data_len(base_size, mip_levels, 8);
        reject_if!(bytes.len() != expected_len => "IBL cache cubemap payload size mismatch".into());

        let texture = tracked_create_texture(
            device,
            &crate::core::gpu_types::descriptor::mip_chain(
                Some("ibl.cache.cubemap"),
                crate::core::texture_layout::extent_3d(base_size, base_size, CUBE_FACE_COUNT),
                mip_levels, wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            ),
        ).map_err(error_string)?;

        let mut offset = 0usize;
        for mip in 0..mip_levels {
            let mip_size = (base_size >> mip).max(1);
            let stride = (mip_size * mip_size * 8) as usize;
            for face in 0..CUBE_FACE_COUNT {
                let slice = &bytes[offset..offset + stride];
                offset += stride;
                let (padded, bpr) = pad_image_rows(slice, mip_size, mip_size, 8);
                queue.write_texture(
                    crate::core::gpu_types::descriptor::image_layer(&texture, mip, face),
                    &padded,
                    descriptor::image_data_layout(bpr, mip_size),
                    extent_2d(mip_size, mip_size),
                );
            }
        }

        let view = texture.create_view(&cube_view_descriptor(
            "ibl.cache.cubemap.view",
            wgpu::TextureFormat::Rgba16Float,
            Some(mip_levels),
        ));

        Ok((texture, view))
    }

    pub(super) fn upload_2d(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        bytes: &[u8],
    ) -> Result<(TrackedTexture, wgpu::TextureView), String> {
        let expected = (width * height * 8) as usize;
        reject_if!(bytes.len() != expected => "IBL cache BRDF payload size mismatch".into());

        let texture = device.tracked_sampled_upload(
            "ibl.cache.brdf", [width, height], wgpu::TextureFormat::Rgba16Float,
        ).map_err(error_string)?;

        let (padded, bpr) = pad_image_rows(bytes, width, height, 8);
        queue.write_image_2d(&texture, &padded, bpr, width, height);

        let view = texture.create_view(&labeled_view_descriptor("ibl.cache.brdf.view"));
        Ok((texture, view))
    }

    pub(super) fn download_cubemap(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        base_size: u32,
        mip_levels: u32,
    ) -> Result<Vec<u8>, String> {
        use crate::core::gpu_types::extent_2d;
        let bytes_per_pixel = 8usize;
        let total_len = cubemap_data_len(base_size, mip_levels, bytes_per_pixel);
        let mut result = Vec::with_capacity(total_len);

        let mut encoder = labeled_encoder(device, "ibl.download.cubemap.encoder");

        let mut buffer_slices = Vec::new();

        for mip in 0..mip_levels {
            let mip_size = (base_size >> mip).max(1);
            let padded_row = align_to(bytes_per_pixel * mip_size as usize, COPY_ALIGNMENT);
            let padded_face = padded_row * mip_size as usize;
            let padded_mip = padded_face * CUBE_FACE_COUNT as usize;

            let buffer = device.tracked_readback(
                &format!("ibl.download.cubemap.buffer.mip{mip}"), padded_mip as u64,
            ).map_err(error_string)?;

            for face in 0..CUBE_FACE_COUNT {
                encoder.copy_texture_to_buffer(
                    crate::core::gpu_types::descriptor::image_layer(texture, mip, face),
                    wgpu::ImageCopyBuffer {
                        buffer: &buffer,
                        layout: wgpu::ImageDataLayout {
                            offset: (face as usize * padded_face) as u64,
                            bytes_per_row: Some(padded_row as u32),
                            rows_per_image: Some(mip_size),
                        },
                    },
                    extent_2d(mip_size, mip_size),
                );
            }

            buffer_slices.push((buffer, padded_row, mip_size));
        }

        queue.submit(Some(encoder.finish()));

        for (buffer, _, _) in buffer_slices.iter() {
            buffer.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        }
        crate::core::gpu::wait_for_device_idle(&device);

        for (buffer, padded_row, mip_size) in buffer_slices.iter() {
            let data = buffer.slice(..).get_mapped_range();
            for face in 0..CUBE_FACE_COUNT as usize {
                let face_offset = face * (*padded_row as usize * *mip_size as usize);
                let face_slice =
                    &data[face_offset..face_offset + (*padded_row as usize * *mip_size as usize)];
                let tight = strip_image_padding(face_slice, *mip_size, *mip_size, 8);
                result.extend_from_slice(&tight);
            }
            drop(data);
            buffer.unmap();
        }

        Ok(result)
    }

    pub(super) fn download_2d(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        use crate::core::gpu_types::{descriptor, extent_2d};
        let bytes_per_pixel = 8usize;
        let padded_row = align_to(bytes_per_pixel * width as usize, COPY_ALIGNMENT);
        let padded_total = padded_row * height as usize;

        let buffer = device.tracked_readback(
            "ibl.download.brdf.buffer", padded_total as u64,
        ).map_err(error_string)?;

        let mut encoder = labeled_encoder(device, "ibl.download.brdf.encoder");

        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            descriptor::image_copy_buffer(&buffer, padded_row as u32, height),
            extent_2d(width, height),
        );

        queue.submit(Some(encoder.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        crate::core::gpu::wait_for_device_idle(&device);

        let data = buffer.slice(..).get_mapped_range();
        let tight = strip_image_padding(&data, width, height, bytes_per_pixel);
        buffer.unmap();
        Ok(tight)
    }
}
