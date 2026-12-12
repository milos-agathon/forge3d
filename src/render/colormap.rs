use crate::core::{gpu_types::{DeviceSetup as _, QueueUpload as _}, error::RenderResult};
use crate::core::resource_tracker::TrackedTexture;
use wgpu::*;

pub struct ColormapGpu {
    pub texture: TrackedTexture,
    pub view: TextureView,
    pub sampler: Sampler,
    pub width: u32,
}

impl ColormapGpu {
    pub fn from_rgba_u8(
        device: &Device,
        queue: &Queue,
        data: &[u8],
        width: u32,
    ) -> RenderResult<Self> {
        use crate::core::gpu_types::extent_2d;
        let size = extent_2d(width, 1);
        let texture = device.tracked_sampled_upload(
            "forge3d_colormap", (size, TextureDimension::D2), TextureFormat::Rgba8Unorm,
        )?;
        queue.write_image(&texture, data, width * 4, size);
        let view = texture.default_view();
        let sampler = device.linear_sampler("forge3d_colormap_sampler", wgpu::FilterMode::Nearest);
        Ok(Self {
            texture,
            view,
            sampler,
            width,
        })
    }
}
