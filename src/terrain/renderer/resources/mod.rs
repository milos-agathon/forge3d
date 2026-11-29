use super::*;

mod ao;
mod init;
mod resize;

pub(super) struct CoarseAo {
    height_digest: [u8; 32],
    texture: crate::core::resource_tracker::TrackedTexture,
    view: wgpu::TextureView,
}

pub(super) use init::create_base_init_resources;
