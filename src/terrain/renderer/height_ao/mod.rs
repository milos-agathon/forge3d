use super::*;
use crate::terrain::render_params;

mod init;
mod passes;
mod pipelines;

pub(super) use init::{create_heightfield_init_resources, HeightfieldResources};

/// Mutable output attachments for one heightfield lighting pass, in release order.
#[derive(Default)]
pub(super) struct HeightfieldOutput {
    pub(super) texture: Mutex<Option<crate::core::resource_tracker::TrackedTexture>>,
    pub(super) storage_view: Mutex<Option<wgpu::TextureView>>,
    pub(super) sample_view: Mutex<Option<wgpu::TextureView>>,
    pub(super) size: Mutex<(u32, u32)>,
}

impl HeightfieldOutput {
    pub(super) fn dimensions(&self, poisoned: &'static str) -> Result<(u32, u32)> {
        Ok(*lock_resource(&self.size, poisoned)?)
    }
}

#[derive(Clone, Copy)]
pub(super) enum HeightfieldPass {
    AmbientOcclusion,
    SunVisibility,
}

// The output allocator and encoder use the same labels, including lock errors.
macro_rules! pass_label {
    ($pass:expr, $prefix:literal, $suffix:literal) => {
        match $pass {
            HeightfieldPass::AmbientOcclusion => concat!($prefix, "height_ao", $suffix),
            HeightfieldPass::SunVisibility => concat!($prefix, "sun_vis", $suffix),
        }
    };
}
pub(super) use pass_label;
