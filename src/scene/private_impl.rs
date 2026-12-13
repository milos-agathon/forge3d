use super::texture_helpers::{create_color_texture, create_msaa_targets, create_normal_texture};
use super::*;

fn color_storage_view(color: &wgpu::Texture) -> wgpu::TextureView {
    color.create_view(&crate::core::gpu_types::descriptor::formatted_2d_view(
        "scene-color-storage",
        wgpu::TextureFormat::Rgba8Unorm,
    ))
}

include!("private_impl/effects.rs");
include!("private_impl/msaa.rs");
include!("private_impl/clouds.rs");
