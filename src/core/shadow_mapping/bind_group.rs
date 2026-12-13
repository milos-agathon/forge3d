use crate::core::{gpu_types::{DeviceSetup as _, layout as gpu_layout}, shadow_mapping::CsmUniforms};
use wgpu::{BindGroupLayout, Device, SamplerBindingType, ShaderStages, TextureViewDimension};

/// Create default shadow mapping bind group layout
pub fn create_shadow_bind_group_layout(device: &Device) -> BindGroupLayout {
    use crate::core::gpu_types::layout;
    device.bind_group_layout(
        "shadow_bind_group_layout",
        &[
            // CSM uniforms
            gpu_layout::uniform_with_size(
                0, ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                Some(std::num::NonZeroU64::new(std::mem::size_of::<CsmUniforms>() as u64).unwrap()),
            ),
            // Shadow map texture array
            layout::depth_texture(1, ShaderStages::FRAGMENT, TextureViewDimension::D2Array),
            // Shadow sampler
            layout::sampler(2, ShaderStages::FRAGMENT, SamplerBindingType::Comparison),
        ],
    )
}
