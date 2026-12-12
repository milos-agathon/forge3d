use crate::core::gpu_types::{DeviceSetup as _, layout as gpu_layout};
use wgpu::SamplerBindingType::{Comparison, Filtering, NonFiltering};
use wgpu::TextureViewDimension::{D2Array, D2, D3};
use wgpu::{BufferBindingType, ShaderStages as Stages, TextureSampleType};

use super::*;

impl TerrainScene {
    /// Create shadow bind group layout for terrain shader (group 3)
    /// Matches terrain_pbr_pom.wgsl @group(3) bindings: CSM uniforms, shadow maps, moment maps
    pub(in crate::terrain::renderer) fn create_shadow_bind_group_layout(
        device: &wgpu::Device,
    ) -> wgpu::BindGroupLayout {
        device.bind_group_layout(
            "terrain_pbr_pom.shadow_bind_group_layout",
            &[
                gpu_layout::read_only_storage(0, Stages::FRAGMENT),
                sampled_texture(1, Stages::FRAGMENT, D2Array, TextureSampleType::Depth),
                sampler(2, Stages::FRAGMENT, Comparison),
                sampled_texture(3, Stages::FRAGMENT, D2Array, FILTERABLE_FLOAT),
                sampler(4, Stages::FRAGMENT, Filtering),
            ],
        )
    }

    /// Create the dedicated shared-atmosphere layout at terrain group 4.
    ///
    /// The legacy function name is retained to avoid needless internal churn,
    /// but the group exclusively owns fog, sky, and AETHER LUT resources. The
    /// other terrain bind-group indices remain stable.
    pub(in crate::terrain::renderer) fn create_fog_bind_group_layout(
        device: &wgpu::Device,
    ) -> wgpu::BindGroupLayout {
        device.bind_group_layout(
            "terrain_pbr_pom.atmosphere_bind_group_layout",
            &repeat_calls! { array
                before [
                    buffer(
                        0,
                        Stages::FRAGMENT | Stages::COMPUTE,
                        BufferBindingType::Uniform,
                    )
                ];
                using [function sampled_texture];
                (1, Stages::FRAGMENT | Stages::COMPUTE, D2, UNFILTERABLE_FLOAT),
                (2, Stages::FRAGMENT | Stages::COMPUTE, D3, UNFILTERABLE_FLOAT),
                (3, Stages::FRAGMENT, D3, FILTERABLE_FLOAT),
                (4, Stages::FRAGMENT, D2, UNFILTERABLE_FLOAT),
            },
        )
    }

    pub(in crate::terrain::renderer) fn create_material_layer_bind_group_layout(
        device: &wgpu::Device,
    ) -> wgpu::BindGroupLayout {
        device.bind_group_layout(
            "terrain_pbr_pom.material_layer_bind_group_layout",
            &[
                buffer(0, Stages::FRAGMENT, BufferBindingType::Uniform),
                buffer(1, Stages::FRAGMENT, BufferBindingType::Uniform),
                gpu_layout::read_only_storage(2, Stages::FRAGMENT),
                buffer(3, Stages::FRAGMENT, BufferBindingType::Uniform),
                sampled_texture(4, Stages::FRAGMENT, D2Array, FILTERABLE_FLOAT),
                sampler(5, Stages::FRAGMENT, Filtering),
                // VT bindings (6-10, but labeled as 3-7 in spec)
                // binding 6: VT uniforms
                buffer(6, Stages::FRAGMENT, BufferBindingType::Uniform),
                // binding 7: VT fallback colors
                buffer(7, Stages::FRAGMENT, BufferBindingType::Uniform),
                // binding 8: VT atlas texture_2d
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: if super::super::virtual_texture::bindless_bc_supported(device) {
                        // Must equal the sized `binding_array` emitted by
                        // `shader_sources::terrain_bindless`.
                        std::num::NonZeroU32::new(crate::shader_sources::VT_ATLAS_BINDING_COUNT)
                    } else {
                        None
                    },
                },
                // binding 9: VT atlas sampler
                sampler(9, Stages::FRAGMENT, Filtering),
                // binding 10: VT page table texture array (NonFiltering for textureLoad)
                sampled_texture(10, Stages::FRAGMENT, D2Array, UNFILTERABLE_FLOAT),
                // binding 11: VT feedback buffer
                gpu_layout::writable_storage(11, Stages::FRAGMENT),
                // Optional per-texel terrain material maps.
                sampled_texture(12, Stages::FRAGMENT, D2, FILTERABLE_FLOAT),
                sampled_texture(13, Stages::FRAGMENT, D2, FILTERABLE_FLOAT),
                sampled_texture(14, Stages::FRAGMENT, D2, FILTERABLE_FLOAT),
                sampler(15, Stages::FRAGMENT, Filtering),
                sampled_texture(17, Stages::FRAGMENT, D2, FILTERABLE_FLOAT),
                gpu_layout::writable_storage(16, Stages::FRAGMENT),
            ],
        )
    }

    pub(in crate::terrain::renderer) fn create_water_reflection_bind_group_layout(
        device: &wgpu::Device,
    ) -> wgpu::BindGroupLayout {
        device.bind_group_layout(
            "terrain_pbr_pom.water_reflection_bind_group_layout",
            &[
                buffer(0, Stages::VERTEX_FRAGMENT, BufferBindingType::Uniform),
                sampled_texture(1, Stages::FRAGMENT, D2, FILTERABLE_FLOAT),
                sampler(2, Stages::FRAGMENT, Filtering),
            ],
        )
    }

    pub(in crate::terrain::renderer) fn create_shadow_depth_bind_group_layout(
        device: &wgpu::Device,
    ) -> wgpu::BindGroupLayout {
        device.bind_group_layout(
            "terrain.shadow_depth.bind_group_layout",
            &[
                gpu_layout::buffer_with_options(
                    0,
                    wgpu::ShaderStages::VERTEX,
                    wgpu::BufferBindingType::Uniform,
                    false,
                    Some(
                        std::num::NonZeroU64::new(std::mem::size_of::<ShadowPassUniforms>() as u64)
                            .unwrap(),
                    ),
                ),
                sampled_texture(1, Stages::VERTEX_FRAGMENT, D2, UNFILTERABLE_FLOAT),
                sampler(2, Stages::VERTEX, NonFiltering),
                sampled_texture(3, Stages::VERTEX, D2, UNFILTERABLE_FLOAT),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_shadow_bind_group_layout_is_gpu_valid() {
        let context = crate::core::gpu::try_ctx().expect("shadow-layout test requires a GPU");
        context
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let layout = TerrainScene::create_shadow_bind_group_layout(context.device.as_ref());
        let validation_error = pollster::block_on(context.device.pop_error_scope());
        drop(layout);
        assert!(
            validation_error.is_none(),
            "terrain shadow bind-group layout must be valid: {validation_error:?}"
        );
    }

    #[test]
    fn atmosphere_layout_accepts_nephele_light_transmittance_binding(
    ) -> crate::core::error::RenderResult<()> {
        let context = crate::core::gpu::try_ctx()?;
        let uniform = crate::core::resource_tracker::tracked_create_buffer(
            context.device.as_ref(),
            &crate::core::gpu_types::unmapped_buffer_descriptor(
                "terrain.atmosphere-layout-test.uniform",
                16,
                wgpu::BufferUsages::UNIFORM,
            ),
        )?;
        let texture = |label,
                       dimension,
                       depth_or_array_layers|
         -> crate::core::error::RenderResult<(
            crate::core::resource_tracker::TrackedTexture,
            wgpu::TextureView,
        )> {
            let texture = crate::core::resource_tracker::tracked_create_texture(
                context.device.as_ref(),
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )?;
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            Ok((texture, view))
        };
        let (_sky_texture, sky) = texture(
            "terrain.atmosphere-layout-test.sky",
            wgpu::TextureDimension::D2,
            1,
        )?;
        let (_scattering_texture, scattering) = texture(
            "terrain.atmosphere-layout-test.scattering",
            wgpu::TextureDimension::D3,
            1,
        )?;
        let (_transmittance_texture, transmittance) = texture(
            "terrain.atmosphere-layout-test.transmittance",
            wgpu::TextureDimension::D3,
            1,
        )?;
        let layout = TerrainScene::create_fog_bind_group_layout(context.device.as_ref());
        context
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let bind_group = context.device.bind_group(
            "terrain.atmosphere-layout-test.bind-group",
            &layout,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&sky),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&scattering),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&transmittance),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&sky),
                },
            ],
        );
        let validation_error = pollster::block_on(context.device.pop_error_scope());
        drop(bind_group);
        assert!(
            validation_error.is_none(),
            "atmosphere layout must accept NEPHELE bindings 3 and 4: {validation_error:?}"
        );
        Ok(())
    }
}
