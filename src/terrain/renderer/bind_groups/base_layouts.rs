use crate::core::gpu_types::{DeviceSetup as _, layout as gpu_layout};
use super::{buffer, sampled_texture, sampler, FILTERABLE_FLOAT, UNFILTERABLE_FLOAT};
use wgpu::SamplerBindingType::{Filtering, NonFiltering};
use wgpu::TextureViewDimension::{Cube, D2Array, D2};
use wgpu::{BufferBindingType, ShaderStages as Stages, TextureSampleType};

pub(in crate::terrain::renderer) struct BaseBindGroupLayouts {
    pub(in crate::terrain::renderer) bind_group_layout: wgpu::BindGroupLayout,
    pub(in crate::terrain::renderer) ibl_bind_group_layout: wgpu::BindGroupLayout,
    pub(in crate::terrain::renderer) blit_bind_group_layout: wgpu::BindGroupLayout,
}

pub(in crate::terrain::renderer) fn create_base_bind_group_layouts(
    device: &wgpu::Device,
) -> BaseBindGroupLayouts {
    let bind_group_layout = device.bind_group_layout(
        "terrain_pbr_pom.bind_group_layout",
        &repeat_calls! { array
            before [
                buffer(
                    0,
                    Stages::VERTEX_FRAGMENT | Stages::COMPUTE,
                    BufferBindingType::Uniform,
                ),
                sampled_texture(
                    1,
                    Stages::VERTEX_FRAGMENT | Stages::COMPUTE,
                    D2,
                    UNFILTERABLE_FLOAT,
                ),
                sampler(2, Stages::VERTEX_FRAGMENT | Stages::COMPUTE, NonFiltering),
                sampled_texture(3, Stages::FRAGMENT, D2Array, FILTERABLE_FLOAT),
                sampler(4, Stages::FRAGMENT, Filtering),
                buffer(
                    5,
                    Stages::VERTEX_FRAGMENT | Stages::COMPUTE,
                    BufferBindingType::Uniform,
                ),
                sampled_texture(6, Stages::FRAGMENT, D2, FILTERABLE_FLOAT),
                sampler(7, Stages::FRAGMENT, Filtering),
                buffer(8, Stages::VERTEX_FRAGMENT, BufferBindingType::Uniform),
                sampled_texture(
                    9,
                    Stages::VERTEX_FRAGMENT | Stages::COMPUTE,
                    D2,
                    UNFILTERABLE_FLOAT,
                ),
                sampler(10, Stages::FRAGMENT, NonFiltering),
                sampled_texture(11, Stages::VERTEX_FRAGMENT, D2, UNFILTERABLE_FLOAT),
                sampled_texture(12, Stages::FRAGMENT, D2, UNFILTERABLE_FLOAT),
                sampler(13, Stages::FRAGMENT, NonFiltering),
                sampled_texture(14, Stages::FRAGMENT, D2, FILTERABLE_FLOAT),
                sampler(15, Stages::FRAGMENT, Filtering),
                sampled_texture(16, Stages::FRAGMENT, D2, UNFILTERABLE_FLOAT),
                sampler(17, Stages::FRAGMENT, NonFiltering),
                sampled_texture(18, Stages::FRAGMENT, D2, UNFILTERABLE_FLOAT),
                sampler(19, Stages::FRAGMENT, NonFiltering),
                gpu_layout::buffer_with_options(
                    20,
                    wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferBindingType::Storage { read_only: true },
                    false,
                    std::num::NonZeroU64::new(96),
                )
            ];
            using [function sampled_texture];
            (21, Stages::VERTEX_FRAGMENT | Stages::COMPUTE, D2, UNFILTERABLE_FLOAT),
            (22, Stages::VERTEX_FRAGMENT | Stages::COMPUTE, D2, UNFILTERABLE_FLOAT),
            (23, Stages::FRAGMENT, D2, TextureSampleType::Uint),
        },
    );

    let ibl_bind_group_layout = device.bind_group_layout(
        "terrain_pbr_pom.ibl_bind_group_layout",
        &[
            sampled_texture(0, Stages::FRAGMENT, Cube, FILTERABLE_FLOAT),
            sampled_texture(1, Stages::FRAGMENT, Cube, FILTERABLE_FLOAT),
            sampler(2, Stages::FRAGMENT, Filtering),
            sampled_texture(3, Stages::FRAGMENT, D2, FILTERABLE_FLOAT),
            buffer(4, Stages::FRAGMENT, BufferBindingType::Uniform),
        ],
    );

    let blit_bind_group_layout = device.bind_group_layout(
        "terrain_pbr_pom.blit_bind_group_layout",
        &[
            sampled_texture(0, Stages::FRAGMENT, D2, FILTERABLE_FLOAT),
            sampler(1, Stages::FRAGMENT, Filtering),
        ],
    );

    BaseBindGroupLayouts {
        bind_group_layout,
        ibl_bind_group_layout,
        blit_bind_group_layout,
    }
}
