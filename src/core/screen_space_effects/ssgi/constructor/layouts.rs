use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::core::gpu_types::layout::compute::{uniform, write_only_texture_2d};

pub(super) fn create_layouts(device: &Device) -> ConstructorLayouts {
    ConstructorLayouts {
        trace_bind_group_layout: device.bind_group_layout("ssgi_trace_bgl", &[
            texture_entry(0, false, TextureViewDimension::D2),
            texture_entry(1, false, TextureViewDimension::D2),
            texture_entry(2, false, TextureViewDimension::D2),
            write_only_texture_2d(3, TextureFormat::Rgba16Float),
            uniform(4),
            uniform(5),
        ]),
        shade_bind_group_layout: device.bind_group_layout("ssgi_shade_bgl", &[
            texture_entry(0, true, TextureViewDimension::D2),
            sampler_entry(1),
            texture_entry(2, true, TextureViewDimension::Cube),
            sampler_entry(3),
            texture_entry(4, false, TextureViewDimension::D2),
            write_only_texture_2d(5, TextureFormat::Rgba16Float),
            uniform(6),
            uniform(7),
            texture_entry(8, false, TextureViewDimension::D2),
            texture_entry(9, false, TextureViewDimension::D2),
        ]),
        temporal_bind_group_layout: device.bind_group_layout("ssgi_temporal_bind_group_layout", &[
            texture_entry(0, false, TextureViewDimension::D2),
            texture_entry(1, false, TextureViewDimension::D2),
            write_only_texture_2d(2, TextureFormat::Rgba16Float),
            uniform(3),
            texture_entry(4, false, TextureViewDimension::D2),
            texture_entry(5, false, TextureViewDimension::D2),
        ]),
        upsample_bind_group_layout: device.bind_group_layout("ssgi_upsample_bind_group_layout", &[
            texture_entry(0, true, TextureViewDimension::D2),
            write_only_texture_2d(1, TextureFormat::Rgba16Float),
            sampler_entry(2),
            texture_entry(3, false, TextureViewDimension::D2),
            texture_entry(4, false, TextureViewDimension::D2),
            uniform(5),
        ]),
        composite_bind_group_layout: device.bind_group_layout("ssgi_composite_bind_group_layout", &[
            texture_entry(0, false, TextureViewDimension::D2),
            write_only_texture_2d(1, TextureFormat::Rgba8Unorm),
            texture_entry(2, true, TextureViewDimension::D2),
            uniform(3),
        ]),
    }
}
