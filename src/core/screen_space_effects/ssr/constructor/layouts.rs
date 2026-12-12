use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::core::gpu_types::layout::compute::{uniform, write_only_texture_2d, storage};

pub(super) fn create_layouts(device: &Device) -> ConstructorLayouts {
    ConstructorLayouts {
        trace_bind_group_layout: device.bind_group_layout("p5.ssr.trace.bgl", &[
            texture_entry(0, false, TextureViewDimension::D2),
            texture_entry(1, false, TextureViewDimension::D2),
            write_only_texture_2d(2, TextureFormat::Rgba16Float),
            uniform(3),
            uniform(4),
            storage(5, false),
        ]),
        shade_bind_group_layout: device.bind_group_layout("p5.ssr.shade.bgl", &[
            texture_entry(0, true, TextureViewDimension::D2),
            sampler_entry(1),
            texture_entry(2, false, TextureViewDimension::D2),
            texture_entry(3, false, TextureViewDimension::D2),
            texture_entry(4, true, TextureViewDimension::D2),
            texture_entry(5, false, TextureViewDimension::D2),
            write_only_texture_2d(6, TextureFormat::Rgba16Float),
            uniform(7),
            uniform(8),
            storage(9, false),
        ]),
        fallback_bind_group_layout: device.bind_group_layout("p5.ssr.fallback.bgl", &[
            texture_entry(0, false, TextureViewDimension::D2),
            texture_entry(1, false, TextureViewDimension::D2),
            texture_entry(2, false, TextureViewDimension::D2),
            texture_entry(3, false, TextureViewDimension::D2),
            texture_entry(4, true, TextureViewDimension::Cube),
            sampler_entry(5),
            write_only_texture_2d(6, TextureFormat::Rgba16Float),
            uniform(7),
            uniform(8),
            storage(9, false),
        ]),
        temporal_bind_group_layout: device.bind_group_layout("p5.ssr.temporal.bgl", &[
            texture_entry(0, false, TextureViewDimension::D2),
            texture_entry(1, false, TextureViewDimension::D2),
            write_only_texture_2d(2, TextureFormat::Rgba16Float),
            uniform(3),
        ]),
        composite_bind_group_layout: device.bind_group_layout("p5.ssr.composite.bgl", &[
            texture_entry(0, true, TextureViewDimension::D2),
            texture_entry(1, false, TextureViewDimension::D2),
            uniform(2),
            write_only_texture_2d(3, TextureFormat::Rgba8Unorm),
        ]),
    }
}
