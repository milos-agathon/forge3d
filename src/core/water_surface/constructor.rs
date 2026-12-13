use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::core::{error::RenderResult, gpu_types::binding};
use crate::core::resource_tracker::{
    tracked_create_buffer_from_bytes, tracked_empty_uniform_buffer, TrackedBuffer,
};
use wgpu::{BufferUsages, FragmentState, PrimitiveState, ShaderStages};

impl WaterSurfaceRenderer {
    pub fn new(
        device: &Device,
        color_format: TextureFormat,
        depth_format: Option<TextureFormat>,
        sample_count: u32,
    ) -> RenderResult<Self> {
        use crate::core::gpu_types::{descriptor, layout};
        let params = WaterSurfaceParams::default();
        let uniforms = WaterSurfaceUniforms::default();

        let uniform_buffer = tracked_empty_uniform_buffer::<WaterSurfaceUniforms>(
            device,
            "water_surface_uniform_buffer",
        )?;

        let bind_group_layout = device.bind_group_layout(
            "water_surface_bind_group_layout", &[layout::uniform(0, ShaderStages::VERTEX_FRAGMENT)],
        );
        let bind_group = device.bind_group(
            "water_surface_bind_group", &bind_group_layout, &binding::buffers([(0, &uniform_buffer)]),
        );

        let mask_sampler = device.linear_sampler("water_mask_sampler", wgpu::FilterMode::Nearest);
        let mask_size = (1u32, 1u32);
        let mask_texture = device.tracked_sampled_upload(
            "water_mask_texture", [mask_size.0, mask_size.1], TextureFormat::R8Unorm,
        )?;
        let mask_view = mask_texture.default_view();

        let mask_bind_group_layout = device.bind_group_layout(
            "water_surface_mask_bind_group_layout", &layout::fragment_texture_sampler(),
        );
        let mask_bind_group = device.bind_group(
            "water_surface_mask_bind_group", &mask_bind_group_layout,
            &binding::texture_sampler(&mask_view, &mask_sampler),
        );

        let shader = device.registered_shader(
            "water_surface_shader", include_str!("../../shaders/water_surface.wgsl"),
        );
        let pipeline_layout = device.pipeline_layout(
            "water_surface_pipeline_layout", &[&bind_group_layout, &mask_bind_group_layout],
        );

        let vertex_buffer_layout = descriptor::surface_vertex_layout();
        let water_pipeline = crate::core::shader_registry::create_render_pipeline_scoped(
            device,
            &wgpu::RenderPipelineDescriptor {
                label: Some("water_surface_render_pipeline"),
                layout: Some(&pipeline_layout),
                vertex: descriptor::vertex_stage(&shader, "vs_main", &[vertex_buffer_layout]),
                primitive: PrimitiveState::default(),
                depth_stencil: depth_format.map(|format| descriptor::depth_test(
                    format, false, wgpu::CompareFunction::LessEqual,
                )),
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    ..Default::default()
                },
                fragment: Some(FragmentState {
                    module: &shader,
                    entry_point: "fs_main",
                    targets: &[Some(descriptor::blended_color_target(
                        color_format,
                        wgpu::BlendState::ALPHA_BLENDING,
                    ))],
                }),
                multiview: None,
            },
        );

        let (vertex_buffer, index_buffer, index_count) =
            Self::create_water_surface_geometry(device, params.size)?;

        Ok(Self {
            uniforms,
            params,
            uniform_buffer,
            water_pipeline,
            bind_group_layout,
            bind_group,
            mask_bind_group_layout,
            mask_bind_group,
            mask_texture,
            mask_view,
            mask_sampler,
            mask_size,
            vertex_buffer,
            index_buffer,
            index_count,
            animation_time: 0.0,
            enabled: true,
        })
    }

    fn create_water_surface_geometry(
        device: &Device,
        size: f32,
    ) -> RenderResult<(TrackedBuffer, TrackedBuffer, u32)> {
        let half_size = size * 0.5;
        let subdivisions = 32;
        let step = size / subdivisions as f32;
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        for (y, x) in crate::util::grid_indices(0..=subdivisions, 0..=subdivisions) {
            let world_x = -half_size + x as f32 * step;
            let world_z = -half_size + y as f32 * step;
            let u = x as f32 / subdivisions as f32;
            let v = y as f32 / subdivisions as f32;
            vertices.extend_from_slice(&[world_x, 0.0, world_z, u, v, 0.0, 1.0, 0.0]);
        }

        for (y, x) in crate::util::grid_indices(0..subdivisions, 0..subdivisions) {
            let i0 = y * (subdivisions + 1) + x;
            let i1 = i0 + 1;
            let i2 = i0 + (subdivisions + 1);
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }

        repeat_calls! { bind [function tracked_create_buffer_from_bytes; before (device) then (?)];
            vertex_buffer => (
                "water_surface_vertex_buffer",
                bytemuck::cast_slice(&vertices),
                BufferUsages::VERTEX | BufferUsages::COPY_DST,
            ),
            index_buffer => (
                "water_surface_index_buffer",
                bytemuck::cast_slice(&indices),
                BufferUsages::INDEX | BufferUsages::COPY_DST,
            ),
        };

        Ok((vertex_buffer, index_buffer, indices.len() as u32))
    }
}
