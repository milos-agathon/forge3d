use super::*;
use crate::core::{gpu_types::DeviceSetup as _, error::RenderResult};
use crate::vector::line_pipeline::StripPass;
use wgpu::{Device, TextureFormat};

impl PointRenderer {
    pub fn new(device: &Device, target_format: TextureFormat) -> RenderResult<Self> {
        use crate::core::gpu_types::layout;
        let shader = super::pipelines::create_shader(device);

        let uniform_buffer = crate::core::resource_tracker::tracked_empty_uniform_buffer::<
            PointUniform,
        >(device, "vf.Vector.Point.Uniform")?;
        let bind_group_layout = device.bind_group_layout(
            "vf.Vector.Point.BindGroupLayout",
            &layout::uniform_fragment_texture_sampler(wgpu::ShaderStages::VERTEX_FRAGMENT),
        );

        let default_texture = device.tracked_sampled_texture(
            "vf.Vector.Point.DefaultTexture", [1, 1], wgpu::TextureFormat::Rgba8UnormSrgb,
        )?;
        let default_view = default_texture.default_view();
        let default_sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());

        let bind_group = device.bind_buffer_texture(
            "vf.Vector.Point.BindGroup", &bind_group_layout,
            &uniform_buffer, &default_view, &default_sampler,
        );

        let render_pipeline = super::pipelines::create_point_pipeline(
            device,
            &shader,
            &bind_group_layout,
            StripPass::Color {
                target_format,
                sample_count: 1,
            },
        );
        let oit_pipeline = super::pipelines::create_point_pipeline(
            device,
            &shader,
            &bind_group_layout,
            StripPass::Oit,
        );

        let pick_bind_group_layout = device.bind_group_layout(
            "vf.Vector.Point.PickBindGroupLayout",
            &[
                layout::uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                layout::uniform(3, wgpu::ShaderStages::FRAGMENT),
            ],
        );

        let pick_uniform_buffer = device.tracked_uniform_upload("vf.Vector.Point.PickUniform", 16)?;
        let pick_bind_group = device.bind_buffers(
            "vf.Vector.Point.PickBindGroup", &pick_bind_group_layout,
            [(0, &uniform_buffer), (3, &pick_uniform_buffer)],
        );
        let pick_pipeline = super::pipelines::create_point_pipeline(
            device,
            &shader,
            &pick_bind_group_layout,
            StripPass::Pick,
        );

        Ok(Self {
            render_pipeline,
            instance_buffer: None,
            uniform_buffer,
            bind_group,
            bind_group_layout,
            pick_pipeline,
            pick_uniform_buffer,
            pick_bind_group,
            oit_pipeline,
            oit_shader_label: "point_instanced.wgsl",
            instance_capacity: 0,
            debug_flags: DebugFlags::default(),
            texture_atlas: None,
            enable_clip_w_scaling: false,
            depth_range: (0.1, 1000.0),
            shape_mode: get_global_config().0,
            lod_threshold: get_global_config().1,
        })
    }
}
