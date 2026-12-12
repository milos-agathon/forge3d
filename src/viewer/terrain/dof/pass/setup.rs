use crate::core::gpu_types::DeviceSetup as _;
use crate::viewer::terrain::post_process::{
    create_effect_target, create_fullscreen_pass, FullscreenPassLabels,
};
use std::sync::Arc;

use super::DofPass;
use crate::core::resource_tracker::tracked_updatable_uniform_buffer;
use crate::viewer::terrain::dof::{shader::DOF_SHADER, DofUniforms};
use wgpu::{Device, TextureFormat};

impl DofPass {
    pub fn new(device: Arc<Device>, surface_format: TextureFormat) -> anyhow::Result<Self> {
        use crate::core::gpu_types::layout;
        let bind_group_layout = layout::for_stage!(
            device, "dof.bind_group_layout", wgpu::ShaderStages::FRAGMENT;
            0 => filterable_texture_2d,
            1 => depth_texture(wgpu::TextureViewDimension::D2),
            2 => filtering_sampler,
            3 => uniform,
        );

        let (pipeline, sampler) = create_fullscreen_pass(
            &device,
            &bind_group_layout,
            FullscreenPassLabels {
                layout: "dof.pipeline_layout",
                shader: "dof.shader",
                pipeline: "dof.pipeline",
                sampler: "dof.color_sampler",
            },
            DOF_SHADER,
            "fs_main",
            surface_format,
        );

        let make_uniform_buffer = |label, direction| {
            let uniforms = DofUniforms {
                screen_dims: [1.0, 1.0, 1.0, 1.0],
                dof_params: [500.0, 5.6, 50.0, 16.0],
                dof_params2: [1.0, 10000.0, direction, 8.0],
                camera_params: [24.0, 500.0, 0.0, 0.0],
            };
            tracked_updatable_uniform_buffer(&device, label, bytemuck::bytes_of(&uniforms))
        };
        let uniform_buffer_h = make_uniform_buffer("dof.uniforms_h", 0.0)?;
        let uniform_buffer_v = make_uniform_buffer("dof.uniforms_v", 1.0)?;

        Ok(Self {
            device,
            pipeline,
            bind_group_layout,
            sampler,
            uniform_buffer_h,
            uniform_buffer_v,
            input_texture: None,
            input_view: None,
            intermediate_texture: None,
            intermediate_view: None,
            current_size: (0, 0),
        })
    }

    pub(super) fn ensure_textures(
        &mut self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> anyhow::Result<()> {
        if self.current_size != (width, height) || self.input_texture.is_none() {
            let (texture, view) =
                create_effect_target(&self.device, "dof.input", (width, height), format)?;
            self.input_view = Some(view);
            self.input_texture = Some(texture);

            let (texture, view) =
                create_effect_target(&self.device, "dof.intermediate", (width, height), format)?;
            self.intermediate_view = Some(view);
            self.intermediate_texture = Some(texture);
            self.current_size = (width, height);
        }
        Ok(())
    }

    pub fn get_input_view(
        &mut self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> anyhow::Result<&wgpu::TextureView> {
        self.ensure_textures(width, height, format)?;
        Ok(self.input_view.as_ref().unwrap())
    }
}
