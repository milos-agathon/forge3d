use crate::core::gpu_types::{descriptor, DeviceSetup as _};
use super::*;

impl DualSourceOITRenderer {
    pub fn create_dual_source_pipeline(
        &mut self,
        device: &wgpu::Device,
        vertex_buffers: &[wgpu::VertexBufferLayout],
        additional_bind_group_layouts: &[&wgpu::BindGroupLayout],
    ) -> Result<(), String> {
        match self.get_operating_mode() {
            DualSourceOITMode::DualSource => self.create_true_dual_source_pipeline(
                device,
                vertex_buffers,
                additional_bind_group_layouts,
            ),
            DualSourceOITMode::WBOITFallback => Ok(()),
            _ => Ok(()),
        }
    }

    fn create_true_dual_source_pipeline(
        &mut self,
        device: &wgpu::Device,
        vertex_buffers: &[wgpu::VertexBufferLayout],
        additional_bind_group_layouts: &[&wgpu::BindGroupLayout],
    ) -> Result<(), String> {
        let mut all_layouts = vec![&self.dual_source_bind_group_layout];
        all_layouts.extend(additional_bind_group_layouts);

        let pipeline_layout = device.pipeline_layout("DualSourceOIT.Pipeline.Layout", &all_layouts);

        self.dual_source_pipeline =
            Some(crate::core::shader_registry::create_render_pipeline_scoped(
                device,
                &wgpu::RenderPipelineDescriptor {
                    label: Some("DualSourceOIT.Pipeline"),
                    layout: Some(&pipeline_layout),
                    vertex: descriptor::vertex_stage(
                        &self.dual_source_shader, "vs_main", vertex_buffers,
                    ),
                    fragment: Some(wgpu::FragmentState {
                        module: &self.dual_source_shader,
                        entry_point: "fs_main",
                        targets: &[
                            Some(descriptor::blended_color_target(
                                wgpu::TextureFormat::Rgba16Float,
                                Self::get_dual_source_color_blend(),
                            )),
                            Some(descriptor::blended_color_target(
                                wgpu::TextureFormat::Rgba16Float,
                                Self::get_dual_source_alpha_blend(),
                            )),
                        ],
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: Some(descriptor::depth_test(
                        wgpu::TextureFormat::Depth32Float, false, wgpu::CompareFunction::LessEqual,
                    )),
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                },
            ));

        Ok(())
    }

    fn get_dual_source_color_blend() -> wgpu::BlendState {
        descriptor::blend_add(wgpu::BlendFactor::One, wgpu::BlendFactor::OneMinusSrc1Alpha)
    }

    fn get_dual_source_alpha_blend() -> wgpu::BlendState {
        descriptor::blend_add(wgpu::BlendFactor::One, wgpu::BlendFactor::One)
    }
}
