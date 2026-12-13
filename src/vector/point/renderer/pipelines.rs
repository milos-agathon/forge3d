use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::vector::line_pipeline::StripPass;

pub(super) const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x2,
    1 => Float32,
    2 => Float32x4,
    3 => Float32,
    4 => Float32x2
];

pub(super) fn create_shader(device: &wgpu::Device) -> wgpu::ShaderModule {
    device.registered_shader(
        "point_instanced.wgsl", include_str!("../../../shaders/point_instanced.wgsl"),
    )
}

pub(super) fn instance_layout() -> wgpu::VertexBufferLayout<'static> {
    crate::core::gpu_types::descriptor::instance_layout::<PointInstance>(&INSTANCE_ATTRIBUTES)
}

pub(super) fn create_point_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    bind_group_layout: &wgpu::BindGroupLayout,
    pass: StripPass,
) -> wgpu::RenderPipeline {
    let (layout_label, pipeline_label) = match pass {
        StripPass::Color { .. } => ("vf.Vector.Point.PipelineLayout", "vf.Vector.Point.Pipeline"),
        StripPass::Oit => (
            "vf.Vector.Point.OITPipelineLayout",
            "vf.Vector.Point.OITPipeline",
        ),
        StripPass::Pick => (
            "vf.Vector.Point.PickPipelineLayout",
            "vf.Vector.Point.PickPipeline",
        ),
    };
    let layout = device.pipeline_layout(layout_label, &[bind_group_layout]);
    pass.create(device, shader, &layout, pipeline_label, instance_layout())
}
