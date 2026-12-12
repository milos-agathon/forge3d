use crate::core::gpu_types::{DeviceSetup as _, layout};
use wgpu::{BindGroupLayout, ComputePipeline, Device, ShaderModule, TextureFormat};

/// Binding contract shared by the heightfield AO and sun-visibility compute shaders.
pub(crate) fn bind_group_layout(device: &Device, label: &str) -> BindGroupLayout {
    device.bind_group_layout(label, &[
        layout::compute::uniform(0),
        layout::compute::unfilterable_texture_2d(1),
        layout::nonfiltering_sampler(2, wgpu::ShaderStages::COMPUTE),
        layout::compute::write_only_texture_2d(3, TextureFormat::R32Float),
    ])
}

pub(crate) fn pipeline(
    device: &Device,
    bindings: &BindGroupLayout,
    shader: &ShaderModule,
    layout_label: &str,
    pipeline_label: &str,
) -> ComputePipeline {
    let layout = device.pipeline_layout(layout_label, &[bindings]);
    crate::core::shader_registry::create_compute_pipeline_scoped(
        device,
        &crate::core::gpu_types::descriptor::compute_main(pipeline_label, Some(&layout), shader),
    )
}

pub(crate) fn bind_group(
    device: &Device,
    label: &str,
    layout: &BindGroupLayout,
    uniforms: &wgpu::Buffer,
    heightmap: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    output: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.bind_buffer_texture_pair(label, layout, uniforms, heightmap, sampler, output)
}

pub(crate) fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    observed_shader: Option<&str>,
    pipeline: &ComputePipeline,
    group: &wgpu::BindGroup,
    (width, height): (u32, u32),
) {
    let mut pass =
        encoder.begin_compute_pass(&crate::core::gpu_types::descriptor::compute_pass(label));
    apply_if!(let Some(shader) = observed_shader =>
        crate::core::shader_registry::record_shader_use(shader));
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups((width + 7) / 8, (height + 7) / 8, 1);
}
