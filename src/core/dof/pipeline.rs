//! DOF pipeline creation and bind group layout.

use crate::core::gpu_types::DeviceSetup as _;
use wgpu::{
    BindGroupLayout, ComputePipeline, Device, TextureFormat,
};

/// Create the DOF bind group layout.
pub fn create_bind_group_layout(device: &Device) -> BindGroupLayout {
    use crate::core::gpu_types::layout;
    device.bind_group_layout("dof_bind_group_layout", &[
        // Uniforms
        layout::compute::uniform(0),
        // Color texture
        layout::filterable_texture_2d(1, wgpu::ShaderStages::COMPUTE),
        // Depth texture
        layout::depth_texture(2, wgpu::ShaderStages::COMPUTE, wgpu::TextureViewDimension::D2),
        // Sampler
        layout::filtering_sampler(3, wgpu::ShaderStages::COMPUTE),
        // Output storage texture
        layout::compute::write_only_texture_2d(4, TextureFormat::Rgba16Float),
    ])
}

/// Create all DOF compute pipelines.
///
/// Returns (gather_pipeline, separable_h_pipeline, separable_v_pipeline).
pub fn create_pipelines(device: &Device) -> (ComputePipeline, ComputePipeline, ComputePipeline) {
    let shader = device.registered_shader("dof_compute_shader", include_str!("../../shaders/dof.wgsl"));

    let bind_group_layout = create_bind_group_layout(device);

    let pipeline_layout = device.pipeline_layout("dof_pipeline_layout", &[&bind_group_layout]);

    repeat_calls! {
        bind [function crate::core::shader_registry::create_compute_pipeline_for_entry;
            before (device)
        ];
        gather_pipeline => ("dof_gather_pipeline", Some(&pipeline_layout), &shader, "cs_dof"),
        separable_h_pipeline => (
            "dof_separable_h_pipeline",
            Some(&pipeline_layout),
            &shader,
            "cs_dof_separable_h",
        ),
        separable_v_pipeline => (
            "dof_separable_v_pipeline",
            Some(&pipeline_layout),
            &shader,
            "cs_dof_separable_v",
        ),
    };

    (gather_pipeline, separable_h_pipeline, separable_v_pipeline)
}
