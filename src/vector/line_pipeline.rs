// src/vector/line_pipeline.rs
// GPU pipeline creation for anti-aliased line rendering
// RELEVANT FILES: shaders/line_aa.wgsl

use crate::core::{gpu_types::DeviceSetup as _, error::RenderError, resource_tracker::TrackedBuffer};
use super::line_types::LineInstance;

// ─────────────────────────────────────────────────────────────────────────────
// Bind group helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Create uniform bind group layout
pub fn create_uniform_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    use crate::core::gpu_types::layout;
    device.bind_group_layout(
        "vf.Vector.Line.BindGroupLayout", &[layout::uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT)],
    )
}

/// Create uniform bind group
pub fn create_uniform_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.bind_buffers("vf.Vector.Line.BindGroup", layout, [(0, uniform_buffer)])
}

/// Create pipeline layout
pub fn create_pipeline_layout(
    device: &wgpu::Device,
    bind_group_layout: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    device.pipeline_layout("vf.Vector.Line.PipelineLayout", &[bind_group_layout])
}

/// Create pick bind group layout (H5)
pub fn create_pick_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    use crate::core::gpu_types::layout;
    device.bind_group_layout("vf.Vector.Line.PickBindGroupLayout", &[
        layout::uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
        layout::uniform(3, wgpu::ShaderStages::FRAGMENT),
    ])
}

/// Create pick uniform buffer (H5)
pub fn create_pick_uniform_buffer(device: &wgpu::Device) -> Result<TrackedBuffer, RenderError> {
    device.tracked_uniform_upload("vf.Vector.Line.PickUniform", 16)
}

/// Create pick bind group (H5)
pub fn create_pick_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    pick_uniform_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.bind_buffers(
        "vf.Vector.Line.PickBindGroup", layout,
        [(0, uniform_buffer), (3, pick_uniform_buffer)],
    )
}

// ─────────────────────────────────────────────────────────────────────────────
// Vertex buffer layout
// ─────────────────────────────────────────────────────────────────────────────

/// Vertex buffer layout for line instances
pub fn line_instance_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        0 => Float32x2, // start_pos
        1 => Float32x2, // end_pos
        2 => Float32, // width
        3 => Float32x4, // color
        4 => Float32 // miter_limit (+ padding)
    ];
    crate::core::gpu_types::descriptor::instance_layout::<LineInstance>(&ATTRIBUTES)
}

pub(super) fn create_line_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    pass: StripPass,
) -> wgpu::RenderPipeline {
    let label = match pass {
        StripPass::Color { .. } => "vf.Vector.Line.Pipeline",
        StripPass::Pick => "vf.Vector.Line.PickPipeline",
        StripPass::Oit => "vf.Vector.Line.OITPipeline",
    };
    pass.create(device, shader, layout, label, line_instance_layout())
}

/// The color, object-ID and transparency variants of the instanced vector strip.
pub(super) enum StripPass {
    Color {
        target_format: wgpu::TextureFormat,
        sample_count: u32,
    },
    Pick,
    Oit,
}

impl StripPass {
    pub(super) fn create(
        self,
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        layout: &wgpu::PipelineLayout,
        label: &str,
        instance: wgpu::VertexBufferLayout<'_>,
    ) -> wgpu::RenderPipeline {
        use crate::core::gpu_types::descriptor;

        let (entry, targets, count, depth_stencil, sample_count) = match self {
            Self::Color {
                target_format,
                sample_count,
            } => (
                "fs_main",
                [
                    Some(descriptor::blended_color_target(
                        target_format,
                        wgpu::BlendState::ALPHA_BLENDING,
                    )),
                    None,
                ],
                1,
                None,
                sample_count,
            ),
            Self::Pick => (
                "fs_pick",
                [Some(wgpu::TextureFormat::R32Uint.into()), None],
                1,
                None,
                1,
            ),
            Self::Oit => (
                "fs_oit",
                super::oit::get_mrt_color_targets(),
                2,
                Some(descriptor::depth_test(
                    wgpu::TextureFormat::Depth32Float, true, wgpu::CompareFunction::Always,
                )),
                1,
            ),
        };
        crate::core::shader_registry::create_render_pipeline_scoped(
            device,
            &wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: descriptor::vertex_stage(shader, "vs_main", &[instance]),
                fragment: Some(descriptor::fragment_stage(shader, entry, &targets[..count])),
                primitive: strip_primitive_state(),
                depth_stencil,
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    ..Default::default()
                },
                multiview: None,
            },
        )
    }
}

pub(super) fn strip_primitive_state() -> wgpu::PrimitiveState {
    wgpu::PrimitiveState {
        topology: wgpu::PrimitiveTopology::TriangleStrip,
        ..Default::default()
    }
}
