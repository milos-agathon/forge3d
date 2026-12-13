use crate::core::gpu_types::{DeviceSetup as _, draw_fullscreen, RenderPassExt as _};
use std::sync::Arc;

/// Conservative regular-Z coverage union for motion-blurred snapshots.
///
/// Each jittered sample contributes its depth with a `Less` test into one
/// texture cleared to 1.0. A pixel is therefore clear only when every sample
/// was clear, which is the mask a sharp post-resolve celestial sky requires.
pub(super) struct MotionBlurDepthAccumulator {
    device: Arc<wgpu::Device>,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
}

impl MotionBlurDepthAccumulator {
    pub(super) fn new(device: Arc<wgpu::Device>) -> Self {
        use crate::core::gpu_types::{descriptor, layout};
        let layout = device.bind_group_layout("motion_blur.depth_union.bgl", &[layout::depth_texture(
            0,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::TextureViewDimension::D2,
        )]);
        let shader = device.registered_shader("motion_blur.depth_union.shader", DEPTH_UNION_SHADER);
        let pipeline_layout = device.pipeline_layout("motion_blur.depth_union.pl", &[&layout]);
        let pipeline = crate::core::shader_registry::create_render_pipeline_scoped(
            &device,
            &wgpu::RenderPipelineDescriptor {
                label: Some("motion_blur.depth_union.pipeline"),
                layout: Some(&pipeline_layout),
                vertex: descriptor::vertex_stage(&shader, "vs_union", &[]),
                fragment: Some(descriptor::fragment_stage(&shader, "fs_union", &[])),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(descriptor::depth_test(
                    wgpu::TextureFormat::Depth32Float, true, wgpu::CompareFunction::Less,
                )),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
            },
        );
        Self {
            device,
            layout,
            pipeline,
        }
    }

    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        sample_depth: &wgpu::TextureView,
        union_depth: &wgpu::TextureView,
    ) {
        let bind_group = self.device.bind_group(
            "motion_blur.depth_union.bg", &self.layout,
            &[crate::core::gpu_types::binding::texture(0, sample_depth)],
        );
        let mut pass = encoder.depth_pass(
            "motion_blur.depth_union.pass", union_depth,
            wgpu::LoadOp::Load,
        );
        draw_fullscreen(&mut pass, &self.pipeline, &bind_group);
    }
}

const DEPTH_UNION_SHADER: &str = r#"
@group(0) @binding(0) var sample_depth: texture_depth_2d;

@vertex
fn vs_union(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vertex_index << 1u) & 2u);
    let y = f32(vertex_index & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_union(@builtin(position) position: vec4<f32>) -> @builtin(frag_depth) f32 {
    let dimensions = textureDimensions(sample_depth);
    let coordinate = clamp(vec2<i32>(position.xy), vec2<i32>(0), vec2<i32>(dimensions) - 1);
    return textureLoad(sample_depth, coordinate, 0);
}
"#;

#[cfg(test)]
mod tests;
