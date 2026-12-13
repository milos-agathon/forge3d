// src/viewer/terrain/motion_blur.rs
// Motion blur via temporal accumulation across shutter interval

use crate::core::gpu_types::{DeviceSetup as _, RenderPassExt as _, draw_fullscreen};
use crate::core::resource_tracker::{tracked_updatable_uniform_buffer, TrackedBuffer};
use crate::viewer::terrain::post_process::{
    color_effect_layout, create_fullscreen_pass, FullscreenPassLabels,
};
use std::sync::Arc;
use wgpu::{Device, TextureFormat};

/// Motion blur accumulation uniforms for the resolve shader
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MotionBlurUniforms {
    /// Screen dimensions: width, height, 1/width, 1/height
    pub screen_dims: [f32; 4],
    /// Sample count for normalization
    pub sample_count: [f32; 4],
}

/// Motion blur accumulator for temporal frame blending
pub struct MotionBlurAccumulator {
    device: Arc<wgpu::Device>,
    resolve_pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_buffer: TrackedBuffer,
}

impl MotionBlurAccumulator {
    pub fn new(device: Arc<Device>, surface_format: TextureFormat) -> anyhow::Result<Self> {
        let bind_group_layout = color_effect_layout(&device, "motion_blur.bind_group_layout");

        let (resolve_pipeline, sampler) = create_fullscreen_pass(
            &device,
            &bind_group_layout,
            FullscreenPassLabels {
                layout: "motion_blur.pipeline_layout",
                shader: "motion_blur.shader",
                pipeline: "motion_blur.resolve_pipeline",
                sampler: "motion_blur.sampler",
            },
            MOTION_BLUR_SHADER,
            "fs_resolve",
            surface_format,
        );

        let uniform_buffer = tracked_updatable_uniform_buffer(
            &device,
            "motion_blur.uniforms",
            bytemuck::cast_slice(&[MotionBlurUniforms {
                screen_dims: [1.0, 1.0, 1.0, 1.0],
                sample_count: [1.0, 0.0, 0.0, 0.0],
            }]),
        )?;

        Ok(Self {
            device,
            resolve_pipeline,
            bind_group_layout,
            sampler,
            uniform_buffer,
        })
    }

    /// Resolve the accumulated buffer to the final output
    pub fn resolve(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        accum_view: &wgpu::TextureView,
        output_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        sample_count: u32,
    ) {
        use crate::core::gpu_types::{color_attachment, binding};
        let uniforms = MotionBlurUniforms {
            screen_dims: [
                width as f32,
                height as f32,
                1.0 / width as f32,
                1.0 / height as f32,
            ],
            sample_count: [sample_count as f32, 0.0, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::cast_slice(&[uniforms]));

        let bind_group = binding::group!(
            self.device, "motion_blur.resolve_bind_group", &self.bind_group_layout;
            texture 0 => accum_view,
            sampler 1 => &self.sampler,
            buffer 2 => self.uniform_buffer,
        );

        let mut pass = encoder.color_pass("motion_blur.resolve_pass", &[Some(color_attachment(
            output_view,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
        ))]);

        draw_fullscreen(&mut pass, &self.resolve_pipeline, &bind_group);
    }
}

/// Shader for motion blur resolve (divide accumulated color by sample count)
const MOTION_BLUR_SHADER: &str = r#"
struct Uniforms {
    screen_dims: vec4<f32>,
    sample_count: vec4<f32>,
}

@group(0) @binding(0) var accum_tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> u: Uniforms;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var out: VertexOutput;
    let x = f32((vertex_index << 1u) & 2u);
    let y = f32(vertex_index & 2u);
    out.position = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, 1.0 - y);
    return out;
}

@fragment
fn fs_resolve(in: VertexOutput) -> @location(0) vec4<f32> {
    let accum = textureSample(accum_tex, samp, in.uv);
    let sample_count = u.sample_count.x;
    
    // Divide accumulated color by sample count
    let color = accum.rgb / max(sample_count, 1.0);
    
    return vec4<f32>(color, 1.0);
}
"#;
