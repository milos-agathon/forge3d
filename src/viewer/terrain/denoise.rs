// src/viewer/terrain/denoise.rs

use crate::core::gpu_types::DeviceSetup as _;
use crate::core::resource_tracker::{tracked_create_texture, TrackedTexture};
use std::sync::Arc;
use wgpu::TextureView;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct DenoiseUniforms {
    width: f32,
    height: f32,
    step_width: f32,
    sigma_color: f32,
    sigma_normal: f32,
    sigma_depth: f32,
    padding: [f32; 2],
}

#[expect(dead_code, reason = "The shader inventory still tracks this standalone pass while viewer denoising is disabled.")]
pub struct DenoisePass {
    device: Arc<wgpu::Device>,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,

    // Ping-pong textures
    pub texture_a: Option<TrackedTexture>,
    pub view_a: Option<wgpu::TextureView>,
    pub texture_b: Option<TrackedTexture>,
    pub view_b: Option<wgpu::TextureView>,

    width: u32,
    height: u32,
}

#[expect(dead_code, reason = "The shader inventory still tracks this standalone pass while viewer denoising is disabled.")]
impl DenoisePass {
    pub fn new(device: Arc<wgpu::Device>) -> Self {
        use crate::core::gpu_types::{descriptor, layout};
        let shader = device.registered_shader(
            "denoise_shader", include_str!("../../shaders/denoise_atrous.wgsl"),
        );

        let bind_group_layout = device.bind_group_layout("denoise_bgl", &[
            // Input texture
            layout::compute::unfilterable_texture_2d(0),
            // Output storage
            layout::compute::write_only_texture_2d(1, wgpu::TextureFormat::Rgba16Float),
            // Depth texture
            layout::depth_texture_2d(2, wgpu::ShaderStages::COMPUTE),
            // Uniforms
            layout::compute::uniform(3),
        ]);

        let pipeline_layout = device.pipeline_layout("denoise_pipeline_layout", &[&bind_group_layout]);

        let pipeline = crate::core::shader_registry::create_compute_pipeline_scoped(
            &device,
            &descriptor::compute_main("denoise_pipeline", Some(&pipeline_layout), &shader),
        );

        record_fields! { Self;
            (fields
                device,
                bind_group_layout,
                pipeline,
            )
            (value None; texture_a, view_a, texture_b, view_b)
            (value 0; width, height)
        }
    }

    pub fn ensure_resources(&mut self, width: u32, height: u32) -> anyhow::Result<()> {
        use crate::core::gpu_types::texture_2d_descriptor;
        return_if!(self.width == width && self.height == height && self.texture_a.is_some() => Ok(()));

        assign_fields!(self; locals => width, height);

        let desc = texture_2d_descriptor(
            "denoise_pingpong",
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
        );

        let tex_a = tracked_create_texture(&self.device, &desc)?;
        let tex_b = tracked_create_texture(&self.device, &desc)?;

        self.view_a = Some(tex_a.default_view());
        self.view_b = Some(tex_b.default_view());

        self.texture_a = Some(tex_a);
        self.texture_b = Some(tex_b);
        Ok(())
    }

    pub fn get_input_view(&mut self, width: u32, height: u32) -> anyhow::Result<&TextureView> {
        self.ensure_resources(width, height)?;
        Ok(self.view_a.as_ref().unwrap())
    }

    pub fn apply(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        iterations: u32,
        sigma_color: f32,
    ) -> anyhow::Result<()> {
        use crate::core::gpu_types::{descriptor, binding};
        return_if!(iterations == 0 => Ok(()));

        bind_fields!(self; width, height);
        return_if!(width == 0 => Ok(()));

        // Pass 0: Input (view_a) -> B
        let mut source = self.view_a.as_ref().unwrap();
        let mut dest_storage = self.view_b.as_ref().unwrap();

        for i in 0..iterations {
            let step_width = 1.0 * (1 << i) as f32;

            let uniforms = DenoiseUniforms {
                width: width as f32,
                height: height as f32,
                step_width,
                sigma_color,
                sigma_normal: 0.1,
                sigma_depth: 0.1,
                padding: [0.0; 2],
            };

            let temp_buffer = self.device.tracked_uniform("temp_denoise_uniform", &[uniforms])?;

            let bind_group = self.device.bind_group("denoise_bg", &self.bind_group_layout, &[
                binding::texture(0, source),
                binding::texture(1, dest_storage),
                binding::texture(2, depth_view),
                binding::resource(3, temp_buffer.as_entire_binding()),
            ]);

            let mut cpass = encoder.begin_compute_pass(&descriptor::compute_pass("denoise_pass"));
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            cpass.dispatch_workgroups((width + 7) / 8, (height + 7) / 8, 1);
            drop(cpass);

            // Setup for next pass
            if i % 2 == 0 {
                // Wrote to B. Next read B, write A.
                source = self.view_b.as_ref().unwrap();
                dest_storage = self.view_a.as_ref().unwrap();
            } else {
                // Wrote to A. Next read A, write B.
                source = self.view_a.as_ref().unwrap();
                dest_storage = self.view_b.as_ref().unwrap();
            }
        }
        Ok(())
    }

    // Helper to get the result view to blit from
    pub fn get_last_result_view(&self, iterations: u32) -> Option<&wgpu::TextureView> {
        return_if!(iterations == 0 => None);
        if !iterations.is_multiple_of(2) {
            // Odd: Last write was to B
            self.view_b.as_ref()
        } else {
            // Even: Last write was to A
            self.view_a.as_ref()
        }
    }
}
