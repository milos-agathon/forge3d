//! HDR off-screen rendering and tone mapping
//!
//! Provides high dynamic range rendering to floating-point textures with
//! tone mapping operators for converting HDR to LDR display output.

use crate::core::{error::error_string, gpu_timing::GpuTimingManager};
use crate::core::gpu_types::{DeviceSetup as _, descriptor::labeled_view_descriptor};
use crate::core::gpu_types::{RenderPassExt as _, color_attachment as gpu_color_attachment};
use crate::core::resource_tracker::{tracked_empty_uniform_buffer, TrackedBuffer, TrackedTexture};
use wgpu::{
    BindGroup, CommandEncoder, Device, LoadOp, Queue, RenderPass, TextureFormat, TextureView,
};

// Re-export types from split modules
pub use super::hdr_readback::{
    read_hdr_texture, read_ldr_texture, read_r32_texture, read_r32uint_texture,
};
pub use super::hdr_tonemapping::apply_cpu_tone_mapping;
pub use super::hdr_types::{HdrConfig, ToneMappingOperator, ToneMappingUniforms};

/// HDR off-screen render target
pub struct HdrRenderTarget {
    pub hdr_texture: TrackedTexture,
    pub hdr_view: TextureView,
    pub ldr_texture: TrackedTexture,
    pub ldr_view: TextureView,
    pub depth_texture: TrackedTexture,
    pub depth_view: TextureView,
    pub config: HdrConfig,
    pub tonemap_uniforms: TrackedBuffer,
    pub tonemap_bind_group: BindGroup,
}

impl HdrRenderTarget {
    /// Create new HDR render target
    pub fn new(device: &Device, config: HdrConfig) -> Result<Self, String> {
        use crate::core::gpu_types::layout;
        // Create HDR texture (floating-point)
        let hdr_texture = device.tracked_sampled_readback_target(
            "hdr_color_texture", [config.width, config.height], config.hdr_format,
        ).map_err(error_string)?;

        let hdr_view = hdr_texture.create_view(&labeled_view_descriptor("hdr_color_view"));

        // Create LDR output texture
        let ldr_texture = device.tracked_sampled_readback_target(
            "ldr_color_texture", [config.width, config.height], TextureFormat::Rgba8UnormSrgb,
        ).map_err(error_string)?;

        let ldr_view = ldr_texture.create_view(&labeled_view_descriptor("ldr_color_view"));

        // Create depth texture
        let depth_texture = device.tracked_attachment(
            "hdr_depth_texture", [config.width, config.height], TextureFormat::Depth32Float,
        ).map_err(error_string)?;

        let depth_view = depth_texture.create_view(&labeled_view_descriptor("hdr_depth_view"));

        // Create tone mapping uniforms
        let tonemap_uniforms = tracked_empty_uniform_buffer::<ToneMappingUniforms>(
            device,
            "tonemap_uniforms",
        ).map_err(error_string)?;

        // Create bind group layout and bind group for tone mapping
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap_bind_group_layout"),
            entries: &layout::uniform_fragment_texture_sampler(wgpu::ShaderStages::FRAGMENT),
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let tonemap_bind_group = device.bind_buffer_texture(
            "tonemap_bind_group", &bind_group_layout,
            &tonemap_uniforms, &hdr_view, &sampler,
        );

        Ok(Self {
            hdr_texture,
            hdr_view,
            ldr_texture,
            ldr_view,
            depth_texture,
            depth_view,
            config,
            tonemap_uniforms,
            tonemap_bind_group,
        })
    }

    /// Begin HDR render pass
    pub fn begin_hdr_pass<'a>(&'a self, encoder: &'a mut CommandEncoder) -> RenderPass<'a> {
        use crate::core::gpu_types::depth_attachment;
        encoder.render_pass(
            "hdr_render_pass",
            &[Some(gpu_color_attachment(
                &self.hdr_view,
                LoadOp::Clear(wgpu::Color::BLACK),
            ))],
            Some(depth_attachment(&self.depth_view, LoadOp::Clear(1.0))),
        )
    }

    /// Update tone mapping parameters
    pub fn update_tone_mapping(&self, queue: &Queue, exposure: f32, white_point: f32) {
        let uniforms = ToneMappingUniforms {
            exposure,
            white_point,
            gamma: self.config.gamma,
            operator_index: self.config.tone_mapping.as_index(),
        };

        queue.write_buffer(&self.tonemap_uniforms, 0, bytemuck::cast_slice(&[uniforms]));
    }

    /// Apply tone mapping from HDR to LDR texture
    pub fn apply_tone_mapping(&self, encoder: &mut CommandEncoder) {
        self.apply_tone_mapping_with_timing(encoder, None);
    }

    /// Apply tone mapping with optional GPU timing
    pub fn apply_tone_mapping_with_timing(
        &self,
        encoder: &mut CommandEncoder,
        mut timing_manager: Option<&mut GpuTimingManager>,
    ) {
        let timing_scope = select_value!(let Some(timer) = timing_manager.as_mut() =>
            Some(timer.begin_scope(encoder, "hdr_tonemap")); otherwise None);

        let mut render_pass = encoder.single_color_pass(
            "tone_mapping_pass", &self.ldr_view,
            LoadOp::Clear(wgpu::Color::BLACK),
        );

        // Tonemap draw is not wired yet; keep the pass valid by binding resources.
        render_pass.set_bind_group(0, &self.tonemap_bind_group, &[]);

        // End render pass before ending timing scope
        drop(render_pass);

        // End GPU timing scope
        apply_if!(let (Some(timer), Some(scope_id)) = (timing_manager, timing_scope) =>
            timer.end_scope(encoder, scope_id));
    }

    /// Read HDR data from texture
    pub fn read_hdr_data(&self, device: &Device, queue: &Queue) -> Result<Vec<f32>, String> {
        read_hdr_texture(
            device,
            queue,
            &self.hdr_texture,
            self.config.width,
            self.config.height,
            self.config.hdr_format,
        )
    }

    /// Read LDR data from tone-mapped texture
    pub fn read_ldr_data(&self, device: &Device, queue: &Queue) -> Result<Vec<u8>, String> {
        read_ldr_texture(
            device,
            queue,
            &self.ldr_texture,
            self.config.width,
            self.config.height,
        )
    }

    /// Resize the HDR render target
    pub fn resize(&mut self, device: &Device, width: u32, height: u32) -> Result<(), String> {
        assign_fields!(self.config; locals => width, height);

        // Recreate textures with new size
        *self = Self::new(device, self.config.clone())?;

        Ok(())
    }
}
