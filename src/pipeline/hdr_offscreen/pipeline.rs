use crate::core::{error::error_string, gpu_types::descriptor::labeled_view_descriptor};
use crate::core::gpu_types::{DeviceSetup as _, texture_usage, labeled_encoder};
use super::types::*;
use crate::core::gpu_timing::GpuTimingManager;
use crate::core::gpu_types::{
    draw_fullscreen, binding, RenderPassExt as _, color_attachment as gpu_color_attachment,
};
use crate::core::resource_tracker::{
    tracked_empty_uniform_buffer, tracked_single_level_texture, tracked_create_texture,
    TrackedBuffer, TrackedTexture,
};
use wgpu::{
    BindGroup, BlendState, CommandEncoder, Device,
    Extent3d, FilterMode, LoadOp, Operations, Queue, RenderPass, RenderPassColorAttachment,
    RenderPipeline, Sampler, SamplerDescriptor, ShaderStages, StoreOp, TextureDimension,
    TextureFormat, TextureView, TextureViewDimension,
};

/// HDR off-screen rendering pipeline
pub struct HdrOffscreenPipeline {
    pub hdr_texture: TrackedTexture,
    pub hdr_view: TextureView,
    pub msaa_texture: Option<TrackedTexture>,
    pub msaa_view: Option<TextureView>,
    pub ldr_texture: TrackedTexture,
    pub ldr_view: TextureView,
    pub depth_texture: TrackedTexture,
    pub depth_view: TextureView,
    pub config: HdrOffscreenConfig,
    pub sample_count: u32,
    pub tonemap_uniforms: TrackedBuffer,
    pub tonemap_bind_group: BindGroup,
    pub tonemap_pipeline: RenderPipeline,
    pub default_lut_texture: TrackedTexture,
    pub default_lut_view: TextureView,
    pub lut_sampler: Sampler,
}

impl HdrOffscreenPipeline {
    /// Create new HDR off-screen pipeline
    pub fn new(device: &Device, mut config: HdrOffscreenConfig) -> Result<Self, String> {
        use crate::core::gpu_types::{descriptor, layout, extent_2d};
        let sample_count = match config.sample_count {
            0 | 1 => 1,
            2 | 4 | 8 => config.sample_count,
            other => {
                return Err(format!("Unsupported MSAA sample count: {other} (allowed: 1, 2, 4, 8)"));
            }
        };
        config.sample_count = sample_count;

        // Create resolved HDR texture (always single-sample)
        let hdr_texture = device.tracked_sampled_readback_target(
            "hdr_offscreen_texture", [config.width, config.height], config.hdr_format,
        ).map_err(error_string)?;

        let hdr_view = hdr_texture.create_view(&labeled_view_descriptor("hdr_offscreen_view"));

        // Optional multisampled color target when MSAA is requested
        let (msaa_texture, msaa_view) = if sample_count > 1 {
            let texture = tracked_create_texture(
                device,
                &crate::core::gpu_types::descriptor::render_attachment(
                    "hdr_offscreen_msaa_color", extent_2d(config.width, config.height),
                    sample_count, config.hdr_format,
                ),
            ).map_err(error_string)?;
            let view = texture.create_view(&labeled_view_descriptor("hdr_offscreen_msaa_view"));
            (Some(texture), Some(view))
        } else {
            (None, None)
        };

        // Create LDR output texture (sRGB8 output buffer suitable for readback)
        let ldr_texture = device.tracked_sampled_readback_target(
            "ldr_offscreen_texture", [config.width, config.height], config.ldr_format,
        ).map_err(error_string)?;

        let ldr_view = ldr_texture.create_view(&labeled_view_descriptor("ldr_offscreen_view"));

        // Create depth texture matching the MSAA sample count
        let depth_texture = tracked_create_texture(
            device,
            &crate::core::gpu_types::descriptor::render_attachment(
                "hdr_offscreen_depth", extent_2d(config.width, config.height),
                sample_count.max(1), TextureFormat::Depth32Float,
            ),
        ).map_err(error_string)?;

        let depth_view = depth_texture.create_view(&labeled_view_descriptor(
            "hdr_offscreen_depth_view",
        ));

        // Create tone mapping uniforms
        let tonemap_uniforms = tracked_empty_uniform_buffer::<ToneMappingUniforms>(
            device,
            "tonemap_uniforms",
        ).map_err(error_string)?;

        // Create tonemap pipeline
        let tonemap_shader_source = crate::shader_sources::hdr_tonemap();
        let tonemap_shader = device.registered_shader(
            "hdr_offscreen.tonemap_shader", &tonemap_shader_source,
        );

        // Create bind group layout
        let bind_group_layout = device.bind_group_layout("tonemap_bind_group_layout", &[
            layout::filterable_texture_2d(0, ShaderStages::FRAGMENT),
            layout::filtering_sampler(1, ShaderStages::FRAGMENT),
            layout::uniform(2, ShaderStages::FRAGMENT),
            layout::filterable_texture(3, ShaderStages::FRAGMENT, TextureViewDimension::D3),
            layout::filtering_sampler(4, ShaderStages::FRAGMENT),
        ]);

        let pipeline_layout = device.pipeline_layout("tonemap_pipeline_layout", &[&bind_group_layout]);

        let tonemap_pipeline = descriptor::fullscreen_main(
            device, "tonemap_pipeline",
            &pipeline_layout, &tonemap_shader,
            descriptor::blended_color_target(config.ldr_format, BlendState::REPLACE),
        );

        // Create sampler for HDR texture
        let sampler = device.create_sampler(&SamplerDescriptor {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });

        let default_lut_texture = tracked_single_level_texture(
            device, "hdr_offscreen_default_lut",
            record_fields!(Extent3d; (value 2; width, height, depth_or_array_layers)), TextureDimension::D3,
            TextureFormat::Rgba8Unorm, texture_usage::SAMPLED_UPLOAD,
        )
        .map_err(|e| e.to_string())?;
        let default_lut_view = default_lut_texture.default_view();
        let lut_sampler = device.linear_sampler("hdr_offscreen_lut_sampler", wgpu::FilterMode::Linear);

        // Create bind group for tone mapping
        let tonemap_bind_group = device.bind_group("tonemap_bind_group", &bind_group_layout, &[
            binding::texture(0, &hdr_view),
            binding::sampler(1, &sampler),
            binding::resource(2, tonemap_uniforms.as_entire_binding()),
            binding::texture(3, &default_lut_view),
            binding::sampler(4, &lut_sampler),
        ]);

        Ok(Self {
            hdr_texture,
            hdr_view,
            msaa_texture,
            msaa_view,
            ldr_texture,
            ldr_view,
            depth_texture,
            depth_view,
            config,
            sample_count,
            tonemap_uniforms,
            tonemap_bind_group,
            tonemap_pipeline,
            default_lut_texture,
            default_lut_view,
            lut_sampler,
        })
    }

    /// Begin HDR render pass - renders to off-screen HDR texture
    pub fn begin_hdr_pass<'a>(&'a self, encoder: &'a mut CommandEncoder) -> RenderPass<'a> {
        use crate::core::gpu_types::depth_attachment;
        let color_attachment = if let Some(msaa_view) = &self.msaa_view {
            RenderPassColorAttachment {
                view: msaa_view,
                resolve_target: Some(&self.hdr_view),
                ops: Operations {
                    load: LoadOp::Clear(wgpu::Color::BLACK),
                    store: StoreOp::Store,
                },
            }
        } else {
            gpu_color_attachment(
                &self.hdr_view,
                LoadOp::Clear(wgpu::Color::BLACK),
            )
        };

        encoder.render_pass(
            "hdr_offscreen_pass",
            &[Some(color_attachment)],
            Some(depth_attachment(&self.depth_view, LoadOp::Clear(1.0))),
        )
    }

    /// Update tone mapping parameters
    pub fn update_tone_mapping(&self, queue: &Queue) {
        let uniforms = ToneMappingUniforms {
            exposure: self.config.exposure,
            white_point: self.config.white_point,
            gamma: self.config.gamma,
            operator_index: self.config.tone_mapping as u32,
        };

        queue.write_buffer(&self.tonemap_uniforms, 0, bytemuck::cast_slice(&[uniforms]));
    }

    /// Apply tone mapping from HDR to LDR texture - post-process fullscreen pass
    pub fn apply_tone_mapping(&self, encoder: &mut CommandEncoder) {
        self.apply_tone_mapping_with_timing(encoder, None);
    }

    /// Apply tone mapping with optional GPU timing
    pub fn apply_tone_mapping_with_timing(
        &self,
        encoder: &mut CommandEncoder,
        mut timing_manager: Option<&mut GpuTimingManager>,
    ) {
        let timing_scope = select_value!(let Some(timer) = timing_manager.as_deref_mut() =>
            Some(timer.begin_scope(encoder, "hdr_offscreen_tonemap")); otherwise None);

        let mut render_pass = encoder.single_color_pass(
            "tone_mapping_pass", &self.ldr_view,
            LoadOp::Clear(wgpu::Color::BLACK),
        );

        // Fullscreen pass binding hdr texture + sampler to tonemap shader
        draw_fullscreen(&mut render_pass, &self.tonemap_pipeline, &self.tonemap_bind_group); // Full-screen triangle

        // End render pass before ending timing scope
        drop(render_pass);

        // End GPU timing scope
        if let Some(scope_id) = timing_scope {
            apply_if!(let Some(timer) = timing_manager.as_deref_mut() =>
                timer.end_scope(encoder, scope_id));
        }
    }

    /// Get estimated VRAM usage in bytes
    pub fn get_vram_usage(&self) -> u64 {
        let pixel_count = (self.config.width * self.config.height) as u64;
        let hdr_bytes_per_pixel = match self.config.hdr_format {
            TextureFormat::Rgba16Float => 8,  // 4 channels * 2 bytes
            TextureFormat::Rgba32Float => 16, // 4 channels * 4 bytes
            _ => 8,                           // Default to 16-bit
        };

        let resolved_hdr = pixel_count * hdr_bytes_per_pixel;
        let msaa_extra = select_value!(self.sample_count > 1 =>
            resolved_hdr * self.sample_count as u64; otherwise 0);
        let ldr_size = pixel_count * 4; // RGBA8
        let depth_size = pixel_count * 4 * self.sample_count.max(1) as u64; // Depth32Float

        resolved_hdr + msaa_extra + ldr_size + depth_size
    }

    /// Resolve to sRGB8 output buffer suitable for readback
    pub fn read_ldr_data(&self, device: &Device, queue: &Queue) -> Result<Vec<u8>, String> {
        use crate::core::gpu_types::{descriptor, extent_2d};
        let bpp = 4; // RGBA8
        let unpadded_bytes_per_row = self.config.width * bpp;
        let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row =
            ((unpadded_bytes_per_row + alignment - 1) / alignment) * alignment;

        let buffer_size = padded_bytes_per_row * self.config.height;

        let staging_buffer =
            device.tracked_readback("ldr_staging_buffer", buffer_size as u64).map_err(error_string)?;

        let mut encoder = labeled_encoder(device, "ldr_copy_encoder");

        encoder.copy_texture_to_buffer(
            self.ldr_texture.as_image_copy(),
            descriptor::image_copy_buffer(
                &staging_buffer, padded_bytes_per_row, self.config.height,
            ),
            extent_2d(self.config.width, self.config.height),
        );

        queue.submit(Some(encoder.finish()));
        crate::core::gpu::wait_for_device_idle(&device);

        // Map and read the buffer
        let buffer_slice = staging_buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap();
        });
        crate::core::gpu::wait_for_device_idle(&device);
        receiver
            .recv()
            .unwrap()
            .map_err(|e| format!("Buffer mapping failed: {:?}", e))?;

        let data = buffer_slice.get_mapped_range();

        // Copy LDR data (remove padding)
        let mut ldr_data =
            Vec::with_capacity((self.config.width * self.config.height * 4) as usize);

        for y in 0..self.config.height {
            let row_offset = (y * padded_bytes_per_row) as usize;
            let row_data = &data[row_offset..row_offset + unpadded_bytes_per_row as usize];
            ldr_data.extend_from_slice(row_data);
        }

        drop(data);
        staging_buffer.unmap();

        Ok(ldr_data)
    }

    /// Compute clamp-rate (#pixels channel==0 or 255)/total
    pub fn compute_clamp_rate(&self, device: &Device, queue: &Queue) -> Result<f32, String> {
        let ldr_data = self.read_ldr_data(device, queue)?;

        let total_samples = ldr_data.len(); // Total channel values (width * height * 4)
        let mut clamped_samples = 0;

        for &value in &ldr_data {
            if value == 0 || value == 255 {
                clamped_samples += 1;
            }
        }

        let clamp_rate = clamped_samples as f32 / total_samples as f32;
        Ok(clamp_rate)
    }
}
