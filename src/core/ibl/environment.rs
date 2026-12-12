use crate::core::gpu_types::{DeviceSetup as _, QueueUpload as _, texture_usage, labeled_encoder};
use crate::core::gpu_types::descriptor::{cube_view_descriptor, labeled_view_descriptor, single_mip_array_view};
use super::*;
use crate::core::resource_tracker::tracked_single_level_texture;

impl IBLRenderer {
    pub fn set_base_resolution(&mut self, base_resolution: u32) {
        let safe = base_resolution.max(16);
        self.base_resolution = safe;
        self.uniforms.env_size = safe;
        self.is_initialized = false;
        self.invalidate_cache_key();
    }

    pub fn load_environment_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hdr_data: &[f32],
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        use crate::core::gpu_types::descriptor;
        reject_if!(width == 0 || height == 0 => "HDR image dimensions must be positive".into());
        let pixel_count = (width as usize) * (height as usize);
        reject_if!(hdr_data.len() != pixel_count * 3 && hdr_data.len() != pixel_count * 4 =>
            format!("HDR data length {} does not match width*height*{{3|4}}", hdr_data.len()));
        let channel_count = select_value!(hdr_data.len() == pixel_count * 4 => 4; otherwise 3);

        // Clamp dimensions to GPU limits
        let max_dim = device.limits().max_texture_dimension_2d;
        let (target_width, target_height) = if width > max_dim || height > max_dim {
            let scale = (max_dim as f32 / width.max(height) as f32).min(1.0);
            let new_width = (width as f32 * scale) as u32;
            let new_height = (height as f32 * scale) as u32;
            if new_width != width || new_height != height {
                warn!(
                    "HDR image {}x{} exceeds GPU limit {}, resizing to {}x{}",
                    width, height, max_dim, new_width, new_height
                );
            }
            // Ensure both dimensions are within limits
            (
                new_width.max(1).min(max_dim),
                new_height.max(1).min(max_dim),
            )
        } else {
            // Even if original dimensions are within limits, ensure they don't exceed
            (width.min(max_dim), height.min(max_dim))
        };

        // Resize HDR data if needed
        let (resized_data, resized_width, resized_height) =
            if target_width != width || target_height != height {
                let resized = resize_hdr_data(
                    hdr_data,
                    width,
                    height,
                    target_width,
                    target_height,
                    channel_count,
                );
                (resized, target_width, target_height)
            } else {
                (hdr_data.to_vec(), width, height)
            };

        let resized_pixel_count = (resized_width as usize) * (resized_height as usize);
        let mut texels = Vec::with_capacity(resized_pixel_count * 4);
        for idx in 0..resized_pixel_count {
            let src = idx * channel_count;
            texels.push(f16::from_f32(resized_data[src]).to_bits());
            texels.push(f16::from_f32(resized_data[src + 1]).to_bits());
            texels.push(f16::from_f32(resized_data[src + 2]).to_bits());
            let alpha = select_value!(channel_count == 4 => resized_data[src + 3]; otherwise 1.0);
            texels.push(f16::from_f32(alpha).to_bits());
        }

        // Final safety check: ensure dimensions never exceed device limits
        // This should not be necessary if resize logic works correctly, but serves as a safeguard
        let max_dim_final = device.limits().max_texture_dimension_2d;
        let final_width = resized_width.min(max_dim_final).max(1);
        let final_height = resized_height.min(max_dim_final).max(1);

        // If we need to clamp further, we need to resize the data again
        let (padded, bpr) = if final_width != resized_width || final_height != resized_height {
            warn!(
                "CRITICAL: Resized dimensions {}x{} still exceed device limit {}! Clamping to {}x{}.",
                resized_width, resized_height, max_dim_final, final_width, final_height
            );
            // Resize the data to the final clamped dimensions
            let clamped_data = resize_hdr_data(
                &resized_data,
                resized_width,
                resized_height,
                final_width,
                final_height,
                4,
            );
            // Convert to f16 and pad
            let clamped_pixel_count = (final_width as usize) * (final_height as usize);
            let mut clamped_texels = Vec::with_capacity(clamped_pixel_count * 4);
            for idx in 0..clamped_pixel_count {
                let src = idx * 4;
                clamped_texels.push(f16::from_f32(clamped_data[src]).to_bits());
                clamped_texels.push(f16::from_f32(clamped_data[src + 1]).to_bits());
                clamped_texels.push(f16::from_f32(clamped_data[src + 2]).to_bits());
                clamped_texels.push(f16::from_f32(clamped_data[src + 3]).to_bits());
            }
            let clamped_raw_bytes = bytemuck::cast_slice(&clamped_texels);
            pad_image_rows(clamped_raw_bytes, final_width, final_height, 8)
        } else {
            let raw_bytes = bytemuck::cast_slice(&texels);
            pad_image_rows(raw_bytes, resized_width, resized_height, 8)
        };

        let equirect = device.tracked_sampled_upload(
            "ibl.environment.equirect", [final_width, final_height], wgpu::TextureFormat::Rgba16Float,
        )
        .map_err(|e| e.to_string())?;

        queue.write_image_2d(&equirect, &padded, bpr, final_width, final_height);

        let env_size = self.base_resolution;
        let cubemap = tracked_single_level_texture(
            device, "ibl.environment.cubemap",
            crate::core::texture_layout::extent_3d(env_size, env_size, CUBE_FACE_COUNT),
            wgpu::TextureDimension::D2, wgpu::TextureFormat::Rgba16Float,
            texture_usage::SAMPLED_STORAGE_TRANSFER,
        )
        .map_err(|e| e.to_string())?;

        let cubemap_view = cubemap.create_view(&cube_view_descriptor(
            "ibl.environment.cubemap.view",
            wgpu::TextureFormat::Rgba16Float,
            Some(1),
        ));

        self.uniforms.src_width = final_width;
        self.uniforms.src_height = final_height;
        self.uniforms.env_size = env_size;
        self.uniforms.face_count = CUBE_FACE_COUNT;
        self.uniforms.mip_level = 0;
        self.uniforms.roughness = 0.0;
        self.write_uniforms(queue);

        let storage_view = cubemap.create_view(&single_mip_array_view(
            "ibl.environment.cubemap.storage",
            wgpu::TextureFormat::Rgba16Float,
            CUBE_FACE_COUNT,
        ));

        let equirect_view = equirect.create_view(&labeled_view_descriptor(
            "ibl.environment.equirect.view",
        ));

        let bind_group = device.bind_buffer_texture_pair(
            "ibl.precompute.equirect.bind_group", &self.equirect_layout,
            &self.uniform_buffer, &equirect_view, &self.equirect_sampler, &storage_view,
        );

        let mut encoder = labeled_encoder(device, "ibl.precompute.encoder.equirect");

        {
            let mut pass = encoder
                .begin_compute_pass(&descriptor::compute_pass("ibl.precompute.pass.equirect"));
            crate::core::shader_registry::record_shader_use("ibl.precompute.shader.equirect");
            pass.set_pipeline(&self.equirect_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let work = 8u32;
            let groups_x = (env_size + work - 1) / work;
            let groups_y = (env_size + work - 1) / work;
            pass.dispatch_workgroups(groups_x, groups_y, CUBE_FACE_COUNT);
        }

        queue.submit(Some(encoder.finish()));

        self.environment_equirect = Some(equirect);
        self.environment_cubemap = Some(cubemap);
        self.environment_view = Some(cubemap_view);
        self.invalidate_cache_key();
        if let Some(ref mut cfg) = self.cache {
            cfg.hdr_width = width;
            cfg.hdr_height = height;
        }
        self.is_initialized = false;
        Ok(())
    }

    pub fn initialize(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), String> {
        apply_if!(self.environment_cubemap.is_none() =>
            self.create_default_environment(device, queue)?);

        exit_if!(self.try_load_cache(device, queue)? =>
            self.create_pbr_bind_group(device), self.is_initialized = true; return Ok(()));

        // Cache miss - building IBL resources
        info!(
            "IBL cache miss: building irradiance_{}.cube, prefilter_mips.cube, brdf_{}.png",
            self.quality.irradiance_size(),
            self.quality.brdf_size()
        );
        self.generate_irradiance_map(device, queue)?;
        self.generate_specular_map(device, queue)?;
        self.generate_brdf_lut(device, queue)?;

        self.create_pbr_bind_group(device);
        self.is_initialized = true;

        if let Err(err) = self.write_cache(device, queue) {
            warn!("Failed to write IBL cache: {err}");
        }

        Ok(())
    }
}
