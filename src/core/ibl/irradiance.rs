use crate::core::gpu_types::{DeviceSetup as _, texture_usage, labeled_encoder};
use crate::core::gpu_types::descriptor::{cube_view_descriptor, single_mip_array_view};
use super::*;
use crate::core::resource_tracker::tracked_single_level_texture;

impl IBLRenderer {
    pub fn generate_irradiance_map(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(), String> {
        use crate::core::gpu_types::descriptor;
        let env_view = self
            .environment_view
            .as_ref()
            .ok_or("Environment cube not available")?;

        let size = self
            .irradiance_size_override
            .unwrap_or(self.quality.irradiance_size());
        let texture = tracked_single_level_texture(
            device, "ibl.irradiance.cubemap",
            crate::core::texture_layout::extent_3d(size, size, CUBE_FACE_COUNT), wgpu::TextureDimension::D2,
            wgpu::TextureFormat::Rgba16Float, texture_usage::SAMPLED_STORAGE_READBACK,
        )
        .map_err(|e| e.to_string())?;

        let cube_view = texture.create_view(&cube_view_descriptor(
            "ibl.irradiance.cubemap.view",
            wgpu::TextureFormat::Rgba16Float,
            Some(1),
        ));

        let storage_view = texture.create_view(&single_mip_array_view(
            "ibl.irradiance.storage.view",
            wgpu::TextureFormat::Rgba16Float,
            CUBE_FACE_COUNT,
        ));

        self.uniforms.env_size = size;
        // Irradiance uses fixed 128 samples (handled in shader, but set for consistency)
        self.uniforms.sample_count = 128;
        self.uniforms.mip_level = 0;
        self.uniforms.roughness = 0.0;
        self.write_uniforms(queue);

        let bind_group = device.bind_buffer_texture_pair(
            "ibl.irradiance.bind_group", &self.convolve_layout,
            &self.uniform_buffer, env_view, &self.env_sampler, &storage_view,
        );

        let mut encoder = labeled_encoder(device, "ibl.irradiance.encoder");

        {
            let mut pass =
                encoder.begin_compute_pass(&descriptor::compute_pass("ibl.irradiance.pass"));
            crate::core::shader_registry::record_shader_use("ibl.precompute.shader.prefilter");
            pass.set_pipeline(&self.irradiance_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let work = 8;
            let groups = (size + work - 1) / work;
            pass.dispatch_workgroups(groups, groups, CUBE_FACE_COUNT);
        }

        queue.submit(Some(encoder.finish()));

        self.irradiance_map = Some(texture);
        self.irradiance_view = Some(cube_view);
        Ok(())
    }
}
