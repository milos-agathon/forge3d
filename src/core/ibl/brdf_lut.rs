use crate::core::gpu_types::{DeviceSetup as _, labeled_encoder};
use crate::core::gpu_types::descriptor::labeled_view_descriptor;
use super::*;
use wgpu::{Device, Queue};

impl IBLRenderer {
    pub fn generate_brdf_lut(&mut self, device: &Device, queue: &Queue) -> Result<(), String> {
        use crate::core::gpu_types::{descriptor, binding};
        let size = self
            .brdf_size_override
            .unwrap_or(self.quality.brdf_size())
            .max(16);
        let texture = device.tracked_sampled_storage_readback(
            "ibl.brdf.lut", [size, size], wgpu::TextureFormat::Rgba16Float,
        )
        .map_err(|e| e.to_string())?;

        let view = texture.create_view(&labeled_view_descriptor("ibl.brdf.lut.view"));

        self.uniforms.brdf_size = size;
        // Use fixed sample count for deterministic BRDF LUT (spec requirement: no random seeds)
        self.uniforms.sample_count = 1024;
        self.write_uniforms(queue);

        let bind_group = binding::group!(device, "ibl.brdf.bind_group", &self.brdf_layout;
            buffer 0 => self.uniform_buffer, texture 1 => &view,
        );

        let mut encoder = labeled_encoder(device, "ibl.brdf.encoder");

        {
            let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass("ibl.brdf.pass"));
            crate::core::shader_registry::record_shader_use("ibl.precompute.shader.brdf");
            pass.set_pipeline(&self.brdf_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let work = 8;
            let groups = (size + work - 1) / work;
            pass.dispatch_workgroups(groups, groups, 1);
        }

        queue.submit(Some(encoder.finish()));

        self.brdf_lut = Some(texture);
        self.brdf_view = Some(view);
        Ok(())
    }
}
