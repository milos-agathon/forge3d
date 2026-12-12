use crate::core::gpu_types::{labeled_encoder, descriptor::cube_view_descriptor};
use super::*;
use crate::core::resource_tracker::tracked_create_texture;
use wgpu::{Device, Queue};

impl IBLRenderer {
    pub fn generate_specular_map(&mut self, device: &Device, queue: &Queue) -> Result<(), String> {
        use crate::core::gpu_types::{descriptor, binding};
        let env_view = self
            .environment_view
            .as_ref()
            .ok_or("Environment cube not available")?;

        let size = self
            .specular_size_override
            .unwrap_or(self.quality.specular_size());
        let mip_levels = self
            .uniforms
            .max_mip_levels
            .min(self.quality.specular_mip_levels())
            .max(1);

        let texture = tracked_create_texture(
            device,
            &crate::core::gpu_types::descriptor::mip_chain(
                Some("ibl.specular.cubemap"),
                crate::core::texture_layout::extent_3d(size, size, CUBE_FACE_COUNT),
                mip_levels, wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            ),
        )
        .map_err(|e| e.to_string())?;

        let cube_view = texture.create_view(&cube_view_descriptor(
            "ibl.specular.cubemap.view",
            wgpu::TextureFormat::Rgba16Float,
            Some(mip_levels),
        ));

        self.uniforms.max_mip_levels = mip_levels;
        self.write_uniforms(queue);

        let mut encoder = labeled_encoder(device, "ibl.specular.encoder");

        for mip in 0..mip_levels {
            let mip_size = (size >> mip).max(1);
            self.uniforms.env_size = mip_size;
            self.uniforms.mip_level = mip;
            // Spec: mip0=1024, mip1=512, mip2=256, ... min 64
            let sample_count = (1024u32 >> mip).max(64);
            self.uniforms.sample_count = sample_count;
            // Roughness mapping: mip = roughness^2 * (mipCount-1)
            // For prefilter, we use: roughness = sqrt(mip / (mipCount-1))
            self.uniforms.roughness = if mip_levels > 1 {
                (mip as f32 / ((mip_levels - 1) as f32)).sqrt()
            } else {
                0.0
            };
            self.write_uniforms(queue);

            let storage_view = texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some(&format!("ibl.specular.storage.mip{mip}")),
                format: Some(wgpu::TextureFormat::Rgba16Float),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: mip,
                mip_level_count: Some(1),
                array_layer_count: Some(CUBE_FACE_COUNT),
                ..Default::default()
            });

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("ibl.specular.bind_group.mip{mip}")),
                layout: &self.convolve_layout,
                entries: &binding::buffer_texture_sampler_view(
                    &self.uniform_buffer,
                    env_view,
                    &self.env_sampler,
                    &storage_view,
                ),
            });

            {
                let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass(&format!(
                    "ibl.specular.pass.mip{mip}"
                )));
                crate::core::shader_registry::record_shader_use("ibl.precompute.shader.prefilter");
                pass.set_pipeline(&self.specular_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                let work = 8;
                let groups = (mip_size + work - 1) / work;
                pass.dispatch_workgroups(groups, groups, CUBE_FACE_COUNT);
            }
        }

        queue.submit(Some(encoder.finish()));

        self.specular_map = Some(texture);
        self.specular_view = Some(cube_view);
        Ok(())
    }
}
