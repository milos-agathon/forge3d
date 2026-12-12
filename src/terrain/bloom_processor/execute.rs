use crate::core::{error::OrError as _, gpu_types::{DeviceSetup as _, QueueUpload as _}};
use super::uniforms::{BloomBlurUniforms, BloomBrightPassUniforms, BloomCompositeUniforms};
use super::{TerrainBloomConfig, TerrainBloomProcessor};
use anyhow::Result;

impl TerrainBloomProcessor {
    /// Execute bloom pipeline
    pub fn execute(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        input_view: &wgpu::TextureView,
        output_view: &wgpu::TextureView,
        config: &TerrainBloomConfig,
        width: u32,
        height: u32,
    ) -> Result<()> {
        use crate::core::gpu_types::{descriptor, binding};
        return_if!(!config.enabled => Ok(()));

        self.ensure_textures(device, width, height)?;

        let bright_view = self.bright_view.as_ref()
            .or_failure("Bloom bright view not initialized")?;
        let blur_temp_view = self.blur_temp_view.as_ref()
            .or_failure("Bloom blur temp view not initialized")?;
        let blur_result_view = self.blur_result_view.as_ref()
            .or_failure("Bloom blur result view not initialized")?;

        let brightpass_uniforms = BloomBrightPassUniforms {
            threshold: config.threshold,
            softness: config.softness,
            _pad: [0.0; 2],
        };
        queue.write_value(&self.brightpass_uniform_buffer, &brightpass_uniforms);

        let blur_uniforms = BloomBlurUniforms {
            radius: config.radius,
            strength: 1.0,
            _pad: [0.0; 2],
        };
        queue.write_value(&self.blur_uniform_buffer, &blur_uniforms);

        let composite_uniforms = BloomCompositeUniforms {
            intensity: config.intensity,
            _pad: [0.0; 3],
        };
        queue.write_value(&self.composite_uniform_buffer, &composite_uniforms);

        let workgroups_x = (width + 15) / 16;
        let workgroups_y = (height + 15) / 16;

        {
            let bind_group = binding::group!(
                device, "terrain.bloom.brightpass_bind_group", &self.brightpass_layout;
                texture 0 => input_view,
                texture 1 => bright_view,
                buffer 2 => self.brightpass_uniform_buffer,
            );

            let mut pass =
                encoder.begin_compute_pass(&descriptor::compute_pass("terrain.bloom.brightpass"));
            pass.set_pipeline(&self.brightpass_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups_x, workgroups_y, 1);
        }

        {
            let bind_group = device.bind_group("terrain.bloom.blur_h_bind_group", &self.blur_layout, &[
                binding::texture(0, bright_view),
                binding::texture(1, blur_temp_view),
                binding::resource(2, self.blur_uniform_buffer.as_entire_binding()),
            ]);

            let mut pass =
                encoder.begin_compute_pass(&descriptor::compute_pass("terrain.bloom.blur_h"));
            pass.set_pipeline(&self.blur_h_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups_x, workgroups_y, 1);
        }

        {
            let bind_group = device.bind_group("terrain.bloom.blur_v_bind_group", &self.blur_layout, &[
                binding::texture(0, blur_temp_view),
                binding::texture(1, blur_result_view),
                binding::resource(2, self.blur_uniform_buffer.as_entire_binding()),
            ]);

            let mut pass =
                encoder.begin_compute_pass(&descriptor::compute_pass("terrain.bloom.blur_v"));
            pass.set_pipeline(&self.blur_v_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups_x, workgroups_y, 1);
        }

        {
            let bind_group = binding::group!(
                device, "terrain.bloom.composite_bind_group", &self.composite_layout;
                texture 0 => input_view,
                texture 1 => blur_result_view,
                texture 2 => output_view,
                buffer 3 => self.composite_uniform_buffer,
            );

            let mut pass =
                encoder.begin_compute_pass(&descriptor::compute_pass("terrain.bloom.composite"));
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups_x, workgroups_y, 1);
        }

        log::debug!(
            target: "terrain.bloom",
            "M2: Bloom executed: threshold={:.2}, intensity={:.2}, radius={:.1}",
            config.threshold,
            config.intensity,
            config.radius
        );

        Ok(())
    }
}
