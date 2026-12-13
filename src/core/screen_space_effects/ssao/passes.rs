use crate::core::gpu_types::EncoderCopies as _;
use super::*;
use crate::core::{gpu_types::binding, resource_tracker::tracked_create_buffer_from_bytes};

impl SsaoRenderer {
    pub fn encode_ssao(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        gbuffer: &GBuffer,
        hzb_view: &TextureView,
    ) -> RenderResult<()> {
        use crate::core::gpu_types::descriptor;
        apply_if!(self.concordia =>
            crate::core::shader_registry::record_shader_use("concordia.gtao.shader"));
        let t0 = Instant::now();
        let mut settings_shadow = self.settings;
        settings_shadow.frame_index = self.settings.frame_index.wrapping_add(1);
        settings_shadow.inv_resolution = [1.0 / self.width as f32, 1.0 / self.height as f32];
        let staging = tracked_create_buffer_from_bytes(
            device,
            "ssao.settings.staging",
            bytemuck::bytes_of(&settings_shadow),
            BufferUsages::COPY_SRC,
        )?;
        encoder.copy_buffer_prefix(
            &staging, &self.buffers.settings_buffer,
            std::mem::size_of::<SsaoSettings>() as u64,
        );
        self.settings = settings_shadow;

        let contacts = self
            .contact_geometry
            .as_ref()
            .filter(|_| self.settings.technique == 1);
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("ssao_bind_group"),
            layout: contacts
                .map(|(_, layout, _)| layout)
                .unwrap_or(&self.layouts.ssao_bind_group_layout),
            entries: &[
                binding::texture(0, &gbuffer.depth_view),
                binding::texture(1, hzb_view),
                binding::texture(2, &gbuffer.normal_view),
                binding::texture(
                    3,
                    contacts
                        .map(|(_, _, view)| view)
                        .unwrap_or(&self.noise.view),
                ),
                binding::sampler(4, &self.noise_sampler),
                binding::texture(5, &self.targets.raw.view),
                binding::resource(6, self.buffers.settings_buffer.as_entire_binding()),
                binding::resource(7, self.buffers.camera_buffer.as_entire_binding()),
            ],
        });

        let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass("ssao_pass"));
        let kernel = if let Some((pipeline, _, _)) = contacts {
            crate::core::shader_registry::record_shader_use("concordia.gtao_contacts.shader");
            pipeline
        } else if self.settings.technique == 1 {
            &self.pipelines.gtao_pipeline
        } else {
            &self.pipelines.ssao_pipeline
        };
        pass.set_pipeline(kernel);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((self.width + 7) / 8, (self.height + 7) / 8, 1);
        drop(pass);

        self.last_ao_ms = t0.elapsed().as_secs_f32() * 1000.0;
        Ok(())
    }

    pub fn encode_blur(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        gbuffer: &GBuffer,
    ) -> RenderResult<()> {
        use crate::core::gpu_types::DeviceSetup as _;
        apply_if!(self.concordia =>
            crate::core::shader_registry::record_shader_use("concordia.ao_filter.shader"));
        let t0 = Instant::now();
        let workgroups = effect_workgroups(self.width, self.height);
        let blur_group = |label, input, output| {
            binding::group!(device, label, &self.layouts.blur_bind_group_layout;
                texture 0 => input,
                texture 1 => &gbuffer.depth_view,
                texture 2 => &gbuffer.normal_view,
                texture 3 => output,
                buffer 4 => self.buffers.blur_settings,
            )
        };

        let horizontal = blur_group("ssao_blur_bg_h", &self.targets.raw.view, &self.targets.temporary.view);
        encode_effect_pass(
            encoder,
            "ssao_blur_h",
            &self.pipelines.blur_h_pipeline,
            &horizontal,
            workgroups,
        );
        let vertical = blur_group(
            "ssao_blur_bg_v",
            &self.targets.temporary.view,
            &self.targets.blurred.view,
        );
        encode_effect_pass(
            encoder,
            "ssao_blur_v",
            &self.pipelines.blur_v_pipeline,
            &vertical,
            workgroups,
        );

        self.last_blur_ms = t0.elapsed().as_secs_f32() * 1000.0;
        Ok(())
    }

    pub fn encode_composite(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        gbuffer: &GBuffer,
    ) -> RenderResult<()> {
        use crate::core::gpu_types::descriptor;
        let comp_bg = binding::group!(
            device, "ssao_composite_bind_group", &self.layouts.composite_bind_group_layout;
            texture 0 => &gbuffer.material_view,
            texture 1 => &self.targets.composited.view,
            texture 2 => &self.targets.resolved.view,
            buffer 3 => self.buffers.comp_uniform,
        );

        let mut comp_pass =
            encoder.begin_compute_pass(&descriptor::compute_pass("ssao_composite_pass"));
        comp_pass.set_pipeline(&self.pipelines.composite_pipeline);
        comp_pass.set_bind_group(0, &comp_bg, &[]);
        comp_pass.dispatch_workgroups((self.width + 7) / 8, (self.height + 7) / 8, 1);
        Ok(())
    }

    pub fn execute(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        gbuffer: &GBuffer,
        hzb_view: &TextureView,
    ) -> RenderResult<()> {
        self.encode_ssao(device, encoder, gbuffer, hzb_view)?;
        self.encode_blur(device, encoder, gbuffer)?;
        self.encode_temporal(device, encoder)?;
        self.encode_composite(device, encoder, gbuffer)?;
        Ok(())
    }
}
