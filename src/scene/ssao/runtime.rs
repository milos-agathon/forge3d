impl SsaoResources {
    pub(super) fn resize(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        _color: &wgpu::Texture,
        _normal: &wgpu::Texture,
    ) -> Result<(), String> {
        assign_fields!(self; locals => width, height);
        let (ao_texture, ao_view) =
            create_ssao_texture(device, width, height, "scene-ssao").map_err(|e| e.to_string())?;
        let (blur_texture, blur_view) = create_ssao_texture(device, width, height, "scene-ssao-blur")
            .map_err(|e| e.to_string())?;
        assign_fields!(self; locals => ao_texture, ao_view, blur_texture, blur_view);
        self.update_inv_resolution(queue);
        Ok(())
    }

    pub(super) fn set_params(
        &mut self,
        radius: f32,
        intensity: f32,
        bias: f32,
        queue: &wgpu::Queue,
    ) {
        self.radius = radius.max(0.05);
        self.intensity = intensity.max(0.0);
        self.bias = bias.max(0.0);
        self.update_inv_resolution(queue);
    }

    fn update_inv_resolution(&self, queue: &wgpu::Queue) {
        let default_proj_scale = 0.5 * self.height.max(1) as f32;
        self.write_settings_uniforms(queue, default_proj_scale, SSAO_AO_MIN_DEFAULT);
    }

    fn write_settings_uniforms(&self, queue: &wgpu::Queue, proj_scale: f32, ao_min: f32) {
        let inv_res = [
            1.0 / self.width.max(1) as f32,
            1.0 / self.height.max(1) as f32,
        ];
        let uniform = SsaoSettingsUniform {
            radius: self.radius,
            intensity: self.intensity,
            bias: self.bias,
            num_samples: 16,
            technique: 0,
            frame_index: 0,
            inv_resolution: inv_res,
            proj_scale,
            ao_min,
        };
        queue.write_buffer(&self.buffers.settings_buffer, 0, bytemuck::bytes_of(&uniform));
        queue.write_buffer(&self.buffers.blur_settings_buffer, 0, bytemuck::bytes_of(&uniform));
    }

    pub(super) fn dispatch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        normal_view: &wgpu::TextureView,
        color_texture: &wgpu::Texture,
        projection: &glam::Mat4,
    ) -> Result<(), String> {
        use crate::core::gpu_types::{descriptor, binding};
        // ssao.wgsl expects proj_scale = 0.5 * height * P[1][1].
        let proj_scale = compute_ssao_proj_scale(self.height, projection);
        self.write_settings_uniforms(queue, proj_scale, SSAO_AO_MIN_DEFAULT);

        // Group 0: matches cs_ssao bindings in ssao.wgsl.
        let ssao_bind_group = device.bind_group(
            "ssao-bind-group", &self.layouts.ssao_bind_group_layout, &[
                binding::texture(0, &self.depth.view),
                // HZB is optional in this path; reuse depth texture as conservative fallback.
                binding::texture(1, &self.depth.view),
                binding::texture(2, normal_view),
                binding::texture(3, &self.noise.view),
                binding::sampler(4, &self.noise.sampler),
                binding::texture(5, &self.ao_view),
                binding::resource(6, self.buffers.settings_buffer.as_entire_binding()),
                binding::resource(7, self.buffers.view_buffer.as_entire_binding()),
            ],
        );

        let _blur_bind_group = device.bind_group(
            "ssao-blur-bind_group", &self.layouts.blur_bind_group_layout, &[
                binding::texture(0, &self.ao_view),
                binding::texture(1, &self.blur_view),
                binding::resource(2, self.buffers.blur_settings_buffer.as_entire_binding()),
                binding::texture(3, normal_view),
            ],
        );

        let color_input_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let color_storage_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let composite_bind_group = device.bind_group(
            "ssao-composite-bind_group", &self.layouts.composite_bind_group_layout, &[
                binding::texture(0, &color_input_view),
                binding::texture(1, &color_storage_view),
                // Use AO output directly as blurred AO input (blur pass disabled)
                binding::texture(2, &self.ao_view),
                binding::resource(3, self.buffers.settings_buffer.as_entire_binding()),
            ],
        );

        let workgroups_x = (self.width + 7) / 8;
        let workgroups_y = (self.height + 7) / 8;

        {
            let mut pass =
                encoder.begin_compute_pass(&descriptor::compute_pass("ssao-compute-pass"));
            pass.set_pipeline(&self.pipelines.ssao_pipeline);
            pass.set_bind_group(0, &ssao_bind_group, &[]);
            pass.dispatch_workgroups(workgroups_x, workgroups_y, 1);
        }
        {
            let mut pass =
                encoder.begin_compute_pass(&descriptor::compute_pass("ssao-composite-pass"));
            pass.set_pipeline(&self.pipelines.composite_pipeline);
            // Composite pipeline layout expects the bind group at index 0
            pass.set_bind_group(0, &composite_bind_group, &[]);
            pass.dispatch_workgroups(workgroups_x, workgroups_y, 1);
        }

        Ok(())
    }

    pub(super) fn params(&self) -> (f32, f32, f32) {
        (self.radius, self.intensity, self.bias)
    }
}

