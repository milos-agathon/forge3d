use crate::core::gpu_types::{DeviceSetup as _, RenderPassExt as _, draw_fullscreen};
use super::DofPass;
use crate::viewer::terrain::{dof::DofUniforms, pbr_renderer::DofConfig};

impl DofPass {
    pub fn apply_from_input(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        depth_view: &wgpu::TextureView,
        output_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        config: &DofConfig,
        near_plane: f32,
        far_plane: f32,
    ) -> anyhow::Result<()> {
        self.ensure_textures(width, height, format)?;

        let input_view = self.input_view.as_ref().unwrap();
        let intermediate_view = self.intermediate_view.as_ref().unwrap();

        let uniforms_h = DofUniforms {
            screen_dims: [
                width as f32,
                height as f32,
                1.0 / width as f32,
                1.0 / height as f32,
            ],
            dof_params: [
                config.focus_distance,
                config.f_stop,
                config.focal_length,
                config.max_blur_radius,
            ],
            dof_params2: [near_plane, far_plane, 0.0, config.quality as f32],
            camera_params: [
                24.0,
                config.blur_strength,
                config.tilt_pitch,
                config.tilt_yaw,
            ],
        };
        queue.write_buffer(&self.uniform_buffer_h, 0, bytemuck::bytes_of(&uniforms_h));

        let uniforms_v = DofUniforms {
            screen_dims: [
                width as f32,
                height as f32,
                1.0 / width as f32,
                1.0 / height as f32,
            ],
            dof_params: [
                config.focus_distance,
                config.f_stop,
                config.focal_length,
                config.max_blur_radius,
            ],
            dof_params2: [near_plane, far_plane, 1.0, config.quality as f32],
            camera_params: [
                24.0,
                config.blur_strength,
                config.tilt_pitch,
                config.tilt_yaw,
            ],
        };
        queue.write_buffer(&self.uniform_buffer_v, 0, bytemuck::bytes_of(&uniforms_v));

        self.encode(encoder, input_view, depth_view, intermediate_view, output_view);
        Ok(())
    }

    pub fn apply(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        output_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        config: &DofConfig,
        near_plane: f32,
        far_plane: f32,
    ) -> anyhow::Result<()> {
        self.ensure_textures(width, height, format)?;

        let uniforms_h = DofUniforms {
            screen_dims: [
                width as f32,
                height as f32,
                1.0 / width as f32,
                1.0 / height as f32,
            ],
            dof_params: [
                config.focus_distance,
                config.f_stop,
                config.focal_length,
                config.max_blur_radius,
            ],
            dof_params2: [near_plane, far_plane, 0.0, config.quality as f32],
            camera_params: [
                24.0,
                config.blur_strength,
                config.tilt_pitch,
                config.tilt_yaw,
            ],
        };
        queue.write_buffer(&self.uniform_buffer_h, 0, bytemuck::bytes_of(&uniforms_h));

        let uniforms_v = DofUniforms {
            screen_dims: [
                width as f32,
                height as f32,
                1.0 / width as f32,
                1.0 / height as f32,
            ],
            dof_params: [
                config.focus_distance,
                config.f_stop,
                config.focal_length,
                config.max_blur_radius,
            ],
            dof_params2: [near_plane, far_plane, 1.0, config.quality as f32],
            camera_params: [
                24.0,
                config.blur_strength,
                config.tilt_pitch,
                config.tilt_yaw,
            ],
        };
        queue.write_buffer(&self.uniform_buffer_v, 0, bytemuck::bytes_of(&uniforms_v));

        let intermediate_view = self.intermediate_view.as_ref().unwrap();
        self.encode(encoder, color_view, depth_view, intermediate_view, output_view);
        Ok(())
    }

    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        intermediate_view: &wgpu::TextureView,
        output_view: &wgpu::TextureView,
    ) {
        repeat_calls! { run [method self => render_pass_with_buffer; before (encoder)];
            (input_view, depth_view, intermediate_view, &self.uniform_buffer_h),
            (intermediate_view, depth_view, output_view, &self.uniform_buffer_v),
        };
    }

    fn render_pass_with_buffer(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        output_view: &wgpu::TextureView,
        uniform_buffer: &wgpu::Buffer,
    ) {
        use crate::core::gpu_types::{color_attachment, binding};
        let bind_group = self.device.bind_group("dof.bind_group", &self.bind_group_layout, &[
            binding::texture(0, input_view),
            binding::texture(1, depth_view),
            binding::sampler(2, &self.sampler),
            binding::resource(3, uniform_buffer.as_entire_binding()),
        ]);

        let mut pass = encoder.color_pass("dof.render_pass", &[Some(color_attachment(
            output_view,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
        ))]);

        draw_fullscreen(&mut pass, &self.pipeline, &bind_group);
    }
}
