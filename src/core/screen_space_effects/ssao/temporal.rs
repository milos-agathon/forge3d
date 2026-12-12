use super::*;
use crate::core::gpu_types::binding;

impl SsaoRenderer {
    pub fn encode_temporal(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
    ) -> RenderResult<()> {
        use crate::core::gpu_types::descriptor;
        let t0 = Instant::now();
        let workgroup_x = (self.width + 7) / 8;
        let workgroup_y = (self.height + 7) / 8;

        if self.temporal_enabled {
            if !self.history_valid {
                let src_tex = select_value!(self.blur_enabled =>
                    &self.targets.blurred.texture; otherwise &self.targets.raw.texture);
                repeat_calls! { run [function copy_ao_texture];
                    (encoder, src_tex, &self.targets.resolved.texture, self.width, self.height),
                    (encoder, &self.targets.resolved.texture, &self.targets.history.texture, self.width, self.height),
                };
                self.history_valid = true;
                self.last_temporal_ms = t0.elapsed().as_secs_f32() * 1000.0;
                return Ok(());
            }

            let input_view = select_value!(self.blur_enabled =>
                &self.targets.blurred.view; otherwise &self.targets.raw.view);
            let temporal_bg = device.bind_group(
                "ssao_temporal_bg", &self.layouts.temporal_bind_group_layout, &[
                    binding::texture(0, input_view),
                    binding::texture(1, &self.targets.history.view),
                    binding::texture(2, &self.targets.resolved.view),
                    binding::resource(3, self.buffers.temporal_params_buffer.as_entire_binding()),
                ],
            );
            let mut tpass = encoder.begin_compute_pass(&descriptor::compute_pass("ssao_temporal"));
            tpass.set_pipeline(&self.pipelines.temporal_pipeline);
            tpass.set_bind_group(0, &temporal_bg, &[]);
            tpass.dispatch_workgroups(workgroup_x, workgroup_y, 1);
            drop(tpass);

            copy_ao_texture(
                encoder,
                &self.targets.resolved.texture,
                &self.targets.history.texture,
                self.width,
                self.height,
            );
            self.history_valid = true;
            self.last_temporal_ms = t0.elapsed().as_secs_f32() * 1000.0;
        } else {
            let src_tex = select_value!(self.blur_enabled =>
                &self.targets.blurred.texture; otherwise &self.targets.raw.texture);
            copy_ao_texture(
                encoder,
                src_tex,
                &self.targets.resolved.texture,
                self.width,
                self.height,
            );
            self.history_valid = false;
            self.last_temporal_ms = t0.elapsed().as_secs_f32() * 1000.0;
        }

        Ok(())
    }
}

fn copy_ao_texture(
    encoder: &mut CommandEncoder,
    src: &Texture,
    dst: &Texture,
    width: u32,
    height: u32,
) {
    use crate::core::gpu_types::extent_2d;
    encoder.copy_texture_to_texture(
        src.as_image_copy(),
        dst.as_image_copy(),
        extent_2d(width, height),
    );
}
