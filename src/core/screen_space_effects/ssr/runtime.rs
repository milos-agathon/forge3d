use super::*;
use crate::core::gpu_types::{binding, EncoderCopies as _};

impl SsrRenderer {
    pub fn execute(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        gbuffer: &GBuffer,
        mut stats: Option<&mut SsrStats>,
    ) -> RenderResult<()> {
        use crate::core::gpu_types::extent_2d;
        let stats_requested = stats.is_some();
        apply_if!(stats_requested => encoder.clear_buffer(&self.buffers.counters_buffer, 0, None));

        let workgroups = effect_workgroups(self.width, self.height);
        let mut dispatch = |label, pipeline, group| {
            encode_effect_pass(encoder, label, pipeline, group, workgroups);
        };

        let trace_start = Instant::now();

        // Trace rays against the hierarchical depth
        let trace_bg = binding::group!(
            device, "p5.ssr.trace.bg", &self.layouts.trace_bind_group_layout;
            texture 0 => &gbuffer.depth_view,
            texture 1 => &gbuffer.normal_view,
            texture 2 => &self.hit.view,
            buffer 3 => self.buffers.settings_buffer,
            buffer 4 => self.buffers.camera_buffer,
            buffer 5 => self.buffers.counters_buffer,
        );
        dispatch("p5.ssr.trace", &self.pipelines.trace_pipeline, &trace_bg);

        // Shade pass converts hit data into specular contributions
        let shade_start = Instant::now();
        let scene_color_view = self
            .scene_color_override
            .as_ref()
            .unwrap_or(&gbuffer.material_view);
        let shade_bg = binding::group!(
            device, "p5.ssr.shade.bg", &self.layouts.shade_bind_group_layout;
            texture 0 => scene_color_view,
            sampler 1 => &self.linear_sampler,
            texture 2 => &self.hit.view,
            texture 3 => &gbuffer.normal_view,
            texture 4 => &gbuffer.material_view,
            texture 5 => &gbuffer.depth_view,
            texture 6 => &self.specular.view,
            buffer 7 => self.buffers.settings_buffer,
            buffer 8 => self.buffers.camera_buffer,
            buffer 9 => self.buffers.counters_buffer,
        );
        dispatch("p5.ssr.shade", &self.pipelines.shade_pipeline, &shade_bg);

        // Environment fallback for misses
        let fallback_start = Instant::now();
        let fallback_bg = binding::group!(
            device, "p5.ssr.fallback.bg", &self.layouts.fallback_bind_group_layout;
            texture 0 => &self.specular.view,
            texture 1 => &self.hit.view,
            texture 2 => &gbuffer.depth_view,
            texture 3 => &gbuffer.normal_view,
            texture 4 => &self.env_view,
            sampler 5 => &self.env_sampler,
            texture 6 => &self.ssr_final_view,
            buffer 7 => self.buffers.settings_buffer,
            buffer 8 => self.buffers.camera_buffer,
            buffer 9 => self.buffers.counters_buffer,
        );
        dispatch("p5.ssr.fallback", &self.pipelines.fallback_pipeline, &fallback_bg);

        // Temporal accumulation smooths the reflection
        let fallback_end = Instant::now();
        let temporal_history_view = if self.history_state.is_valid() {
            &self.history.view
        } else {
            // First frame after construction/rebase: reading the current result
            // as history makes temporal filtering an exact current-frame pass.
            &self.ssr_final_view
        };
        let temporal_bg = binding::group!(
            device, "p5.ssr.temporal.bg", &self.layouts.temporal_bind_group_layout;
            texture 0 => &self.ssr_final_view,
            texture 1 => temporal_history_view,
            texture 2 => &self.filtered.view,
            buffer 3 => self.buffers.temporal_params,
        );
        dispatch("p5.ssr.temporal", &self.pipelines.temporal_pipeline, &temporal_bg);

        // Composite SSR into the lit buffer with tone mapping/boost parameters
        let composite_bg = binding::group!(
            device, "p5.ssr.composite.bg", &self.layouts.composite_bind_group_layout;
            texture 0 => &gbuffer.material_view,
            texture 1 => &self.filtered.view,
            buffer 2 => self.buffers.composite_params,
            texture 3 => &self.composited.view,
        );
        dispatch("p5.ssr.composite", &self.pipelines.composite_pipeline, &composite_bg);

        // Preserve filtered result for next frame's temporal accumulation
        encoder.copy_texture_to_texture(
            self.filtered.texture.as_image_copy(),
            self.history.texture.as_image_copy(),
            extent_2d(self.width, self.height),
        );
        self.history_state.mark_populated();

        self.clear_scene_color_override();

        self.last_trace_ms = (shade_start - trace_start).as_secs_f32() * 1000.0;
        self.last_shade_ms = (fallback_start - shade_start).as_secs_f32() * 1000.0;
        self.last_fallback_ms = (fallback_end - fallback_start).as_secs_f32() * 1000.0;

        self.stats_readback_pending = stats_requested;
        if stats_requested {
            let counter_bytes = size_of::<[u32; 5]>() as BufferAddress;
            encoder.copy_buffer_prefix(
                &self.buffers.counters_buffer, &self.buffers.counters_readback,
                counter_bytes,
            );
        }

        if let Some(stats) = stats.as_deref_mut() {
            stats.trace_ms = self.last_trace_ms;
            stats.shade_ms = self.last_shade_ms;
            stats.fallback_ms = self.last_fallback_ms;
        }

        Ok(())
    }
}
