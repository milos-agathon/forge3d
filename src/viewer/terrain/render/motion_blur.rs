use crate::core::gpu_types::{DeviceSetup as _, RenderPassExt as _, labeled_encoder};
use super::*;
use crate::core::{gpu_types::draw_fullscreen, resource_tracker::TrackedTexture};

impl ViewerTerrainScene {
    pub fn render_with_motion_blur(
        &mut self,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        frame: crate::viewer::viewer_types::FrameCamera,
    ) -> Option<TrackedTexture> {
        return_if!(self.terrain.is_none() => None);

        let config = self.pbr_config.motion_blur.clone();
        if !config.enabled || config.samples <= 1 {
            // No motion blur needed, fall back to regular render
            let mut encoder = labeled_encoder(&self.device, "terrain_viewer.motion_blur_fallback");
            let result =
                self.render_to_texture(&mut encoder, target_format, width, height, 0, frame);
            self.queue.submit(std::iter::once(encoder.finish()));
            return result;
        }

        // Initialize motion blur pass if needed
        apply_if! {
            self.motion_blur_pass.is_none() => self.init_motion_blur_pass(),
            self.motion_blur_depth_pass.is_none() => self.motion_blur_depth_pass = Some(
                super::super::motion_blur_depth::MotionBlurDepthAccumulator::new(
                    self.device.clone(),
                ),
            ),
        }

        // Store original camera params
        let terrain = self.terrain.as_ref().unwrap();
        let base_phi = terrain.cam_phi_deg;
        let base_theta = terrain.cam_theta_deg;
        let base_radius = terrain.cam_radius;
        let base_target = terrain.cam_target;
        let _ = terrain;

        // Create accumulation texture (Rgba32Float for HDR)
        let Ok(accum_tex) = super::report_snapshot_target(
            self.device.tracked_sampled_readback_target(
                "terrain_viewer.motion_blur_accum", [width, height], wgpu::TextureFormat::Rgba16Float,
            ),
            "motion blur accum texture",
            "viewer.motion_blur",
            "motion blur disabled; snapshot rendered without motion streaks",
        ) else {
            return None;
        };
        let accum_view = accum_tex.default_view();
        let Ok(coverage_depth) = super::report_snapshot_target(
            self.device.tracked_attachment(
                "terrain_viewer.motion_blur_coverage_depth",
                [width, height], wgpu::TextureFormat::Depth32Float,
            ),
            "motion blur coverage",
            "viewer.motion_blur",
            "motion blur disabled; conservative celestial coverage unavailable",
        ) else {
            return None;
        };
        let coverage_depth_view =
            coverage_depth.default_view();

        // Clear accumulation buffer
        {
            let mut encoder = labeled_encoder(&self.device, "terrain_viewer.motion_blur_clear");
            encoder.single_color_pass(
                "terrain_viewer.motion_blur_clear_pass", &accum_view,
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            );
            encoder.depth_pass(
                "terrain_viewer.motion_blur_coverage_clear_pass", &coverage_depth_view,
                wgpu::LoadOp::Clear(1.0),
            );
            self.queue.submit(std::iter::once(encoder.finish()));
        }

        // Render N sub-frames with interpolated camera
        let orig_distortion = self.pbr_config.lens_effects.distortion;
        let orig_chromatic_aberration = self.pbr_config.lens_effects.chromatic_aberration;
        assign_fields!(self.pbr_config.lens_effects; value 0.0 => distortion, chromatic_aberration);

        let samples = config.samples.max(1);

        for i in 0..samples {
            // Calculate interpolation factor using the shutter timing
            // sample_t spans [shutter_open, shutter_close] across the sample set
            // This allows the cam_*_delta values to represent motion per full frame,
            // with the shutter timing determining how much of that motion is captured
            let shutter_range = config.shutter_close - config.shutter_open;
            let relative_t = (i as f32 + 0.5) / samples as f32; // 0..1
            let sample_t = config.shutter_open + shutter_range * relative_t;

            // Interpolate camera position across the shutter interval
            // cam_*_delta represents motion per full frame (frame time = 1.0)
            // The shutter timing naturally scales the effective motion captured
            let phi = base_phi + config.cam_phi_delta * sample_t;
            let theta = base_theta + config.cam_theta_delta * sample_t;
            let radius = base_radius + config.cam_radius_delta * sample_t;

            // Temporarily set camera params
            if let Some(ref mut terrain) = self.terrain {
                terrain.cam_phi_deg = phi;
                terrain.cam_theta_deg = theta;
                terrain.cam_radius = radius;
            }

            // Render frame to temporary texture
            let mut encoder = labeled_encoder(&self.device, "terrain_viewer.motion_blur_sample");

            let sample_frame = select_value!(let Some(terrain) = self.terrain.as_ref() =>
                frame.with_pose(terrain.camera_eye(), terrain.camera_target()); otherwise frame);
            let frame_tex =
                self.render_to_texture(&mut encoder, target_format, width, height, 0, sample_frame);
            self.queue.submit(std::iter::once(encoder.finish()));

            // Add to accumulation (additive blend)
            if let Some(ref frame) = frame_tex {
                let frame_view = frame.default_view();
                self.accumulate_frame(&frame_view, &accum_view, width, height);
            }
            if let (Some(depth_pass), Some(sample_depth)) = (
                self.motion_blur_depth_pass.as_ref(),
                self.snapshot_depth_view(),
            ) {
                let mut depth_encoder =
                    labeled_encoder(&self.device, "terrain_viewer.motion_blur_depth_union");
                depth_pass.encode(&mut depth_encoder, &sample_depth, &coverage_depth_view);
                self.queue.submit(std::iter::once(depth_encoder.finish()));
            }
        }

        self.pbr_config.lens_effects.distortion = orig_distortion;
        self.pbr_config.lens_effects.chromatic_aberration = orig_chromatic_aberration;

        // Restore original camera params
        if let Some(ref mut terrain) = self.terrain {
            terrain.cam_phi_deg = base_phi;
            terrain.cam_theta_deg = base_theta;
            terrain.cam_radius = base_radius;
            terrain.cam_target = base_target;
        }
        self.snapshot_depth_texture = Some(coverage_depth);

        // Resolve: create final output and divide by sample count
        let Ok(output_tex) = super::report_snapshot_target(
            self.device.tracked_sampled_readback_target(
                "terrain_viewer.motion_blur_output", [width, height], target_format,
            ),
            "motion blur output texture",
            "viewer.motion_blur",
            "motion blur disabled; snapshot rendered without motion streaks",
        ) else {
            return None;
        };
        let output_view = output_tex.default_view();

        // Use motion blur pass to resolve
        let needs_post_process = self.pbr_config.lens_effects.is_effectively_enabled();

        let mut final_tex = output_tex;
        if let Some(ref motion_blur) = self.motion_blur_pass {
            let mut encoder = labeled_encoder(&self.device, "terrain_viewer.motion_blur_resolve");
            motion_blur.resolve(
                &mut encoder,
                &self.queue,
                &accum_view,
                &output_view,
                width,
                height,
                samples,
            );

            if needs_post_process {
                apply_if!(self.post_process.is_none() => self.init_post_process());
                if let Some(ref mut pp) = self.post_process {
                    let lens = &self.pbr_config.lens_effects;
                    let lens_output_tex = match super::report_snapshot_target(
                        self.device.tracked_readback_target(
                            "terrain_viewer.motion_blur_lens_output", [width, height], target_format,
                        ),
                        "motion blur lens output",
                        "viewer.motion_blur",
                        "motion blur lens post-process skipped; output missing lens effects",
                    ) {
                        Ok(texture) => texture,
                        Err(_error) => {
                            self.queue.submit(std::iter::once(encoder.finish()));
                            return Some(final_tex);
                        }
                    };
                    let lens_output_view =
                        lens_output_tex.default_view();

                    pp.apply_from_input(
                        &mut encoder,
                        &self.queue,
                        &output_view,
                        &lens_output_view,
                        (width, height),
                        lens,
                    );
                    final_tex = lens_output_tex;
                }
            }

            self.queue.submit(std::iter::once(encoder.finish()));
        }

        println!("[terrain] Motion blur: {} samples rendered", samples);
        Some(final_tex)
    }

    /// Accumulate a frame into the accumulation buffer (additive blend)
    fn accumulate_frame(
        &self,
        frame_view: &wgpu::TextureView,
        accum_view: &wgpu::TextureView,
        _width: u32,
        _height: u32,
    ) {
        use crate::core::gpu_types::{descriptor, color_attachment, binding, layout};
        // Create a simple additive blit pipeline if needed
        // Use a simple additive pass until a dedicated accumulation pipeline is wired.
        let shader = self.device.registered_shader("motion_blur.accumulate_shader", ACCUMULATE_SHADER);

        let bind_group_layout = self.device.bind_group_layout(
            "motion_blur.accumulate_layout",
            &layout::fragment_texture_sampler(),
        );

        let pipeline_layout =
            self.device.layout_for("motion_blur.accumulate_pipeline_layout", &bind_group_layout);

        let pipeline = descriptor::fullscreen_main(
            &self.device, "motion_blur.accumulate_pipeline",
            &pipeline_layout, &shader,
            descriptor::additive_target(wgpu::TextureFormat::Rgba16Float),
        );

        let sampler =
            self.device.linear_sampler("motion_blur.accumulate_sampler", wgpu::FilterMode::Nearest);

        let bind_group = self.device.bind_group(
            "motion_blur.accumulate_bind_group",
            &bind_group_layout,
            &binding::texture_sampler(frame_view, &sampler),
        );

        let mut encoder = labeled_encoder(&self.device, "motion_blur.accumulate");

        {
            let mut pass = encoder.color_pass(
                "motion_blur.accumulate_pass",
                &[Some(color_attachment(accum_view, wgpu::LoadOp::Load))],
            );
            draw_fullscreen(&mut pass, &pipeline, &bind_group);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
    }
}
