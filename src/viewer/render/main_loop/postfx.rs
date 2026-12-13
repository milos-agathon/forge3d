use crate::cli::gi_types::GiVizMode;
use crate::core::gpu_types::{dispatch_single_group, draw_fullscreen, RenderPassExt as _};
use crate::core::resource_tracker::{tracked_updatable_uniform_buffer, tracked_texture_2d};
use crate::core::screen_space_effects::ScreenSpaceEffectsManager;
use crate::viewer::viewer_enums::VizMode;
use crate::viewer::Viewer;

impl Viewer {
    pub(super) fn render_postfx_stage(
        &mut self,
        gi: &mut ScreenSpaceEffectsManager,
        encoder: &mut wgpu::CommandEncoder,
        zv: &wgpu::TextureView,
        target_view: &wgpu::TextureView,
    ) {
        use crate::core::gpu_types::{descriptor, color_attachment};
        // If SSR is enabled, compute the pre-tonemap lighting now so SSR can sample it
        if gi.is_enabled(crate::core::screen_space_effects::ScreenSpaceEffect::SSR) {
            // Build lighting into lit_output_view
            self.ensure_lit_bind_group(gi);
            let lit_bind_group_cache = self.lit_bind_group_cache.borrow();
            let bg = lit_bind_group_cache
                .as_ref()
                .expect("lit bind group cache populated");
            let gx = (self.config.width + 7) / 8;
            let gy = (self.config.height + 7) / 8;
            {
                let mut cpass = encoder
                    .begin_compute_pass(&descriptor::compute_pass("viewer.lit.compute.pre_ssr"));
                dispatch_single_group(&mut cpass, &self.lit.pipeline, &bg, [gx, gy, 1]);
            }
            // Provide SSR with the lit buffer as scene color
            let lit_view_for_ssr = self
                .lit.output.texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            gi.set_ssr_scene_color_view(lit_view_for_ssr);
        }

        // Build Hierarchical Z (HZB) pyramid from the real depth buffer (Depth32Float)
        // Use regular-Z convention (reversed_z=false) for viewer
        gi.build_hzb(&self.device, encoder, zv, false);
        // Execute effects
        let _ = gi.execute(&self.device, encoder, None, None);

        // Composite the material GBuffer to the swapchain
        if let Some(comp_pl) = self.geometry.comp_pipeline.as_ref() {
            // Select source texture based on viz_mode
            // If Lit, compute into lit_output first
            if matches!(self.viz_mode, VizMode::Lit) {
                self.ensure_lit_bind_group(gi);
                let lit_bind_group_cache = self.lit_bind_group_cache.borrow();
                let bg = lit_bind_group_cache
                    .as_ref()
                    .expect("lit bind group cache populated");
                let gx = (self.config.width + 7) / 8;
                let gy = (self.config.height + 7) / 8;
                {
                    let mut cpass =
                        encoder.begin_compute_pass(&descriptor::compute_pass("viewer.lit.compute"));
                    dispatch_single_group(&mut cpass, &self.lit.pipeline, &bg, [gx, gy, 1]);
                }
            }

            // P1.3: Execute TAA resolve if enabled
            let taa_applied = if let Some(ref mut taa) = self.taa_renderer {
                if taa.is_enabled() {
                    // Update TAA settings with current jitter
                    taa.update_settings(
                        &self.queue,
                        self.taa_jitter.offset_array(),
                        self.frame_count as u32,
                    );
                    // Execute TAA resolve
                    taa.execute(
                        &self.device,
                        encoder,
                        &self.queue,
                        &self.lit.output.view,
                        &gi.gbuffer().velocity_view,
                        &gi.gbuffer().depth_view,
                    )
                } else {
                    false
                }
            } else {
                false
            };

            // When taking snapshot, use raw GBuffer to avoid SSR/SSAO temporal caching issues
            let use_raw_gbuffer = self.snapshot_request.is_some();
            let (mode_u32, src_view) = match self.viz_mode {
                VizMode::Material => {
                    if use_raw_gbuffer {
                        (0u32, &gi.gbuffer().material_view)
                    } else if let Some(v) = gi.material_with_ssr_view() {
                        (0u32, v)
                    } else if self.use_ssao_composite {
                        if let Some(v) = gi.material_with_ao_view() {
                            (0u32, v)
                        } else {
                            (0u32, &gi.gbuffer().material_view)
                        }
                    } else {
                        (0u32, &gi.gbuffer().material_view)
                    }
                }
                VizMode::Normal => (1u32, &gi.gbuffer().normal_view),
                VizMode::Depth => (2u32, &gi.gbuffer().depth_view),
                VizMode::Gi => match self.gi_viz_mode {
                    GiVizMode::None => {
                        if let Some(v) = gi.gi_debug_view() {
                            (3u32, v)
                        } else {
                            (0u32, &gi.gbuffer().material_view)
                        }
                    }
                    GiVizMode::Composite => (0u32, &self.gi_targets.gi_debug.view),
                    GiVizMode::Ao => {
                        if let Some(v) = gi.ao_resolved_view() {
                            (3u32, v)
                        } else {
                            (3u32, &gi.gbuffer().material_view)
                        }
                    }
                    GiVizMode::Ssgi => {
                        if let Some(v) = gi.ssgi_output_for_display_view() {
                            (0u32, v)
                        } else {
                            (0u32, &gi.gbuffer().material_view)
                        }
                    }
                    GiVizMode::Ssr => {
                        if let Some(v) = gi.ssr_final_view() {
                            (0u32, v)
                        } else {
                            (0u32, &self.lit.output.view)
                        }
                    }
                },
                VizMode::Lit => {
                    // P1.3: Use TAA output if TAA was applied
                    if taa_applied {
                        if let Some(ref taa) = self.taa_renderer {
                            // execute has swapped the freshly written history into the read slot.
                            (0u32, taa.history_view())
                        } else {
                            (0u32, &self.lit.output.view)
                        }
                    } else {
                        (0u32, &self.lit.output.view)
                    }
                }
            };
            // Prepare comp uniform (mode, far)
            let params: [f32; 4] = [
                self.viz_depth_max_override.unwrap_or(self.view_config.zfar),
                mode_u32 as f32,
                0.0,
                0.0,
            ];
            let buf_ref: &wgpu::Buffer = if let Some(ref ub) = self.comp_uniform {
                self.queue
                    .write_buffer(ub, 0, bytemuck::cast_slice(&params));
                ub
            } else {
                let ub = value_or!(
                    tracked_updatable_uniform_buffer(
                        &self.device,
                        "viewer.comp.uniform",
                        bytemuck::cast_slice(&params),
                    ), b, e => {
                        eprintln!("[viewer] failed to allocate comp uniform: {e}");
                        return;
                    },
                );
                self.comp_uniform = Some(ub);
                self.comp_uniform.as_ref().unwrap()
            };
            let fog_view = if self.fog_enabled {
                &self.fog_resources.fog_output.view
            } else {
                &self.fog_resources.fog_zero_view
            };
            let Some(comp_key) = self.ensure_composite_bind_group(
                &gi.gbuffer().depth_view,
                fog_view,
                buf_ref,
                src_view,
            ) else {
                return;
            };
            {
                let comp_bind_group_cache = self.comp_bind_group_cache.borrow();
                let comp_bg = comp_bind_group_cache
                    .get(&comp_key)
                    .expect("composite bind group cache populated");
                let mut pass = encoder.color_pass(
                    "viewer.comp.pass",
                    &[Some(color_attachment(
                        target_view,
                        wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    ))],
                );
                draw_fullscreen(&mut pass, comp_pl, comp_bg);
            }

            // If a snapshot is requested, render the composite to an offscreen texture too
            if self.snapshot_request.is_some() {
                let comp_bind_group_cache = self.comp_bind_group_cache.borrow();
                let comp_bg = comp_bind_group_cache
                    .get(&comp_key)
                    .expect("composite bind group cache populated");
                let snap_w = self.config.width;
                let snap_h = self.config.height;

                let snap_tex = value_or!(
                    tracked_texture_2d(
                        &self.device,
                        "viewer.snapshot.offscreen",
                        snap_w,
                        snap_h,
                        self.config.format,
                        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    ), t, e => {
                        eprintln!("[viewer] failed to allocate snapshot texture: {e}");
                        return;
                    },
                );
                let snap_view = snap_tex.create_view(&wgpu::TextureViewDescriptor::default());
                {
                    let mut pass_snap = encoder.color_pass(
                        "viewer.comp.pass.snapshot",
                        &[Some(color_attachment(
                            &snap_view,
                            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        ))],
                    );
                    draw_fullscreen(&mut pass_snap, comp_pl, &comp_bg);
                }
                self.pending_snapshot_tex = Some(snap_tex);
            }
        }
    }
}
