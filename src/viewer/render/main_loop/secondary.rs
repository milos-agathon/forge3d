use crate::core::gpu_types::{RenderPassExt as _, color_attachment as gpu_color_attachment};
use crate::core::gpu_types::labeled_encoder;
use super::RenderAvailability;
use crate::core::resource_tracker::{tracked_texture_2d, TrackedTexture};
use crate::viewer::Viewer;

impl Viewer {
    pub(super) fn render_secondary_paths(
        &mut self,
        mut encoder: wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        _snapshot_dimensions: Option<(u32, u32)>,
        availability: RenderAvailability,
    ) -> wgpu::CommandEncoder {
        use crate::core::gpu_types::color_attachment;
        let RenderAvailability {
            have_gi,
            have_pipe,
            have_cam,
            have_vb,
            have_z,
            have_bgl,
        } = availability;
        // TerrainScene render, or fall back to the purple debug pipeline.
        // Helper closure to render fallback with optional snapshot texture
        let render_fallback = |encoder: &mut wgpu::CommandEncoder,
                               view: &wgpu::TextureView,
                               pipeline: &wgpu::RenderPipeline,
                               device: &wgpu::Device,
                               config: &wgpu::SurfaceConfiguration,
                               snapshot_request: &Option<String>,
                               view_config: &crate::viewer::viewer_config::ViewerConfig|
         -> Option<TrackedTexture> {
            // If snapshot requested, create offscreen texture at requested size
            let snap_tex = if snapshot_request.is_some() {
                let (snap_w, snap_h) = if let (Some(w), Some(h)) =
                    (view_config.snapshot_width, view_config.snapshot_height)
                {
                    (w, h)
                } else {
                    (config.width, config.height)
                };
                let tex = value_or!(
                    tracked_texture_2d(
                        device,
                        "viewer.fallback.snapshot",
                        snap_w,
                        snap_h,
                        config.format,
                        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    ), t, e => {
                        eprintln!("[viewer] failed to allocate fallback snapshot texture: {e}");
                        return None;
                    },
                );
                let snap_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                let mut pass = encoder.color_pass(
                    "viewer.fallback.pass.snapshot",
                    &[Some(gpu_color_attachment(
                        &snap_view,
                        wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.05,
                            g: 0.0,
                            b: 0.15,
                            a: 1.0,
                        }),
                    ))],
                );
                pass.set_pipeline(pipeline);
                pass.draw(0..3, 0..1);
                drop(pass);
                Some(tex)
            } else {
                None
            };

            // Always render to swapchain view too
            let mut pass = encoder.color_pass(
                "viewer.fallback.pass",
                &[Some(gpu_color_attachment(
                    view,
                    wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.05,
                        g: 0.0,
                        b: 0.15,
                        a: 1.0,
                    }),
                ))],
            );
            pass.set_pipeline(pipeline);
            pass.draw(0..3, 0..1);
            drop(pass);
            snap_tex
        };

        // Standalone terrain viewer (works without extension-module)
        let mut terrain_rendered = false;
        // Check if snapshot requested with custom resolution (for terrain viewer)
        let terrain_snap_size = if self.snapshot_request.is_some() {
            if let (Some(w), Some(h)) = (
                self.view_config.snapshot_width,
                self.view_config.snapshot_height,
            ) {
                Some((w, h))
            } else {
                Some((self.config.width, self.config.height))
            }
        } else {
            None
        };

        let frame = self.current_frame_camera();
        let snapshot_sky_ready = self.sky_enabled
            && terrain_snap_size.is_some_and(|(width, height)| {
                self.encode_snapshot_sky(&mut encoder, width, height, frame)
            });
        if let Some(mut tv) = self.terrain_viewer.take() {
            if tv.has_terrain() {
                eprintln!("[DEBUG main_loop] terrain_viewer path, has_terrain=true, snapshot_request={:?}, terrain_snap_size={:?}",
                self.snapshot_request.is_some(), terrain_snap_size);
                // Render to screen at window resolution
                // Note: Motion blur is too expensive for real-time rendering (N full renders per frame),
                // so we only apply it for snapshots. The interactive viewer shows a regular render.
                terrain_rendered = tv.render(
                    &mut encoder,
                    &view,
                    self.config.width,
                    self.config.height,
                    self.selected_feature_id,
                    frame,
                );
                if terrain_rendered && self.sky_enabled {
                    if let Some(depth_view) = tv.screen_depth_view() {
                        self.present_sky_output(&mut encoder, view, Some(depth_view));
                    }
                }

                // Then render to offscreen texture at snapshot resolution (if requested)
                // This must be LAST so the uniform buffer has the correct aspect ratio for the snapshot
                if let Some((snap_w, snap_h)) = terrain_snap_size {
                    // P4: Use motion blur rendering if enabled
                    if tv.pbr_config.motion_blur.enabled && tv.pbr_config.motion_blur.samples > 1 {
                        // Motion blur handles its own encoder internally
                        self.queue.submit(std::iter::once(encoder.finish()));
                        let motion_blur_tex =
                            tv.render_with_motion_blur(self.config.format, snap_w, snap_h, frame);
                        // Create a new encoder for any remaining work
                        encoder =
                            labeled_encoder(&self.device, "viewer.render.post_motion_blur");
                        if let Some(tex) = motion_blur_tex {
                            if snapshot_sky_ready {
                                if let Some(depth_view) = tv.snapshot_depth_view() {
                                    let color_view =
                                        tex.create_view(&wgpu::TextureViewDescriptor::default());
                                    self.present_snapshot_sky(
                                        &mut encoder,
                                        &color_view,
                                        Some(&depth_view),
                                    );
                                }
                            }
                            self.pending_snapshot_tex = Some(tex);
                        }
                    } else {
                        if let Some(tex) = tv.render_to_texture(
                            &mut encoder,
                            self.config.format,
                            snap_w,
                            snap_h,
                            self.selected_feature_id,
                            frame,
                        ) {
                            if snapshot_sky_ready {
                                if let Some(depth_view) = tv.snapshot_depth_view() {
                                    let color_view =
                                        tex.create_view(&wgpu::TextureViewDescriptor::default());
                                    self.present_snapshot_sky(
                                        &mut encoder,
                                        &color_view,
                                        Some(&depth_view),
                                    );
                                }
                            }
                            self.pending_snapshot_tex = Some(tex);
                        }
                    }
                }
            }

            if terrain_rendered {
                if self.geometry.geom_bind_group.is_none() {
                    self.ensure_geometry_bind_group_fallback();
                }
                if let Some(depth_view) = tv.screen_depth_view() {
                    self.render_object_overlay(
                        &mut encoder,
                        view,
                        depth_view,
                        wgpu::LoadOp::Load,
                        self.config.width,
                        self.config.height,
                    );
                }
                if let Some(snap_tex) = self.pending_snapshot_tex.take() {
                    let snap_w = snap_tex.width();
                    let snap_h = snap_tex.height();
                    let snap_view = snap_tex.create_view(&wgpu::TextureViewDescriptor::default());
                    if let Some(depth_tex) = self.create_object_overlay_depth(snap_w, snap_h) {
                        let depth_view =
                            depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
                        self.render_object_overlay(
                            &mut encoder,
                            &snap_view,
                            &depth_view,
                            wgpu::LoadOp::Clear(1.0),
                            snap_w,
                            snap_h,
                        );
                    }
                    self.pending_snapshot_tex = Some(snap_tex);
                }
            }
            let (media_diagnostics, media_render_error) = tv.media_render_status();
            crate::viewer::event_loop::update_ipc_media_diagnostics(
                media_diagnostics,
                media_render_error,
            );
            self.terrain_viewer = Some(tv);
        }

        #[cfg(feature = "extension-module")]
        if !terrain_rendered {
            let has_viewer_terrain = self
                .terrain_scene
                .as_ref()
                .is_some_and(crate::terrain::TerrainScene::has_viewer_terrain);
            if has_viewer_terrain {
                let sky_prefilled = self.sky_enabled;
                apply_if!(sky_prefilled => self.present_sky_output(&mut encoder, view, None));
                if let Some(mut scene) = self.terrain_scene.take() {
                    // Render terrain to swapchain view at normal resolution
                    terrain_rendered = scene.render_viewer_terrain(
                        &mut encoder,
                        &view,
                        self.config.format,
                        self.config.width,
                        self.config.height,
                        sky_prefilled,
                    );

                    // If snapshot requested, also render to offscreen texture at snapshot dimensions
                    if let Some((snap_w, snap_h)) = _snapshot_dimensions {
                        match tracked_texture_2d(
                            &self.device,
                            "viewer.terrain.snapshot",
                            snap_w,
                            snap_h,
                            self.config.format,
                            wgpu::TextureUsages::RENDER_ATTACHMENT
                                | wgpu::TextureUsages::COPY_SRC,
                        ) {
                            Ok(snap_tex) => {
                                let snap_view =
                                    snap_tex.create_view(&wgpu::TextureViewDescriptor::default());

                                let snapshot_sky_prefilled = sky_prefilled && snapshot_sky_ready;
                                if snapshot_sky_prefilled {
                                    self.present_snapshot_sky(&mut encoder, &snap_view, None);
                                }

                                scene.render_viewer_terrain(
                                    &mut encoder,
                                    &snap_view,
                                    self.config.format,
                                    snap_w,
                                    snap_h,
                                    snapshot_sky_prefilled,
                                );

                                self.pending_snapshot_tex = Some(snap_tex);
                            }
                            Err(e) => {
                                eprintln!("[viewer] failed to allocate terrain snapshot: {e}");
                            }
                        }
                    }
                    self.terrain_scene = Some(scene);
                }
            }
        }

        if !terrain_rendered && !(have_gi && have_pipe && have_cam && have_vb && have_z && have_bgl)
        {
            if let Some(tex) = render_fallback(
                &mut encoder,
                &view,
                &self.fallback_pipeline,
                &self.device,
                &self.config,
                &self.snapshot_request,
                &self.view_config,
            ) {
                self.pending_snapshot_tex = Some(tex);
            }
        }

        // P5: Render point cloud (after terrain, before labels)
        if self.point_cloud_active() {
            let frame = self.current_frame_camera();
            let view_proj = frame.view_projection(self.config.width, self.config.height);
            if let Some(pc) = self.point_cloud.as_mut() {
                pc.prepare_visible(&self.queue, &frame.anchor, view_proj);
            }
            if let Some(ref pc) = self.point_cloud {
                // Simple render pass - clear to dark background for point cloud
                {
                    let mut pc_pass = encoder.color_pass(
                        "viewer.pointcloud.pass",
                        &[Some(gpu_color_attachment(
                            &view,
                            if terrain_rendered {
                                wgpu::LoadOp::Load
                            } else {
                                wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.1,
                                    g: 0.1,
                                    b: 0.15,
                                    a: 1.0,
                                })
                            },
                        ))],
                    );

                    pc.render(
                        &mut pc_pass,
                        &self.queue,
                        view_proj.to_cols_array_2d(),
                        [self.config.width as f32, self.config.height as f32],
                    );
                }

                // Also render point cloud to snapshot texture if one exists
                if let Some(ref snap_tex) = self.pending_snapshot_tex {
                    let snap_view = snap_tex.create_view(&wgpu::TextureViewDescriptor::default());
                    let snap_w = snap_tex.width() as f32;
                    let snap_h = snap_tex.height() as f32;
                    let snap_view_proj = frame.view_projection(snap_w as u32, snap_h as u32);

                    let mut pc_snap_pass = encoder.color_pass(
                        "viewer.pointcloud.pass.snapshot",
                        &[Some(color_attachment(&snap_view, wgpu::LoadOp::Load))],
                    );

                    pc.render(
                        &mut pc_snap_pass,
                        &self.queue,
                        snap_view_proj.to_cols_array_2d(),
                        [snap_w, snap_h],
                    );
                }
            }
        }

        // Render labels (screen-space text overlay) - AFTER terrain so labels appear on top
        if self.label_manager.is_enabled() && self.label_manager.visible_count() > 0 {
            self.label_manager
                .upload_to_renderer(&self.device, &self.queue, &mut self.hud);
            self.hud.set_enabled(true);
            self.hud.upload_uniforms(&self.queue);

            // Render labels to swapchain view for interactive display
            {
                let mut label_pass = encoder.color_pass(
                    "viewer.labels.pass",
                    &[Some(color_attachment(&view, wgpu::LoadOp::Load))],
                );
                self.hud.render(&mut label_pass);
            }

            // Render labels to snapshot texture if one exists
            if let Some(ref snap_tex) = self.pending_snapshot_tex {
                let snap_view = snap_tex.create_view(&wgpu::TextureViewDescriptor::default());
                let mut label_pass = encoder.color_pass(
                    "viewer.labels.pass.snapshot",
                    &[Some(color_attachment(&snap_view, wgpu::LoadOp::Load))],
                );
                self.hud.render(&mut label_pass);
            }
        }

        encoder
    }
}
