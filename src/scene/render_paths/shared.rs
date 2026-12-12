use crate::core::gpu_types::{DeviceSetup as _, RenderPassExt as _};
use wgpu::{RenderPass, RenderPassDepthStencilAttachment, TextureView};
#[derive(Clone, Copy, PartialEq, Eq)]
enum SceneRenderOutput {
    Png,
    Rgba,
}

impl Scene {
    fn render_scene<T>(
        &mut self,
        output: SceneRenderOutput,
        finish: impl FnOnce(&Self, Vec<u8>) -> PyResult<T>,
    ) -> PyResult<T> {
        self.ensure_legacy_scene_atmosphere_unconfigured()?;
        let (entry_point, encoder_label, readback_label, copy_label) = match output {
            SceneRenderOutput::Png => (
                "scene.render_png",
                "scene-encoder",
                "scene-readback",
                "copy-encoder",
            ),
            SceneRenderOutput::Rgba => (
                "scene.render_rgba",
                "scene-encoder-rgba",
                "scene-readback-rgba",
                "copy-encoder-rgba",
            ),
        };
        let (certificate_capture, _allocation_scope) = self.begin_certificate_capture(entry_point);
        let mut timing = self.take_render_timing();

        let g = self.gpu_generation.checked_lease()?;
        let mut pixels = g.run_on_live_device(|| {
            let mut encoder = crate::core::gpu_types::labeled_encoder(&g.device, encoder_label);
            self.encode_scene_frame(output, &mut encoder, &mut timing)?;
            g.queue.submit(Some(encoder.finish()));

            let pixels = self.readback_color_pixels(readback_label, copy_label, &mut timing)?;

            // Read back live GPU-pass timings, record each into the certificate,
            // and freeze this render's capture (one render = one capture).
            self.record_render_timings(&mut timing);
            Ok::<_, PyErr>(pixels)
        })?;
        self.store_render_timing(timing);
        self.finish_certificate_capture(certificate_capture)?;

        self.apply_runtime_postfx_cpu(&mut pixels);
        finish(self, pixels)
    }

    fn encode_scene_frame(
        &mut self,
        output: SceneRenderOutput,
        encoder: &mut wgpu::CommandEncoder,
        timing: &mut Option<crate::core::gpu_timing::GpuTimingManager>,
    ) -> PyResult<()> {
        use crate::core::gpu_types::color_attachment;

        let g = self.gpu_generation.checked_lease()?;
        if output == SceneRenderOutput::Rgba && self.fast_softlight_only() {
            let attachments = cleared_scene_attachments(
                self.sample_count,
                (&self.color_view, self.msaa_view.as_ref()),
                (&self.normal_view, self.msaa_normal_view.as_ref()),
                wgpu::StoreOp::Discard,
            );
            let depth_attachment = cleared_scene_depth(self.depth_view.as_ref());
            let fast_scope = scene_ts_begin(timing, encoder, "scene.main");
            {
                let _rp =
                    encoder.render_pass("scene-rp-fast-clear", &attachments, depth_attachment);
            }
            scene_ts_end(timing, encoder, fast_scope, 1);
            return Ok(());
        }

        self.prepare_scene_reflections_and_cloud_shadows(&g.device, encoder, timing)?;

        // PNG draws into the main pass. RGBA preserves its separate forward
        // and overlay passes and discards the main pass's multisample normals.
        let (pass_label, normal_store) = match output {
            SceneRenderOutput::Png => ("scene-rp", wgpu::StoreOp::Store),
            SceneRenderOutput::Rgba => ("scene-rp-rgba", wgpu::StoreOp::Discard),
        };
        let has_overlays = self.overlay_renderer.is_some() || self.text_overlay_enabled;
        let overlays = SceneOverlays {
            renderer: self.overlay_renderer.as_ref(),
            text: self
                .text_overlay_renderer
                .as_mut()
                .filter(|_| self.text_overlay_enabled),
            width: self.width,
            height: self.height,
            alpha: self.text_overlay_alpha,
            instances: &self.text_instances,
            label_starts: &self.text_label_starts,
        };

        let main_scope = scene_ts_begin(timing, encoder, "scene.main");
        let rgba_overlays = {
            let attachments = cleared_scene_attachments(
                self.sample_count,
                (&self.color_view, self.msaa_view.as_ref()),
                (&self.normal_view, self.msaa_normal_view.as_ref()),
                normal_store,
            );
            let depth_attachment = cleared_scene_depth(self.depth_view.as_ref());

            let mut rp = encoder.render_pass(pass_label, &attachments, depth_attachment);

            if self.ground_plane_enabled {
                if let Some(ref mut ground_renderer) = self.ground_plane_renderer {
                    crate::core::shader_registry::record_shader_use("ground_plane_shader");
                    let view_proj = self.scene.proj * self.scene.view;
                    ground_renderer.set_camera(view_proj);
                    ground_renderer.upload_uniforms(&g.queue);
                    ground_renderer.render(&mut rp);
                }
            }

            if self.water_surface_enabled {
                if let Some(ref mut water_renderer) = self.water_surface_renderer {
                    crate::core::shader_registry::record_shader_use("water_surface_shader");
                    let view_proj = self.scene.proj * self.scene.view;
                    water_renderer.set_camera(view_proj);
                    water_renderer.upload_uniforms(&g.queue);
                    water_renderer.render(&mut rp);
                }
            }

            if self.soft_light_radius_enabled {
                if let Some(ref soft_light_renderer) = self.soft_light_radius_renderer {
                    crate::core::shader_registry::record_shader_use("soft_light_radius_shader");
                    soft_light_renderer.update_uniforms(&g.queue);
                    soft_light_renderer.render(&mut rp, false);
                }
            }

            if output == SceneRenderOutput::Png {
                #[cfg(feature = "enable-gpu-instancing")]
                draw_scene_instanced_batches(
                    &g,
                    &mut rp,
                    self.mesh_instanced_renderer.as_mut(),
                    &self.instanced_batches,
                    self.scene.view,
                    self.scene.proj,
                );
            }

            if self.point_spot_lights_enabled {
                if let Some(ref mut lights_renderer) = self.point_spot_lights_renderer {
                    crate::core::shader_registry::record_shader_use("point_spot_lights_shader");
                    lights_renderer.set_camera(self.scene.view, self.scene.proj);
                    lights_renderer.update_buffers(&g.queue);
                    lights_renderer.render_deferred(&mut rp);
                }
            }

            if self.terrain_enabled {
                Self::record_terrain_shader_use(&g.device);
                rp.set_pipeline(&self.tp.pipeline);
                rp.set_bind_group(0, &self.bg0_globals, &[]);
                rp.set_bind_group(1, &self.bg1_height, &[]);
                rp.set_bind_group(2, &self.bg2_lut, &[]);
                rp.set_bind_group(3, &self.bg3_tile, &[]);

                let max_groups = g.device.limits().max_bind_groups;
                if max_groups >= 6 {
                    let cloud_bg = self
                        .bg3_cloud_shadows
                        .as_ref()
                        .unwrap_or(&self.bg4_dummy_cloud_shadows);
                    rp.set_bind_group(4, cloud_bg, &[]);
                }
                if max_groups >= 6 {
                    if let Some(ref renderer) = self.reflection_renderer {
                        apply_if!(let Some(reflection_bg) = renderer.bind_group() =>
                            rp.set_bind_group(5, reflection_bg, &[]));
                    }
                }

                rp.set_vertex_buffer(0, self.vbuf.slice(..));
                rp.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..self.nidx, 0, 0..1);
            }

            if output == SceneRenderOutput::Png {
                apply_if!(self.text3d_enabled =>
                    draw_scene_text(
                        &g.queue,
                        &mut rp,
                        self.text3d_renderer.as_mut(),
                        &self.text3d_instances,
                        self.scene.view,
                        self.scene.proj,
                    ));
                overlays.draw(&g, &mut rp)?;
                None
            } else {
                Some(overlays)
            }
        };
        scene_ts_end(timing, encoder, main_scope, 1);

        if let Some(overlays) = rgba_overlays {
            #[cfg(feature = "enable-gpu-instancing")]
            let has_instanced_batches =
                self.mesh_instanced_renderer.is_some() && !self.instanced_batches.is_empty();
            #[cfg(not(feature = "enable-gpu-instancing"))]
            let has_instanced_batches = false;

            if has_instanced_batches || self.text3d_enabled {
                let (target_view, resolve_target) = if self.sample_count > 1 {
                    (
                        self.msaa_view
                            .as_ref()
                            .expect("MSAA view missing when sample_count > 1"),
                        Some(&self.color_view),
                    )
                } else {
                    (&self.color_view, None)
                };
                let depth_attachment = if self.sample_count > 1 {
                    self.depth_view
                        .as_ref()
                        .map(|view| wgpu::RenderPassDepthStencilAttachment {
                            view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Discard,
                            }),
                            stencil_ops: None,
                        })
                } else {
                    None
                };
                let mut rp = encoder.render_pass(
                    "scene-rp-rgba-forward",
                    &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        resolve_target,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_attachment,
                );

                #[cfg(feature = "enable-gpu-instancing")]
                draw_scene_instanced_batches(
                    &g,
                    &mut rp,
                    self.mesh_instanced_renderer.as_mut(),
                    &self.instanced_batches,
                    self.scene.view,
                    self.scene.proj,
                );

                apply_if!(self.text3d_enabled =>
                    draw_scene_text(
                        &g.queue,
                        &mut rp,
                        self.text3d_renderer.as_mut(),
                        &self.text3d_instances,
                        self.scene.view,
                        self.scene.proj,
                    ));
            }

            if has_overlays {
                let mut rp = encoder.color_pass(
                    "scene-rp-rgba-overlays",
                    &[Some(color_attachment(&self.color_view, wgpu::LoadOp::Load))],
                );

                overlays.draw(&g, &mut rp)?;
            }
        }

        self.encode_scene_post_effects(&g.device, &g.queue, encoder, timing)
    }
}

#[cfg(feature = "enable-gpu-instancing")]
fn draw_scene_instanced_batches<'a>(
    g: &crate::core::gpu::GpuGeneration,
    rp: &mut wgpu::RenderPass<'a>,
    renderer: Option<&'a mut crate::render::mesh_instanced::MeshInstancedRenderer>,
    batches: &'a [InstancedBatch],
    view: glam::Mat4,
    proj: glam::Mat4,
) {
    let_or!(Some(renderer) = renderer.filter(|_| !batches.is_empty()) => return);
    crate::core::shader_registry::record_shader_use("mesh_instanced_shader");
    renderer.reset_draw_batch_uniforms();
    for batch in batches {
        renderer.draw_batch_params(
            &g.device,
            rp,
            &g.queue,
            view,
            proj,
            batch.color,
            batch.light_dir,
            batch.light_intensity,
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
            [0.0, 0.75, 2.5, 0.0],
            [0.0, 3.0, 0.35, 0.65],
            None,
            &batch.vbuf,
            &batch.ibuf,
            &batch.instbuf,
            batch.index_count,
            batch.instance_count,
        );
    }
}

fn draw_scene_text<'a>(
    queue: &wgpu::Queue,
    rp: &mut wgpu::RenderPass<'a>,
    renderer: Option<&'a mut crate::core::text_mesh::TextMeshRenderer>,
    instances: &'a [Text3DInstance],
    view: glam::Mat4,
    proj: glam::Mat4,
) {
    let_or!(Some(tm) = renderer => return);
    crate::core::shader_registry::record_shader_use("mesh_basic_shader");
    tm.set_view_proj(view, proj);
    tm.upload_uniforms(queue);
    for inst in instances {
        tm.draw_instance_with_light(
            rp,
            queue,
            inst.model,
            inst.color,
            inst.light_dir,
            inst.light_intensity,
            inst.metallic,
            inst.roughness,
            &inst.vbuf,
            &inst.ibuf,
            inst.index_count,
        );
    }
}

struct SceneOverlays<'a> {
    renderer: Option<&'a crate::core::overlays::OverlayRenderer>,
    text: Option<&'a mut crate::core::text_overlay::TextOverlayRenderer>,
    width: u32,
    height: u32,
    alpha: f32,
    instances: &'a [crate::core::text_overlay::TextInstance],
    label_starts: &'a [usize],
}

impl<'a> SceneOverlays<'a> {
    fn draw(self, g: &crate::core::gpu::GpuGeneration, rp: &mut RenderPass<'a>) -> PyResult<()> {
        if let Some(overlay) = self.renderer {
            crate::core::shader_registry::record_shader_use("overlays_shader");
            overlay.render(rp);
        }
        if let Some(text) = self.text {
            crate::core::shader_registry::record_shader_use("text_overlay_shader");
            text.set_resolution(self.width, self.height);
            text.set_alpha(self.alpha);
            text.set_enabled(true);
            text.set_label_starts(self.label_starts);
            if !self.instances.is_empty() {
                let instances = self.instances.to_vec();
                text.upload_instances(&g.device, &g.queue, &instances)?;
            }
            text.upload_uniforms(&g.queue);
            text.render(rp);
        }
        Ok(())
    }
}

impl Scene {
    fn prepare_scene_reflections_and_cloud_shadows(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        timing: &mut Option<crate::core::gpu_timing::GpuTimingManager>,
    ) -> PyResult<()> {
        let refl_scope = select_value!(self.reflections_enabled =>
            scene_ts_begin(timing, encoder, "scene.reflections"); otherwise None);
        self.render_reflections(encoder).map_err(reflection_err)?;
        scene_ts_end(timing, encoder, refl_scope, 0);

        let cloud_shadow_scope = select_value!(self.cloud_shadows_enabled =>
            scene_ts_begin(timing, encoder, "scene.cloud_shadows"); otherwise None);
        self.render_cloud_shadows(encoder)
            .map_err(cloud_shadow_err)?;
        scene_ts_end(timing, encoder, cloud_shadow_scope, 0);

        if let Some(ref mut renderer) = self.reflection_renderer {
            apply_if!(renderer.bind_group().is_none() =>
                renderer.create_bind_group(device, &self.tp.bgl_reflection));
        }
        Ok(())
    }

    fn encode_scene_post_effects(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        timing: &mut Option<crate::core::gpu_timing::GpuTimingManager>,
    ) -> PyResult<()> {
        if self.text_overlay_enabled {
            apply_if!(let Some(ref mut tr) = self.text_overlay_renderer =>
                tr.encode_union(encoder, &self.color_view)?);
        }

        if self.ssao_enabled {
            crate::core::shader_registry::record_shader_use("ssao-compute");
            let ssao_scope = scene_ts_begin(timing, encoder, "scene.ssao");
            self.ssao
                .dispatch(
                    device,
                    queue,
                    encoder,
                    &self.normal_view,
                    &self.color,
                    &self.scene.proj,
                )
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
            scene_ts_end(timing, encoder, ssao_scope, 0);
        }

        let clouds_scope = select_value!(self.clouds_enabled =>
            scene_ts_begin(timing, encoder, "scene.clouds"); otherwise None);
        self.render_clouds(encoder).map_err(cloud_render_err)?;
        scene_ts_end(timing, encoder, clouds_scope, 0);

        let dof_scope = select_value!(self.dof_enabled =>
            scene_ts_begin(timing, encoder, "scene.dof"); otherwise None);
        self.render_dof(encoder).map_err(dof_err)?;
        scene_ts_end(timing, encoder, dof_scope, 0);
        Ok(())
    }

    fn fast_softlight_only(&self) -> bool {
        self.width >= 1920
            && self.height >= 1080
            && self.soft_light_radius_enabled
            && !self.point_spot_lights_enabled
            && !self.ibl_enabled
            && !self.clouds_enabled
            && !self.cloud_shadows_enabled
            && !self.reflections_enabled
            && !self.ssao_enabled
            && !self.ssgi_enabled
            && !self.ssr_enabled
            && !self.bloom_enabled
            && !self.dof_enabled
    }

    /// Copy the color target to a mappable buffer and read it back to RGBA
    /// bytes. `timing` threads the render's [`GpuTimingManager`] so the
    /// texture→buffer copy is recorded as the `scene.readback_copy` pass, and
    /// Timing owns resolution and submission of this final encoder — the last submit
    /// of the render — so every timestamp written across the render (main and
    /// readback encoders) is resolved before [`Scene::record_render_timings`]
    /// reads it.
    fn readback_color_pixels(
        &self,
        readback_label: &str,
        copy_label: &str,
        timing: &mut Option<crate::core::gpu_timing::GpuTimingManager>,
    ) -> PyResult<Vec<u8>> {
        use crate::core::gpu_types::extent_2d;
        let g = self.gpu_generation.checked_lease()?;
        let bpp = 4u32;
        let unpadded = self.width * bpp;
        let padded = crate::core::gpu::align_copy_bpr(unpadded);
        let size = (padded * self.height) as wgpu::BufferAddress;
        let readback = g.device.tracked_readback(readback_label, size)?;
        let mut enc = crate::core::gpu_types::labeled_encoder(&g.device, copy_label);
        let copy_scope = scene_ts_begin(timing, &mut enc, "scene.readback_copy");
        enc.copy_texture_to_buffer(
            self.color.as_image_copy(),
            wgpu::ImageCopyBuffer {
                buffer: &readback,
                layout: crate::core::gpu_types::descriptor::nonzero_image_data_layout(padded, self.height),
            },
            extent_2d(self.width, self.height),
        );
        scene_ts_end(timing, &mut enc, copy_scope, 1);
        apply_if!(let Some(t) = timing.as_mut() =>
            t.submit(enc); otherwise g.queue.submit(Some(enc.finish())));

        let slice = readback.slice(..);
        let (send, receive) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = send.send(result);
        });
        crate::core::gpu::wait_for_device_idle(&g.device);
        g.check_live()?;
        receive
            .try_recv()
            .map_err(crate::core::error::RenderError::readback)?
            .map_err(crate::core::error::RenderError::readback)?;
        let data = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((unpadded * self.height) as usize);
        for row in 0..self.height {
            let start = (row * padded) as usize;
            let end = start + unpadded as usize;
            pixels.extend_from_slice(&data[start..end]);
        }
        drop(data);
        readback.unmap();
        Ok(pixels)
    }
}

fn cleared_scene_attachments<'a>(
    samples: u32,
    color: (&'a wgpu::TextureView, Option<&'a wgpu::TextureView>),
    normal: (&'a wgpu::TextureView, Option<&'a wgpu::TextureView>),
    normal_store: wgpu::StoreOp,
) -> [Option<wgpu::RenderPassColorAttachment<'a>>; 2] {
    let attachment = |(single, multi): (&'a wgpu::TextureView, Option<&'a wgpu::TextureView>),
                      missing: &'static str,
                      clear,
                      store| {
        let (view, resolve_target) = select_value!(samples > 1 =>
            (multi.expect(missing), Some(single)); otherwise (single, None));
        Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(clear),
                store,
            },
        })
    };
    repeat_calls! { array using [function attachment];
        (
            color,
            "MSAA view missing when sample_count > 1",
            wgpu::Color {
                r: 0.02,
                g: 0.02,
                b: 0.03,
                a: 1.0,
            },
            wgpu::StoreOp::Store,
        ),
        (
            normal, "MSAA normal view missing when sample_count > 1", wgpu::Color::TRANSPARENT,
            normal_store,
        ),
    }
}

fn cleared_scene_depth(view: Option<&TextureView>) -> Option<RenderPassDepthStencilAttachment<'_>> {
    view.map(|view| wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(wgpu::Operations {
            load: wgpu::LoadOp::Clear(1.0),
            store: wgpu::StoreOp::Discard,
        }),
        stencil_ops: None,
    })
}
