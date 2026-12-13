impl Scene {
    pub(super) fn render_rgba_impl<'py>(
        &mut self,
        py: pyo3::Python<'py>,
    ) -> PyResult<Bound<'py, numpy::PyArray3<u8>>> {
        let pixels = self.render_pixels("scene.render_rgba", "scene-readback-rgba")?;
        let arr = Array3::from_shape_vec((self.height as usize, self.width as usize, 4), pixels)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray_bound(py))
    }

    fn encode_rgba_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        timing: &mut Option<crate::core::gpu_timing::GpuTimingManager>,
    ) -> PyResult<()> {
        let g = self.gpu_generation.checked_lease()?;
        let refl_scope = if self.reflections_enabled {
            scene_ts_begin(timing, encoder, "scene.reflections")
        } else {
            None
        };
        self.render_reflections(encoder).map_err(reflection_err)?;
        scene_ts_end(timing, encoder, refl_scope, 0);

        let cloud_shadow_scope = if self.cloud_shadows_enabled {
            scene_ts_begin(timing, encoder, "scene.cloud_shadows")
        } else {
            None
        };
        self.render_cloud_shadows(encoder)
            .map_err(cloud_shadow_err)?;
        scene_ts_end(timing, encoder, cloud_shadow_scope, 0);

        if let Some(ref mut renderer) = self.reflection_renderer {
            if renderer.bind_group().is_none() {
                renderer.create_bind_group(&g.device, &self.tp.bgl_reflection);
            }
        }

        // The resolved normal target carries linear terrain depth in alpha.
        let light = self
            .soft_light_radius_renderer
            .as_ref()
            .filter(|_| self.terrain_enabled);
        let store_normals = self.sample_count == 1 && (light.is_some() || self.ssao_enabled);
        // Keep terrain and forward draws on the same colour target. A later
        // MSAA resolve would otherwise erase light added to the resolved view.
        let (target_view, resolve_target) = scene_target(&self.color_view, self.msaa_view.as_ref());
        let (normal_target, normal_resolve) =
            scene_target(&self.normal_view, self.msaa_normal_view.as_ref());
        let depth_attachment = || {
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
        };
        let main_scope = scene_ts_begin(timing, encoder, "scene.main");
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene-rp-rgba"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        resolve_target,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.02,
                                g: 0.02,
                                b: 0.03,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: normal_target,
                        resolve_target: normal_resolve,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.0,
                                g: 0.0,
                                b: 0.0,
                                a: 0.0,
                            }),
                            store: if store_normals {
                                wgpu::StoreOp::Store
                            } else {
                                wgpu::StoreOp::Discard
                            },
                        },
                    }),
                ],
                depth_stencil_attachment: depth_attachment(),
                ..Default::default()
            });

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
                    if let Some(ref renderer) = self.reflection_renderer {
                        if let Some(reflection_bg) = renderer.bind_group() {
                            rp.set_bind_group(5, reflection_bg, &[]);
                        }
                    }
                }

                rp.set_vertex_buffer(0, self.vbuf.slice(..));
                rp.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                rp.draw_indexed(0..self.nidx, 0, 0..1);
            }
        }
        scene_ts_end(timing, encoder, main_scope, 1);

        #[cfg(feature = "enable-gpu-instancing")]
        let has_instanced_batches =
            self.mesh_instanced_renderer.is_some() && !self.instanced_batches.is_empty();
        #[cfg(not(feature = "enable-gpu-instancing"))]
        let has_instanced_batches = false;

        if light.is_some() || has_instanced_batches || self.text3d_enabled {
            let scope = scene_ts_begin(timing, encoder, "scene.forward");
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene-rp-rgba-forward"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: depth_attachment(),
                ..Default::default()
            });

            if let Some(light) = light {
                light.update_uniforms(&g.queue);
                light.render(&mut rp, false);
            }

            #[cfg(feature = "enable-gpu-instancing")]
            {
                if has_instanced_batches {
                    crate::core::shader_registry::record_shader_use("mesh_instanced_shader");
                    let view = self.scene.view;
                    let proj = self.scene.proj;
                    if let Some(renderer) = self.mesh_instanced_renderer.as_mut() {
                        renderer.reset_draw_batch_uniforms();
                        for batch in &self.instanced_batches {
                            renderer.draw_batch_params(
                                &g.device,
                                &mut rp,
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
                }
            }

            if self.text3d_enabled {
                if let Some(ref mut tm) = self.text3d_renderer {
                    crate::core::shader_registry::record_shader_use("mesh_basic_shader");
                    tm.set_view_proj(self.scene.view, self.scene.proj);
                    tm.upload_uniforms(&g.queue);
                    for inst in &self.text3d_instances {
                        tm.draw_instance_with_light(
                            &mut rp,
                            &g.queue,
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
            }
            drop(rp);
            scene_ts_end(timing, encoder, scope, 1);
        }

        if self.overlay_renderer.is_some() || self.text_overlay_enabled {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene-rp-rgba-overlays"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });

            if let Some(ref ov) = self.overlay_renderer {
                crate::core::shader_registry::record_shader_use("overlays_shader");
                ov.render(&mut rp);
            }

            if self.text_overlay_enabled {
                if let Some(ref mut tr) = self.text_overlay_renderer {
                    crate::core::shader_registry::record_shader_use("text_overlay_shader");
                    tr.set_resolution(self.width, self.height);
                    tr.set_alpha(self.text_overlay_alpha);
                    tr.set_enabled(true);
                    tr.set_label_starts(&self.text_label_starts);
                    if !self.text_instances.is_empty() {
                        tr.upload_instances(&g.device, &g.queue, &self.text_instances)?;
                    }
                    tr.upload_uniforms(&g.queue);
                    tr.render(&mut rp);
                }
            }
        }

        if self.text_overlay_enabled {
            if let Some(ref mut tr) = self.text_overlay_renderer {
                tr.encode_union(encoder, &self.color_view)?;
            }
        }

        if self.ssao_enabled {
            crate::core::shader_registry::record_shader_use("ssao-compute");
            let ssao_scope = scene_ts_begin(timing, encoder, "scene.ssao");
            self.ssao
                .dispatch(
                    &g.device,
                    &g.queue,
                    encoder,
                    &self.normal_view,
                    &self.color,
                    &self.scene.proj,
                )
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
            scene_ts_end(timing, encoder, ssao_scope, 0);
        }

        let clouds_scope = if self.clouds_enabled {
            scene_ts_begin(timing, encoder, "scene.clouds")
        } else {
            None
        };
        self.render_clouds(encoder).map_err(cloud_render_err)?;
        scene_ts_end(timing, encoder, clouds_scope, 0);

        let dof_scope = if self.dof_enabled {
            scene_ts_begin(timing, encoder, "scene.dof")
        } else {
            None
        };
        self.render_dof(encoder).map_err(dof_err)?;
        scene_ts_end(timing, encoder, dof_scope, 0);
        Ok(())
    }
}

fn scene_target<'a>(
    view: &'a wgpu::TextureView,
    msaa: Option<&'a wgpu::TextureView>,
) -> (&'a wgpu::TextureView, Option<&'a wgpu::TextureView>) {
    match msaa {
        Some(target) => (target, Some(view)),
        None => (view, None),
    }
}
