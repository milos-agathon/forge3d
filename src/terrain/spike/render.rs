use crate::core::gpu_types::{RenderPassExt as _, color_attachment as gpu_color_attachment};
use crate::core::gpu_types::labeled_encoder;
use super::*;

#[pymethods]
impl TerrainSpike {
    #[pyo3(signature = (path, certificate=None), text_signature = "($self, path, certificate=None)")]
    pub fn render_png(
        &mut self,
        py: pyo3::Python<'_>,
        path: String,
        certificate: Option<pyo3::Bound<'_, pyo3::PyAny>>,
    ) -> PyResult<()> {
        use crate::core::gpu_types::{color_attachment, extent_2d, unmapped_buffer_descriptor};
        let certificate_capture =
            crate::core::certificate::begin_render_capture("terrain_spike.render_png");
        apply_if!(let Some(mosaic) = &self.height_mosaic => mosaic.record_certificate_usage());
        // Encode pass
        let mut encoder = labeled_encoder(&self.device, "terrain-encoder");
        // CENSOR F-04: live per-pass timing for the certificate; falls back to
        // 0.0 pass records when TIMESTAMP_QUERY is not granted. Built on this
        // spike's OWN device (not the global context).
        let mut timing = crate::core::gpu_timing::OneShotTiming::for_device(
            self.device.clone(),
            self.queue.clone(),
        );
        let main_scope = timing.begin(&mut encoder, "terrain_spike.main");
        {
            crate::core::shader_registry::record_shader_use(self.tp.shader_label);
            let mut rp = encoder.color_pass(
                "terrain-rp",
                &[
                    Some(gpu_color_attachment(
                        &self.color_view,
                        wgpu::LoadOp::Clear(crate::core::gpu_types::descriptor::rgb(
                            0.02, 0.02, 0.03,
                        )),
                    )),
                    Some(gpu_color_attachment(
                        &self.normal_view,
                        wgpu::LoadOp::Clear(record_fields!(wgpu::Color; (value 0.0; r, g, b, a))),
                    )),
                ],
            );
            rp.set_pipeline(&self.tp.pipeline);
            // T33-BEGIN:set-bgs-0-1-2
            bind_groups!(rp; 0 => &self.bg0_globals, 1 => &self.bg1_height, 2 => &self.bg2_lut);
            // E2: tile uniforms (identity by default) at group(3)
            rp.set_bind_group(3, &self.bg5_tile, &[]);
            // T33-END:set-bgs-0-1-2
            rp.set_vertex_buffer(0, self.vbuf.slice(..));
            rp.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..self.nidx, 0, 0..1);
        }
        timing.end(&mut encoder, main_scope, 1);

        // E3: Overlay compositor pass (optional)
        if let Some(ref mut ov) = self.overlay_renderer {
            // Recreate bind group to reflect latest overlay/height views
            let overlay_view_opt = self.overlay_mosaic.as_ref().map(|m| &m.view);
            // Prefer height mosaic view if present, else None (renderer will use dummy)
            let height_view_opt = self.height_mosaic.as_ref().map(|m| &m.view);
            let pt_buf_opt = self.page_table.as_ref().map(|pt| pt.buffer.inner());
            ov.recreate_covered_bind_group(
                &self.device,
                overlay_view_opt,
                height_view_opt,
                pt_buf_opt,
                None,
                self.height_mosaic.as_ref().map(|m| &m.coverage_view),
            )?;
            ov.upload_uniforms(&self.queue);

            let overlay_scope = timing.begin(&mut encoder, "terrain_spike.overlay");
            {
                let mut rp2 = encoder.color_pass(
                    "overlay-rp",
                    &[Some(color_attachment(&self.color_view, wgpu::LoadOp::Load))],
                );
                ov.render(&mut rp2);
            }
            timing.end(&mut encoder, overlay_scope, 1);
        }

        timing.submit(&self.queue, encoder);

        // Readback → PNG
        let bytes_per_pixel = 4u32;
        let unpadded_bpr = self.width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = ((unpadded_bpr + align - 1) / align) * align;

        let buf_size = (padded_bpr * self.height) as wgpu::BufferAddress;

        let usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
        let readback = crate::core::resource_tracker::tracked_create_buffer(
            &self.device,
            &unmapped_buffer_descriptor("terrain-readback", buf_size, usage),
        )
        .map_err(format_error!(block py e => pyo3::exceptions::PyRuntimeError;
            "Memory budget exceeded during terrain readback: {}",
            e
        ))?;

        let mut encoder = labeled_encoder(&self.device, "copy-encoder");
        encoder.copy_texture_to_buffer(
            self.color.as_image_copy(),
            wgpu::ImageCopyBuffer {
                buffer: &readback,
                layout: crate::core::gpu_types::descriptor::nonzero_image_data_layout(
                    padded_bpr,
                    self.height,
                ),
            },
            extent_2d(self.width, self.height),
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        crate::core::gpu::wait_for_device_idle(&self.device);
        let data = slice.get_mapped_range();

        let mut pixels = Vec::with_capacity((unpadded_bpr * self.height) as usize);
        for row in 0..self.height {
            let start = (row * padded_bpr) as usize;
            let end = start + unpadded_bpr as usize;
            pixels.extend_from_slice(&data[start..end]);
        }
        drop(data);
        readback.unmap();

        drop(readback);

        let img = image::RgbaImage::from_raw(self.width, self.height, pixels)
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("Invalid image buffer"))?;
        img.save(path).map_err(crate::core::error::runtime_error)?;
        if !timing.record_into_certificate() {
            crate::core::certificate::record_pass("terrain_spike.main", 0.0, 1);
            apply_if!(self.overlay_renderer.is_some() =>
                crate::core::certificate::record_pass("terrain_spike.overlay", 0.0, 1));
        }
        certificate_capture.finish();
        crate::core::certificate::emit_certificate_for_kwarg(py, certificate.as_ref())?;
        Ok(())
    }
}
