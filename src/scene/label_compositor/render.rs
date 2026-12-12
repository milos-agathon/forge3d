use crate::core::gpu_types::{RenderPassExt as _, DeviceSetup as _, labeled_encoder};
use super::LabelCompositor;
use crate::core::{color_composite::LinearPremultiplied, gpu_timing::OneShotTiming};
use numpy::{ndarray::Array3, IntoPyArray, PyArray3};
use pyo3::prelude::*;

#[pymethods]
impl LabelCompositor {
    fn render_rgba<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let linear_light = self.linear_light;
        let rgba = self.render_pixels(|row, pixels| {
            if linear_light {
                extend_slices!(pixels, for pixel in linear_pixels(row) =>
                    &LinearPremultiplied(pixel).srgb8());
            } else {
                pixels.extend_from_slice(row);
            }
        })?;
        Ok(rgba.into_pyarray_bound(py))
    }

    /// Read the float attachment as linear premultiplied RGBA.
    fn _render_rgba_linear<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        reject_if!(!self.linear_light => pyo3::exceptions::PyValueError::new_err(
            "linear RGBA readback requires a linear-light label compositor",
        ));
        let rgba = self.render_pixels(|row, pixels| pixels.extend(linear_pixels(row).flatten()))?;
        Ok(rgba.into_pyarray_bound(py))
    }
}

impl LabelCompositor {
    fn render_pixels<T>(
        &mut self,
        mut read_row: impl FnMut(&[u8], &mut Vec<T>),
    ) -> PyResult<Array3<T>> {
        use crate::core::gpu_types::{descriptor, color_attachment, extent_2d};
        let _allocation_scope = self.allocation_owner.activate();
        let capture = crate::core::certificate::begin_render_capture_with_resources(
            "anamnesis.label.composite",
            &[self.allocation_owner.id()],
        );
        let g = &self.gpu_generation;
        g.check_handle()?;
        let mut timing = OneShotTiming::for_device(g.device.clone(), g.queue.clone());
        let mut encoder = labeled_encoder(&g.device, "label-compositor-encoder");
        let scope = timing.begin(&mut encoder, "label.clear");
        {
            let _pass = encoder.single_color_pass(
                "label-compositor-clear", &self.color_view,
                wgpu::LoadOp::Clear(if self.linear_light {
                    wgpu::Color::TRANSPARENT
                } else {
                    descriptor::rgb(0.02, 0.02, 0.03)
                }),
            );
        }
        timing.end(&mut encoder, scope, 0);
        let scope = timing.begin(&mut encoder, "label.composite");
        let mut draws = 0;
        {
            let mut pass = encoder.color_pass(
                "label-compositor-composite",
                &[Some(color_attachment(&self.color_view, wgpu::LoadOp::Load))],
            );
            if self.overlay_enabled {
                if let Some(overlay) = &self.overlay_renderer {
                    crate::core::shader_registry::record_shader_use(if self.linear_light {
                        "overlays_linear_shader"
                    } else {
                        "overlays_shader"
                    });
                    overlay.render(&mut pass);
                    draws += 1;
                }
            }
            if self.text_overlay_enabled && !self.text_instances.is_empty() {
                if let Some(text) = &mut self.text_overlay_renderer {
                    crate::core::shader_registry::record_shader_use(
                        crate::core::text_overlay::text_overlay_shader_label(self.linear_light),
                    );
                    text.set_resolution(self.width, self.height);
                    text.set_alpha(self.text_overlay_alpha);
                    text.set_enabled(true);
                    text.set_label_starts(&self.text_label_starts);
                    text.upload_instances(&g.device, &g.queue, &self.text_instances)?;
                    text.upload_uniforms(&g.queue);
                    text.render(&mut pass);
                    draws += 1;
                }
            }
        }
        if self.text_overlay_enabled {
            apply_if!(let Some(text) = &mut self.text_overlay_renderer =>
                text.encode_union(&mut encoder, &self.color_view)?);
        }
        timing.end(&mut encoder, scope, draws);
        let unpadded = self.width * if self.linear_light { 8 } else { 4 };
        let padded = crate::core::gpu::align_copy_bpr(unpadded);
        let readback = g.device.tracked_readback(
            "label-compositor-readback", u64::from(padded) * u64::from(self.height),
        )?;
        let scope = timing.begin(&mut encoder, "label.readback_copy");
        encoder.copy_texture_to_buffer(
            self.color.as_image_copy(),
            descriptor::image_copy_buffer(&readback, padded, self.height),
            extent_2d(self.width, self.height),
        );
        timing.end(&mut encoder, scope, 1);
        timing.submit(&g.queue, encoder);
        let slice = readback.slice(..);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        crate::core::gpu::wait_for_device_idle(&g.device);
        g.check_live()?;
        receiver.try_recv().map_err(crate::core::error::runtime_error)?
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        let data = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity(self.width as usize * self.height as usize * 4);
        for row in 0..self.height as usize {
            let start = row * padded as usize;
            read_row(&data[start..start + unpadded as usize], &mut pixels);
        }
        drop(data);
        readback.unmap();
        if !timing.record_into_certificate() {
            for (label, count) in [
                ("label.clear", 0),
                ("label.composite", draws),
                ("label.readback_copy", 1),
            ] {
                crate::core::certificate::record_pass(label, 0.0, count);
            }
        }
        g.check_live()?;
        crate::core::certificate::observe_gpu_generation(g, false);
        capture.finish();
        Array3::from_shape_vec((self.height as usize, self.width as usize, 4), pixels)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))
    }
}

fn linear_pixels(row: &[u8]) -> impl Iterator<Item = [f32; 4]> + '_ {
    row.chunks_exact(8).map(|pixel| {
        std::array::from_fn(|i| half::f16::from_le_bytes([pixel[2 * i], pixel[2 * i + 1]]).to_f32())
    })
}

#[cfg(test)]
mod tests {
    use super::linear_pixels;

    #[test]
    fn linear_label_readback_preserves_sub_byte_coverage() {
        let expected = [0.0009765625, 0.0, 0.001953125, 0.001953125];
        let row: Vec<_> = expected
            .into_iter()
            .flat_map(|value| half::f16::from_f32(value).to_le_bytes())
            .collect();
        assert_eq!(linear_pixels(&row).collect::<Vec<_>>(), [expected]);
    }
}
