use super::LabelCompositor;
use pyo3::prelude::*;

super::super::text_upload::native_text_methods! {
    LabelCompositor {
        fn set_raster_overlay(
            &mut self,
            image: &pyo3::types::PyAny,
            alpha: Option<f32>,
            offset_xy: Option<(i32, i32)>,
            scale: Option<f32>,
        ) -> PyResult<()> {
            self.gpu_generation.check_handle()?;
            super::super::py_api::raster_overlay::RasterOverlayTarget {
                gpu: &self.gpu_generation,
                allocation_owner: &self.allocation_owner,
                renderer: self.overlay_renderer.as_mut(),
                width: self.width,
                height: self.height,
                height_view: None,
            }
            .set_raster_overlay(image, alpha, offset_xy, scale)?;
            self.overlay_enabled = true;
            Ok(())
        }

        #[pyo3(signature = (atlas, channels = None, smoothing = None, *, px_range = 8.0))]
        fn set_native_text_atlas(
            &mut self,
            atlas: &pyo3::types::PyAny,
            channels: Option<u32>,
            smoothing: Option<f32>,
            px_range: f32,
        ) -> PyResult<()> {
            self.gpu_generation.check_handle()?;
            super::super::text_upload::upload_atlas(
                &self.gpu_generation,
                &self.allocation_owner,
                self.text_overlay_renderer.as_mut(),
                atlas,
                channels,
                smoothing,
                px_range,
            )
        }

        fn begin_native_text_label(&mut self) {
            let start = self.text_instances.len();
            if self.text_label_starts.last() != Some(&start) {
                self.text_label_starts.push(start);
            }
        }

        fn clear_native_text(&mut self) {
            self.text_label_starts.clear();
            self.text_instances.clear();
            if let Some(renderer) = &mut self.text_overlay_renderer {
                renderer.instance_count = 0;
            }
        }

        fn enable_native_text(&mut self) -> PyResult<()> {
            self.set_native_text_enabled(true)
        }

        fn disable_native_text(&mut self) -> PyResult<()> {
            self.set_native_text_enabled(false)
        }
    }
    @glyph add_native_text_rect_uv_halo, |self| self.linear_light;
}

impl LabelCompositor {
    fn set_native_text_enabled(&mut self, enabled: bool) -> PyResult<()> {
        self.gpu_generation.check_handle()?;
        self.text_overlay_enabled = enabled;
        if let Some(renderer) = &mut self.text_overlay_renderer {
            renderer.set_enabled(enabled);
            renderer.upload_uniforms(&self.gpu_generation.queue);
        }
        Ok(())
    }
}
