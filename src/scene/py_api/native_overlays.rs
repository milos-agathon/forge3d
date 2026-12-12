use crate::core::gpu_types::{QueueUpload as _, DeviceSetup as _};
use super::*;

#[pymethods]
impl Scene {
    // -----------------------------
    // D: Native overlays compositor (upload overlay texture, altitude toggle)
    // -----------------------------
    #[pyo3(text_signature = "($self)")]
    pub fn enable_native_overlays(&mut self) -> PyResult<()> {
        let Some(ref mut ov) = self.overlay_renderer else {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Overlay renderer not available",
            ));
        };
        self.overlay_enabled = true;
        ov.set_enabled(true);
        let g = self.gpu_generation.checked_lease()?;
        ov.upload_uniforms(&g.queue);
        Ok(())
    }

    #[pyo3(text_signature = "($self)")]
    pub fn disable_native_overlays(&mut self) -> PyResult<()> {
        let Some(ref mut ov) = self.overlay_renderer else {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Overlay renderer not available",
            ));
        };
        self.overlay_enabled = false;
        ov.set_enabled(false);
        let g = self.gpu_generation.checked_lease()?;
        ov.upload_uniforms(&g.queue);
        Ok(())
    }

    #[pyo3(text_signature = "($self, alpha)")]
    pub fn set_native_overlay_alpha(&mut self, alpha: f32) -> PyResult<()> {
        let Some(ref mut ov) = self.overlay_renderer else {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Overlay renderer not available",
            ));
        };
        ov.set_overlay_alpha(alpha);
        let g = self.gpu_generation.checked_lease()?;
        ov.upload_uniforms(&g.queue);
        Ok(())
    }

    #[pyo3(text_signature = "($self, enabled)")]
    pub fn set_native_altitude_overlay_enabled(&mut self, enabled: bool) -> PyResult<()> {
        let Some(ref mut ov) = self.overlay_renderer else {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Overlay renderer not available",
            ));
        };
        ov.set_altitude_enabled(enabled);
        // Ensure height view is bound
        if let Some(ref hv) = self.height_view {
            let g = self.gpu_generation.checked_lease()?;
            ov.recreate_bind_group(&g.device, None, Some(hv), None, None)?;
        }
        let g = self.gpu_generation.checked_lease()?;
        ov.upload_uniforms(&g.queue);
        Ok(())
    }

    #[pyo3(text_signature = "($self, image)")]
    pub fn set_native_overlay_texture(&mut self, image: &pyo3::PyAny) -> PyResult<()> {
        let _allocation_scope = self.allocation_owner.activate();
        let (h, w, c, data) = ImageInput::Overlay("overlay must be HxWxC").read(image)?;

        let Some(ref mut ov) = self.overlay_renderer else {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Overlay renderer not available",
            ));
        };
        let g = self.gpu_generation.checked_lease()?;
        let rgba = if c == 4 {
            data
        } else {
            let mut rgba = Vec::with_capacity((h * w * 4) as usize);
            let rgb_bytes = h as usize * w as usize * 3;
            append_opaque_rgb(&mut rgba, &data[..rgb_bytes]);
            rgba
        };
        let row_bytes = w * 4;
        let padded_bpr = crate::core::gpu::align_copy_bpr(row_bytes);
        let padded = crate::core::texture_layout::stage_image_rows(&rgba, row_bytes, padded_bpr, h);

        // Create texture and upload
        let tex = g.device.tracked_sampled_upload(
            "native_overlay_tex", [w, h], wgpu::TextureFormat::Rgba8UnormSrgb,
        )?;
        g.queue.write_image_2d(&tex, &padded, padded_bpr, w, h);
        let view = tex.default_view();
        ov.overlay_tex = Some(tex);
        ov.overlay_view = Some(view);
        // Recreate bind group with new overlay view and existing height view
        let height_view = self.height_view.as_ref();
        ov.recreate_bind_group(&g.device, None, height_view, None, None)?;
        Ok(())
    }
}
