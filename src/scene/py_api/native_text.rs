use super::*;

super::super::text_upload::native_text_methods! {
    Scene {
        // -----------------------------
        // D: Native text overlay APIs
        // -----------------------------
        #[pyo3(text_signature = "($self)")]
        pub fn enable_native_text(&mut self) -> PyResult<()> {
            self.set_native_text_enabled(true)
        }

        #[pyo3(text_signature = "($self)")]
        pub fn disable_native_text(&mut self) -> PyResult<()> {
            self.set_native_text_enabled(false)
        }

        #[pyo3(text_signature = "($self, alpha)")]
        pub fn set_native_text_alpha(&mut self, alpha: f32) -> PyResult<()> {
            self.text_overlay_alpha = alpha.clamp(0.0, 1.0);
            if let Some(ref mut tr) = self.text_overlay_renderer {
                tr.set_alpha(self.text_overlay_alpha);
                let g = self.gpu_generation.checked_lease()?;
                tr.upload_uniforms(&g.queue);
            }
            Ok(())
        }

        #[pyo3(text_signature = "($self, x, y, w, h, r, g, b, a)")]
        pub fn add_native_text_rect(
            &mut self,
            x: f32,
            y: f32,
            w: f32,
            h: f32,
            r: f32,
            g: f32,
            b: f32,
            a: f32,
        ) -> PyResult<()> {
            self.add_native_text_rect_uv(x, y, w, h, 0.0, 0.0, 1.0, 1.0, r, g, b, a)
        }

        #[pyo3(text_signature = "($self)")]
        pub fn begin_native_text_label(&mut self) -> PyResult<()> {
            let start = self.text_instances.len();
            if self.text_label_starts.last() != Some(&start) {
                self.text_label_starts.push(start);
            }
            Ok(())
        }

        #[pyo3(text_signature = "($self)")]
        pub fn clear_native_text(&mut self) -> PyResult<()> {
            self.text_instances.clear();
            self.text_label_starts.clear();
            if let Some(ref mut tr) = self.text_overlay_renderer {
                tr.instance_count = 0;
            }
            Ok(())
        }

        #[pyo3(text_signature = "($self, x, y, w, h, u0, v0, u1, v1, r, g, b, a)")]
        pub fn add_native_text_rect_uv(
            &mut self,
            x: f32,
            y: f32,
            w: f32,
            h: f32,
            u0: f32,
            v0: f32,
            u1: f32,
            v1: f32,
            r: f32,
            g: f32,
            b: f32,
            a: f32,
        ) -> PyResult<()> {
            self.text_instances
                .push(super::super::text_upload::glyph_instance(
                    [x, y, w, h],
                    [u0, v0, u1, v1],
                    [r, g, b, a],
                    [0.0; 4],
                    0.0,
                    0.0,
                )?);
            Ok(())
        }
    }
    @glyph add_native_text_rect_uv_halo_py, |self| false;

    #[pyo3(name = "set_native_text_atlas", signature = (atlas, channels = None, smoothing = None, *, px_range = 8.0))]
    fn set_native_text_atlas_py(
        &mut self,
        atlas: &pyo3::PyAny,
        channels: Option<u32>,
        smoothing: Option<f32>,
        px_range: f32,
    ) -> PyResult<()> {
        let gpu = self.gpu_generation.checked_lease()?;
        super::super::text_upload::upload_atlas(
            &gpu,
            &self.allocation_owner,
            self.text_overlay_renderer.as_mut(),
            atlas,
            channels,
            smoothing,
            px_range,
        )
    }
}

impl Scene {
    fn set_native_text_enabled(&mut self, enabled: bool) -> PyResult<()> {
        self.text_overlay_enabled = enabled;
        if let Some(ref mut tr) = self.text_overlay_renderer {
            tr.set_enabled(enabled);
            let g = self.gpu_generation.checked_lease()?;
            tr.upload_uniforms(&g.queue);
        }
        Ok(())
    }

    /// Preserve the existing Rust entry point; Python additionally carries the
    /// baker's distance range for the opt-in RGBA union renderer.
    pub fn set_native_text_atlas(
        &mut self,
        atlas: &pyo3::PyAny,
        channels: Option<u32>,
        smoothing: Option<f32>,
    ) -> PyResult<()> {
        self.set_native_text_atlas_py(atlas, channels, smoothing, 8.0)
    }

    /// Preserve the existing Rust call signature; Python also accepts rotation.
    #[allow(clippy::too_many_arguments)]
    pub fn add_native_text_rect_uv_halo(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        u0: f32,
        v0: f32,
        u1: f32,
        v1: f32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
        halo_r: f32,
        halo_g: f32,
        halo_b: f32,
        halo_a: f32,
        halo_width: f32,
    ) -> PyResult<()> {
        self.add_native_text_rect_uv_halo_py(
            x, y, w, h, u0, v0, u1, v1, r, g, b, a, halo_r, halo_g, halo_b, halo_a, halo_width, 0.0,
        )
    }
}
