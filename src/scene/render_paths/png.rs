impl Scene {
    pub(super) fn render_png_impl(&mut self, path: &std::path::Path) -> PyResult<()> {
        let pixels = self.render_pixels("scene.render_png", "scene-readback")?;
        let img = image::RgbaImage::from_raw(self.width, self.height, pixels)
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("Invalid image buffer"))?;
        img.save(path)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }
}
