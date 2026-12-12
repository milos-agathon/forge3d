impl Scene {
    pub(super) fn render_png_impl(&mut self, path: &PathBuf) -> PyResult<()> {
        self.render_scene(SceneRenderOutput::Png, |scene, pixels| {
            let img = image::RgbaImage::from_raw(scene.width, scene.height, pixels)
                .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("Invalid image buffer"))?;
            img.save(path).map_err(crate::core::error::runtime_error)?;
            Ok(())
        })
    }
}
