impl Scene {
    pub(super) fn render_rgba_impl<'py>(
        &mut self,
        py: pyo3::Python<'py>,
    ) -> PyResult<Bound<'py, numpy::PyArray3<u8>>> {
        self.render_scene(SceneRenderOutput::Rgba, |scene, pixels| {
            let arr =
                Array3::from_shape_vec((scene.height as usize, scene.width as usize, 4), pixels)
                    .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
            Ok(arr.into_pyarray_bound(py))
        })
    }
}
