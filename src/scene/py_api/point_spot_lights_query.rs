use super::point_spot_lights_core::require_light;
use super::*;

#[pymethods]
impl Scene {
    pub fn get_light_count(&self) -> PyResult<usize> {
        let renderer = require_renderer(self.point_spot_lights_renderer.as_ref())?;
        Ok(renderer.light_count())
    }

    #[pyo3(text_signature = "($self, light_id, x, y, z)")]
    pub fn check_light_affects_point(
        &self,
        light_id: u32,
        x: f32,
        y: f32,
        z: f32,
    ) -> PyResult<bool> {
        let renderer = require_renderer(self.point_spot_lights_renderer.as_ref())?;
        let light = require_light(renderer.get_light(light_id), light_id)?;
        Ok(light.affects_point([x, y, z]))
    }
}
