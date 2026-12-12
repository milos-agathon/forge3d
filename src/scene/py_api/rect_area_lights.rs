use super::*;

impl OptionalSceneRenderer for crate::core::ltc_area_lights::LTCRectAreaLightRenderer {
    const DISABLED_MESSAGE: &'static str =
        "LTC rect area lights not enabled. Call enable_ltc_rect_area_lights() first.";
}

scene_effect_methods! {
    ltc_area_lights_renderer;
    // B14: Rect Area Lights (LTC) API
    #[pyo3(text_signature = "($self, max_lights=16)")]
    pub fn enable_ltc_rect_area_lights(&mut self, max_lights: Option<usize>) -> PyResult<()> {
        let _allocation_scope = self.allocation_owner.activate();
        let g = self.gpu_generation.checked_lease()?;
        let max_lights = max_lights.unwrap_or(16);

        let renderer = crate::core::ltc_area_lights::LTCRectAreaLightRenderer::new(
            g.device.clone(),
            max_lights,
        )
        .map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!(
                "Failed to create LTC rect area light renderer: {e}"
            ))
        })?;

        self.ltc_area_lights_renderer = Some(renderer);
        self.ltc_area_lights_enabled = true;

        Ok(())
    }

    release_controls ltc_area_lights_enabled, disable_ltc_rect_area_lights, is_ltc_rect_area_lights_enabled;

    #[pyo3(text_signature = "($self, x, y, z, width, height, r, g, b, intensity)")]
    pub fn add_rect_area_light(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        width: f32,
        height: f32,
        r: f32,
        g: f32,
        b: f32,
        intensity: f32,
    ) -> PyResult<usize> {
        let renderer = require_renderer(self.ltc_area_lights_renderer.as_mut())?;
        let light = crate::core::ltc_area_lights::RectAreaLight::quad(
            glam::Vec3::new(x, y, z),
            width,
            height,
            glam::Vec3::new(r, g, b),
            intensity,
        );

        let light_id = renderer
            .add_light(light)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;

        Ok(light_id)
    }

    #[pyo3(
        text_signature = "($self, position, right_vec, up_vec, width, height, r, g, b, intensity, two_sided=False)"
    )]
    pub fn add_custom_rect_area_light(
        &mut self,
        position: (f32, f32, f32),
        right_vec: (f32, f32, f32),
        up_vec: (f32, f32, f32),
        width: f32,
        height: f32,
        r: f32,
        g: f32,
        b: f32,
        intensity: f32,
        two_sided: Option<bool>,
    ) -> PyResult<usize> {
        let renderer = require_renderer(self.ltc_area_lights_renderer.as_mut())?;
        let light = crate::core::ltc_area_lights::RectAreaLight::new(
            glam::Vec3::new(position.0, position.1, position.2),
            glam::Vec3::new(right_vec.0, right_vec.1, right_vec.2),
            glam::Vec3::new(up_vec.0, up_vec.1, up_vec.2),
            width,
            height,
            glam::Vec3::new(r, g, b),
            intensity,
            two_sided.unwrap_or(false),
        );

        let light_id = renderer
            .add_light(light)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;

        Ok(light_id)
    }

    #[pyo3(text_signature = "($self, light_id)")]
    pub fn remove_rect_area_light(&mut self, light_id: usize) -> PyResult<()> {
        let renderer = require_renderer(self.ltc_area_lights_renderer.as_mut())?;
        renderer
            .remove_light(light_id)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
        Ok(())
    }

    #[pyo3(text_signature = "($self, light_id, x, y, z, width, height, r, g, b, intensity)")]
    pub fn update_rect_area_light(
        &mut self,
        light_id: usize,
        x: f32,
        y: f32,
        z: f32,
        width: f32,
        height: f32,
        r: f32,
        g: f32,
        b: f32,
        intensity: f32,
    ) -> PyResult<()> {
        let renderer = require_renderer(self.ltc_area_lights_renderer.as_mut())?;
        let light = crate::core::ltc_area_lights::RectAreaLight::quad(
            glam::Vec3::new(x, y, z),
            width,
            height,
            glam::Vec3::new(r, g, b),
            intensity,
        );

        renderer
            .update_light(light_id, light)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;

        Ok(())
    }

    #[pyo3(text_signature = "($self)")]
    pub fn get_rect_area_light_count(&self) -> PyResult<usize> {
        let renderer = require_renderer(self.ltc_area_lights_renderer.as_ref())?;
        Ok(renderer.light_count())
    }

    #[pyo3(text_signature = "($self, intensity)")]
    update set_ltc_global_intensity(intensity: f32) => set_global_intensity(intensity);

    #[pyo3(text_signature = "($self, enabled)")]
    update set_ltc_approximation_enabled(enabled: bool) => set_ltc_enabled(enabled);

    #[pyo3(text_signature = "($self)")]
    pub fn get_ltc_uniforms(&self) -> PyResult<(u32, f32, bool)> {
        let renderer = require_renderer(self.ltc_area_lights_renderer.as_ref())?;
        let uniforms = renderer.uniforms();
        Ok((
            uniforms.light_count,
            uniforms.global_intensity,
            uniforms.enable_ltc > 0.5,
        ))
    }
}
