use super::*;
use crate::core::soft_light_radius::{
    SoftLightFalloffMode, SoftLightPreset, SoftLightRadiusRenderer,
};

fn light_disabled() -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(
        "Soft light radius not enabled. Call enable_soft_light_radius() first.",
    )
}

impl Scene {
    fn radius_light_mut(&mut self) -> PyResult<&mut SoftLightRadiusRenderer> {
        self.soft_light_radius_renderer
            .as_mut()
            .ok_or_else(light_disabled)
    }
}

#[cfg(feature = "extension-module")]
#[pymethods]
impl Scene {
    /// Add a radial light to the visible terrain before composing overlays.
    #[pyo3(text_signature = "($self)")]
    pub fn enable_soft_light_radius(&mut self) -> PyResult<()> {
        let _allocation_scope = self.allocation_owner.activate();
        let g = self.gpu_generation.checked_lease()?;
        self.soft_light_radius_renderer = Some(SoftLightRadiusRenderer::for_scene(
            &g.device,
            &self.normal_view,
            &self.ubo,
            self.sample_count,
            Default::default(),
        )?);
        Ok(())
    }

    #[pyo3(text_signature = "($self)")]
    pub fn disable_soft_light_radius(&mut self) {
        self.soft_light_radius_renderer = None;
    }

    #[pyo3(text_signature = "($self)")]
    pub fn is_soft_light_radius_enabled(&self) -> bool {
        self.soft_light_radius_renderer.is_some()
    }

    #[pyo3(text_signature = "($self, x, y, z)")]
    pub fn set_soft_light_position(&mut self, x: f32, y: f32, z: f32) -> PyResult<()> {
        self.radius_light_mut()?.set_light_position([x, y, z]);
        Ok(())
    }

    #[pyo3(text_signature = "($self, intensity)")]
    pub fn set_soft_light_intensity(&mut self, intensity: f32) -> PyResult<()> {
        self.radius_light_mut()?.set_light_intensity(intensity);
        Ok(())
    }

    #[pyo3(text_signature = "($self, r, g, b)")]
    pub fn set_soft_light_color(&mut self, r: f32, g: f32, b: f32) -> PyResult<()> {
        self.radius_light_mut()?.set_light_color([r, g, b]);
        Ok(())
    }

    #[pyo3(text_signature = "($self, radius)")]
    pub fn set_light_inner_radius(&mut self, radius: f32) -> PyResult<()> {
        self.radius_light_mut()?.set_inner_radius(radius);
        Ok(())
    }

    #[pyo3(text_signature = "($self, radius)")]
    pub fn set_light_outer_radius(&mut self, radius: f32) -> PyResult<()> {
        self.radius_light_mut()?.set_outer_radius(radius);
        Ok(())
    }

    #[pyo3(text_signature = "($self, exponent)")]
    pub fn set_light_falloff_exponent(&mut self, exponent: f32) -> PyResult<()> {
        self.radius_light_mut()?.set_falloff_exponent(exponent);
        Ok(())
    }

    #[pyo3(text_signature = "($self, softness)")]
    pub fn set_light_edge_softness(&mut self, softness: f32) -> PyResult<()> {
        self.radius_light_mut()?.set_edge_softness(softness);
        Ok(())
    }

    #[pyo3(text_signature = "($self, mode)")]
    pub fn set_light_falloff_mode(&mut self, mode: &str) -> PyResult<()> {
        let renderer = self.radius_light_mut()?;
        let mode_enum = match mode {
            "linear" => SoftLightFalloffMode::Linear,
            "quadratic" => SoftLightFalloffMode::Quadratic,
            "cubic" => SoftLightFalloffMode::Cubic,
            "exponential" => SoftLightFalloffMode::Exponential,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Mode must be one of: 'linear', 'quadratic', 'cubic', 'exponential'",
                ))
            }
        };
        renderer.set_falloff_mode(mode_enum);
        Ok(())
    }

    #[pyo3(text_signature = "($self, softness)")]
    pub fn set_light_shadow_softness(&mut self, softness: f32) -> PyResult<()> {
        self.radius_light_mut()?.set_shadow_softness(softness);
        Ok(())
    }

    #[pyo3(text_signature = "($self, preset)")]
    pub fn set_light_preset(&mut self, preset: &str) -> PyResult<()> {
        let renderer = self.radius_light_mut()?;
        let preset_enum = match preset {
            "spotlight" => SoftLightPreset::Spotlight,
            "area_light" => SoftLightPreset::AreaLight,
            "ambient_light" => SoftLightPreset::AmbientLight,
            "candle" => SoftLightPreset::Candle,
            "street_lamp" => SoftLightPreset::StreetLamp,
            _ => return Err(pyo3::exceptions::PyValueError::new_err(
                "Preset must be one of: 'spotlight', 'area_light', 'ambient_light', 'candle', 'street_lamp'"
            )),
        };
        renderer.apply_preset(preset_enum);
        Ok(())
    }

    #[pyo3(text_signature = "($self)")]
    pub fn get_light_effective_range(&self) -> PyResult<f32> {
        Ok(self
            .soft_light_radius_renderer
            .as_ref()
            .ok_or_else(light_disabled)?
            .effective_range())
    }

    #[pyo3(text_signature = "($self, x, y, z)")]
    pub fn light_affects_point(&self, x: f32, y: f32, z: f32) -> PyResult<bool> {
        Ok(self
            .soft_light_radius_renderer
            .as_ref()
            .ok_or_else(light_disabled)?
            .affects_point([x, y, z]))
    }
}
