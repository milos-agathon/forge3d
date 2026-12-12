use super::*;

impl OptionalSceneRenderer for crate::core::soft_light_radius::SoftLightRadiusRenderer {
    const DISABLED_MESSAGE: &'static str =
        "Soft light radius not enabled. Call enable_soft_light_radius() first.";
}

scene_effect_methods! {
    soft_light_radius_renderer;
    // B12: Soft Light Radius (Raster) API
    #[pyo3(text_signature = "($self)")]
    pub fn enable_soft_light_radius(&mut self) -> PyResult<()> {
        let _allocation_scope = self.allocation_owner.activate();
        let g = self.gpu_generation.checked_lease()?;
        let renderer = crate::core::soft_light_radius::SoftLightRadiusRenderer::new(&g.device)?;

        self.soft_light_radius_renderer = Some(renderer);
        self.soft_light_radius_enabled = true;

        Ok(())
    }

    release_controls soft_light_radius_enabled, disable_soft_light_radius, is_soft_light_radius_enabled;

    #[pyo3(text_signature = "($self, x, y, z)")]
    update set_soft_light_position(x: f32, y: f32, z: f32) => set_light_position([x, y, z]);

    #[pyo3(text_signature = "($self, intensity)")]
    update set_soft_light_intensity(intensity: f32) => set_light_intensity(intensity);

    #[pyo3(text_signature = "($self, r, g, b)")]
    update set_soft_light_color(r: f32, g: f32, b: f32) => set_light_color([r, g, b]);

    #[pyo3(text_signature = "($self, radius)")]
    update set_light_inner_radius(radius: f32) => set_inner_radius(radius);

    #[pyo3(text_signature = "($self, radius)")]
    update set_light_outer_radius(radius: f32) => set_outer_radius(radius);

    #[pyo3(text_signature = "($self, exponent)")]
    update set_light_falloff_exponent(exponent: f32) => set_falloff_exponent(exponent);

    #[pyo3(text_signature = "($self, softness)")]
    update set_light_edge_softness(softness: f32) => set_edge_softness(softness);

    #[pyo3(text_signature = "($self, mode)")]
    pub fn set_light_falloff_mode(&mut self, mode: &str) -> PyResult<()> {
        let renderer = require_renderer(self.soft_light_radius_renderer.as_mut())?;
        let mode_enum = match mode {
            "linear" => crate::core::soft_light_radius::SoftLightFalloffMode::Linear,
            "quadratic" => crate::core::soft_light_radius::SoftLightFalloffMode::Quadratic,
            "cubic" => crate::core::soft_light_radius::SoftLightFalloffMode::Cubic,
            "exponential" => crate::core::soft_light_radius::SoftLightFalloffMode::Exponential,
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
    update set_light_shadow_softness(softness: f32) => set_shadow_softness(softness);

    #[pyo3(text_signature = "($self, preset)")]
    pub fn set_light_preset(&mut self, preset: &str) -> PyResult<()> {
        let renderer = require_renderer(self.soft_light_radius_renderer.as_mut())?;
        let preset_enum = match preset {
            "spotlight" => crate::core::soft_light_radius::SoftLightPreset::Spotlight,
            "area_light" => crate::core::soft_light_radius::SoftLightPreset::AreaLight,
            "ambient_light" => crate::core::soft_light_radius::SoftLightPreset::AmbientLight,
            "candle" => crate::core::soft_light_radius::SoftLightPreset::Candle,
            "street_lamp" => crate::core::soft_light_radius::SoftLightPreset::StreetLamp,
            _ => return Err(pyo3::exceptions::PyValueError::new_err(
                "Preset must be one of: 'spotlight', 'area_light', 'ambient_light', 'candle', 'street_lamp'"
            )),
        };
        renderer.apply_preset(preset_enum);
        Ok(())
    }

    #[pyo3(text_signature = "($self)")]
    pub fn get_light_effective_range(&self) -> PyResult<f32> {
        let renderer = require_renderer(self.soft_light_radius_renderer.as_ref())?;
        Ok(renderer.effective_range())
    }

    #[pyo3(text_signature = "($self, x, y, z)")]
    pub fn light_affects_point(&self, x: f32, y: f32, z: f32) -> PyResult<bool> {
        let renderer = require_renderer(self.soft_light_radius_renderer.as_ref())?;
        Ok(renderer.affects_point([x, y, z]))
    }
}
