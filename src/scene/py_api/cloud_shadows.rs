use super::*;
use crate::core::{cloud_shadows::CloudShadowRenderer, clouds::CloudRenderer};

impl OptionalSceneRenderer for crate::core::cloud_shadows::CloudShadowRenderer {
    const DISABLED_MESSAGE: &'static str =
        "Cloud shadows not enabled. Call enable_cloud_shadows() first.";
}

impl Scene {
    fn update_cloud_renderers(
        &mut self,
        update_shadow: impl FnOnce(&mut CloudShadowRenderer),
        update_cloud: impl FnOnce(&mut CloudRenderer) -> PyResult<()>,
    ) -> PyResult<()> {
        reject_if!(self.cloud_shadow_renderer.is_none() && self.cloud_renderer.is_none() =>
            pyo3::exceptions::PyRuntimeError::new_err(
                "Clouds not enabled. Call enable_clouds() or enable_cloud_shadows() first.",
            ));
        apply_if!(let Some(renderer) = self.cloud_shadow_renderer.as_mut() => update_shadow(renderer));
        if let Some(renderer) = self.cloud_renderer.as_mut() {
            update_cloud(renderer)?;
            renderer.upload_uniforms(&self.gpu_generation.checked_lease()?.queue);
        }
        Ok(())
    }
}

scene_effect_methods! {
    cloud_shadow_renderer;
    // B7: Cloud Shadow API
    #[pyo3(text_signature = "($self, quality='medium')")]
    pub fn enable_cloud_shadows(&mut self, quality: Option<&str>) -> PyResult<()> {
        let _allocation_scope = self.allocation_owner.activate();
        let quality_enum = match quality.unwrap_or("medium") {
            "low" => crate::core::cloud_shadows::CloudShadowQuality::Low,
            "medium" => crate::core::cloud_shadows::CloudShadowQuality::Medium,
            "high" => crate::core::cloud_shadows::CloudShadowQuality::High,
            "ultra" => crate::core::cloud_shadows::CloudShadowQuality::Ultra,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Invalid quality '{other}'. Use 'low', 'medium', 'high', or 'ultra'"
                )))
            }
        };

        let g = self.gpu_generation.checked_lease()?;
        let renderer =
            crate::core::cloud_shadows::CloudShadowRenderer::new(&g.device, quality_enum)?;

        self.cloud_shadow_renderer = Some(renderer);
        self.cloud_shadows_enabled = true;
        self.bg3_cloud_shadows = None; // Will be created on first render
        Ok(())
    }

    #[pyo3(text_signature = "($self)")]
    pub fn disable_cloud_shadows(&mut self) {
        self.cloud_shadows_enabled = false;
    }

    #[pyo3(text_signature = "($self)")]
    pub fn is_cloud_shadows_enabled(&self) -> bool {
        self.cloud_shadows_enabled
    }

    #[pyo3(text_signature = "($self, speed_x, speed_y)")]
    update set_cloud_speed(speed_x: f32, speed_y: f32)
        => set_cloud_speed(glam::Vec2::new(speed_x, speed_y));

    #[pyo3(text_signature = "($self, scale)")]
    pub fn set_cloud_scale(&mut self, scale: f32) -> PyResult<()> {
        self.update_cloud_renderers(
            |shadow| shadow.set_cloud_scale(scale),
            |cloud| {
                cloud.set_scale(scale);
                Ok(())
            },
        )
    }

    #[pyo3(text_signature = "($self, density)")]
    pub fn set_cloud_density(&mut self, density: f32) -> PyResult<()> {
        self.update_cloud_renderers(
            |shadow| shadow.set_cloud_density(density),
            |cloud| {
                cloud.set_density(density);
                Ok(())
            },
        )
    }

    #[pyo3(text_signature = "($self, coverage)")]
    pub fn set_cloud_coverage(&mut self, coverage: f32) -> PyResult<()> {
        self.update_cloud_renderers(
            |shadow| shadow.set_cloud_coverage(coverage),
            |cloud| {
                cloud.set_coverage(coverage);
                Ok(())
            },
        )
    }

    #[pyo3(text_signature = "($self, intensity)")]
    update set_cloud_shadow_intensity(intensity: f32) => set_shadow_intensity(intensity);

    #[pyo3(text_signature = "($self, softness)")]
    update set_cloud_shadow_softness(softness: f32) => set_shadow_softness(softness);

    #[pyo3(text_signature = "($self, direction, strength)")]
    pub fn set_cloud_wind(&mut self, direction: f32, strength: f32) -> PyResult<()> {
        self.update_cloud_renderers(
            |shadow| shadow.set_wind(direction, strength),
            |cloud| {
                let dir_vec = glam::Vec2::new(direction.cos(), direction.sin());
                cloud.set_wind(dir_vec, strength);
                Ok(())
            },
        )
    }

    #[pyo3(text_signature = "($self, x, y, strength)")]
    pub fn set_cloud_wind_vector(&mut self, x: f32, y: f32, strength: f32) -> PyResult<()> {
        self.update_cloud_renderers(
            |shadow| {
                let angle = y.atan2(x);
                shadow.set_wind(angle, strength);
            },
            |cloud| {
                let wind_vec = glam::Vec2::new(x, y);
                cloud.set_wind(wind_vec, strength);
                Ok(())
            },
        )
    }

    #[pyo3(text_signature = "($self, frequency, amplitude)")]
    update set_cloud_noise_params(frequency: f32, amplitude: f32)
        => set_noise_params(frequency, amplitude);

    #[pyo3(text_signature = "($self, preset_name)")]
    pub fn set_cloud_animation_preset(&mut self, preset_name: &str) -> PyResult<()> {
        let preset_lower = preset_name.to_ascii_lowercase();
        self.update_cloud_renderers(
            |shadow| {
                let mapped = match preset_lower.as_str() {
                    "static" => "calm",
                    "gentle" => "calm",
                    "moderate" => "windy",
                    "stormy" => "stormy",
                    other => other,
                };
                let params = crate::core::cloud_shadows::utils::create_animation_preset(mapped);
                shadow.set_animation_params(params);
            },
            |cloud| {
                let preset_enum = match preset_lower.as_str() {
                    "static" => crate::core::clouds::CloudAnimationPreset::Static,
                    "gentle" | "calm" => crate::core::clouds::CloudAnimationPreset::Gentle,
                    "moderate" => crate::core::clouds::CloudAnimationPreset::Moderate,
                    "stormy" | "windy" => crate::core::clouds::CloudAnimationPreset::Stormy,
                    other => {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "Preset must be one of: static, gentle, moderate, stormy (got '{other}')"
                        )));
                    }
                };
                cloud.set_animation_preset(preset_enum);
                Ok(())
            },
        )
    }

    #[pyo3(text_signature = "($self, delta_time)")]
    pub fn update_cloud_animation(&mut self, delta_time: f32) -> PyResult<()> {
        self.update_cloud_renderers(
            |shadow| shadow.update(delta_time),
            |cloud| {
                cloud.update(delta_time);
                Ok(())
            },
        )
    }

    #[pyo3(text_signature = "($self, mode)")]
    update set_cloud_debug_mode(mode: u32) => set_debug_mode(mode);

    #[pyo3(text_signature = "($self, show)")]
    update set_cloud_show_clouds_only(show: bool) => set_show_clouds_only(show);

    #[pyo3(text_signature = "($self)")]
    pub fn get_cloud_params(&self) -> PyResult<(f32, f32, f32, f32)> {
        let renderer =
            require_renderer(self.cloud_shadow_renderer.as_ref())?;
        Ok(renderer.get_cloud_params())
    }
}
