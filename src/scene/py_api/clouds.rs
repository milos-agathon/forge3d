use super::*;

impl OptionalSceneRenderer for crate::core::clouds::CloudRenderer {
    const DISABLED_MESSAGE: &'static str = "Clouds not enabled. Call enable_clouds() first.";
}

scene_effect_methods! {
    cloud_renderer;
    // B8: Realtime Clouds API
    #[pyo3(text_signature = "($self, quality='medium')")]
    pub fn enable_clouds(&mut self, quality: Option<&str>) -> PyResult<()> {
        let _allocation_scope = self.allocation_owner.activate();
        let quality_enum = match quality.unwrap_or("medium") {
            "low" => crate::core::clouds::CloudQuality::Low,
            "medium" => crate::core::clouds::CloudQuality::Medium,
            "high" => crate::core::clouds::CloudQuality::High,
            "ultra" => crate::core::clouds::CloudQuality::Ultra,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Quality must be one of: 'low', 'medium', 'high', 'ultra'",
                ))
            }
        };

        let g = self.gpu_generation.checked_lease()?;
        let mut renderer = crate::core::clouds::CloudRenderer::new(
            &g.device,
            TEXTURE_FORMAT,
            1, // clouds render against resolved color buffer
        )?;
        renderer.set_quality(quality_enum);
        renderer
            .prepare_frame(&g.device, &g.queue)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e))?;
        renderer.upload_uniforms(&g.queue);
        renderer.set_enabled(true);

        self.cloud_renderer = Some(renderer);
        self.clouds_enabled = true;

        Ok(())
    }

    release_controls clouds_enabled, disable_clouds, is_clouds_enabled;

    #[pyo3(text_signature = "($self, density)")]
    update set_realtime_cloud_density(density: f32) => set_density(density);

    #[pyo3(text_signature = "($self, coverage)")]
    update set_realtime_cloud_coverage(coverage: f32) => set_coverage(coverage);

    #[pyo3(text_signature = "($self, scale)")]
    update set_realtime_cloud_scale(scale: f32) => set_scale(scale);

    #[pyo3(text_signature = "($self, direction_x, direction_y, strength)")]
    pub fn set_realtime_cloud_wind(
        &mut self,
        direction_x: f32,
        direction_y: f32,
        strength: f32,
    ) -> PyResult<()> {
        let renderer = require_renderer(self.cloud_renderer.as_mut())?;
        let direction = glam::Vec2::new(direction_x, direction_y);
        renderer.set_wind(direction, strength);
        Ok(())
    }

    #[pyo3(text_signature = "($self, preset)")]
    pub fn set_realtime_cloud_animation_preset(&mut self, preset: &str) -> PyResult<()> {
        let renderer = require_renderer(self.cloud_renderer.as_mut())?;
        let preset_enum = match preset {
            "static" => crate::core::clouds::CloudAnimationPreset::Static,
            "gentle" => crate::core::clouds::CloudAnimationPreset::Gentle,
            "moderate" => crate::core::clouds::CloudAnimationPreset::Moderate,
            "stormy" => crate::core::clouds::CloudAnimationPreset::Stormy,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Preset must be one of: 'static', 'gentle', 'moderate', 'stormy'",
                ))
            }
        };
        renderer.set_animation_preset(preset_enum);
        Ok(())
    }

    #[pyo3(text_signature = "($self, mode)")]
    pub fn set_cloud_render_mode(&mut self, mode: &str) -> PyResult<()> {
        let renderer = require_renderer(self.cloud_renderer.as_mut())?;
        let mode_enum = match mode {
            "billboard" => crate::core::clouds::CloudRenderMode::Billboard,
            "volumetric" => crate::core::clouds::CloudRenderMode::Volumetric,
            "hybrid" => crate::core::clouds::CloudRenderMode::Hybrid,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Mode must be one of: 'billboard', 'volumetric', 'hybrid'",
                ))
            }
        };
        renderer.set_render_mode(mode_enum);
        Ok(())
    }

    #[pyo3(text_signature = "($self, delta_time)")]
    update update_realtime_cloud_animation(delta_time: f32) => update(delta_time);

    #[pyo3(text_signature = "($self)")]
    pub fn get_clouds_params(&self) -> PyResult<(f32, f32, f32, f32)> {
        if let Some(ref renderer) = self.cloud_renderer {
            Ok(renderer.get_params())
        } else if let Some(ref renderer) = self.cloud_shadow_renderer {
            Ok(renderer.get_cloud_params())
        } else {
            Err(pyo3::exceptions::PyRuntimeError::new_err(
                "Clouds not enabled. Call enable_clouds() or enable_cloud_shadows() first.",
            ))
        }
    }
}
