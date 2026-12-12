use super::*;

impl OptionalSceneRenderer for crate::core::water_surface::WaterSurfaceRenderer {
    const DISABLED_MESSAGE: &'static str =
        "Water surface not enabled. Call enable_water_surface() first.";
}

scene_effect_methods! {
    water_surface_renderer;
    // B11: Water Surface Color Toggle API
    #[pyo3(text_signature = "($self)")]
    pub fn enable_water_surface(&mut self) -> PyResult<()> {
        let _allocation_scope = self.allocation_owner.activate();
        let g = self.gpu_generation.checked_lease()?;
        let renderer = crate::core::water_surface::WaterSurfaceRenderer::new(
            &g.device,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            Some(wgpu::TextureFormat::Depth32Float),
            1,
        )?;

        self.water_surface_renderer = Some(renderer);
        self.water_surface_enabled = true;

        Ok(())
    }

    release_controls water_surface_enabled, disable_water_surface, is_water_surface_enabled;

    #[pyo3(text_signature = "($self, mode)")]
    pub fn set_water_surface_mode(&mut self, mode: &str) -> PyResult<()> {
        let renderer =
            require_renderer(self.water_surface_renderer.as_mut())?;
        let mode_enum = match mode {
            "disabled" => crate::core::water_surface::WaterSurfaceMode::Disabled,
            "transparent" => crate::core::water_surface::WaterSurfaceMode::Transparent,
            "reflective" => crate::core::water_surface::WaterSurfaceMode::Reflective,
            "animated" => crate::core::water_surface::WaterSurfaceMode::Animated,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Mode must be one of: 'disabled', 'transparent', 'reflective', 'animated'",
                ))
            }
        };
        renderer.set_mode(mode_enum);
        Ok(())
    }

    #[pyo3(text_signature = "($self, height)")]
    update set_water_surface_height(height: f32) => set_height(height);

    #[pyo3(text_signature = "($self, size)")]
    update set_water_surface_size(size: f32) => set_size(size);

    #[pyo3(text_signature = "($self, r, g, b)")]
    update set_water_base_color(r: f32, g: f32, b: f32) => set_base_color(glam::Vec3::new(r, g, b));

    #[pyo3(text_signature = "($self, hue_shift)")]
    update set_water_hue_shift(hue_shift: f32) => set_hue_shift(hue_shift);

    #[pyo3(text_signature = "($self, r, g, b, strength)")]
    update set_water_tint(r: f32, g: f32, b: f32, strength: f32)
        => set_tint(glam::Vec3::new(r, g, b), strength);

    #[pyo3(text_signature = "($self, alpha)")]
    update set_water_alpha(alpha: f32) => set_alpha(alpha);

    #[pyo3(text_signature = "($self, amplitude, frequency, speed)")]
    update set_water_wave_params(amplitude: f32, frequency: f32, speed: f32)
        => set_wave_params(amplitude, frequency, speed);

    #[pyo3(text_signature = "($self, direction_x, direction_y)")]
    update set_water_flow_direction(direction_x: f32, direction_y: f32)
        => set_flow_direction(glam::Vec2::new(direction_x, direction_y));

    #[pyo3(
        text_signature = "($self, reflection_strength, refraction_strength, fresnel_power, roughness)"
    )]
    update set_water_lighting_params(reflection_strength: f32, refraction_strength: f32, fresnel_power: f32, roughness: f32)
        => set_lighting_params(reflection_strength, refraction_strength, fresnel_power, roughness);

    #[pyo3(text_signature = "($self, preset)")]
    pub fn set_water_preset(&mut self, preset: &str) -> PyResult<()> {
        let renderer =
            require_renderer(self.water_surface_renderer.as_mut())?;
        let params = match preset {
            "ocean" => crate::core::water_surface::WaterSurfaceRenderer::create_ocean_water(),
            "lake" => crate::core::water_surface::WaterSurfaceRenderer::create_lake_water(),
            "river" => crate::core::water_surface::WaterSurfaceRenderer::create_river_water(),
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Preset must be one of: 'ocean', 'lake', 'river'",
                ))
            }
        };
        renderer.update_params(params);
        Ok(())
    }

    #[pyo3(text_signature = "($self, delta_time)")]
    update update_water_animation(delta_time: f32) => update(delta_time);

    #[pyo3(text_signature = "($self)")]
    pub fn get_water_surface_params(&self) -> PyResult<(f32, f32, f32, f32)> {
        let renderer =
            require_renderer(self.water_surface_renderer.as_ref())?;
        Ok(renderer.get_params())
    }
}
