use super::*;

impl OptionalSceneRenderer for crate::core::ground_plane::GroundPlaneRenderer {
    const DISABLED_MESSAGE: &'static str =
        "Ground plane not enabled. Call enable_ground_plane() first.";
}

scene_effect_methods! {
    ground_plane_renderer;
    // B10: Ground Plane (Raster) API
    #[pyo3(text_signature = "($self)")]
    pub fn enable_ground_plane(&mut self) -> PyResult<()> {
        let _allocation_scope = self.allocation_owner.activate();
        let g = self.gpu_generation.checked_lease()?;
        let renderer = crate::core::ground_plane::GroundPlaneRenderer::new(
            &g.device,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            Some(wgpu::TextureFormat::Depth32Float),
            1, // sample_count
        )?;

        self.ground_plane_renderer = Some(renderer);
        self.ground_plane_enabled = true;

        Ok(())
    }

    release_controls ground_plane_enabled, disable_ground_plane, is_ground_plane_enabled;

    #[pyo3(text_signature = "($self, mode)")]
    pub fn set_ground_plane_mode(&mut self, mode: &str) -> PyResult<()> {
        let renderer =
            require_renderer(self.ground_plane_renderer.as_mut())?;
        let mode_enum = match mode {
            "disabled" => crate::core::ground_plane::GroundPlaneMode::Disabled,
            "solid" => crate::core::ground_plane::GroundPlaneMode::Solid,
            "grid" => crate::core::ground_plane::GroundPlaneMode::Grid,
            "checkerboard" => crate::core::ground_plane::GroundPlaneMode::CheckerBoard,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Mode must be one of: 'disabled', 'solid', 'grid', 'checkerboard'",
                ))
            }
        };
        renderer.set_mode(mode_enum);
        Ok(())
    }

    #[pyo3(text_signature = "($self, height)")]
    update set_ground_plane_height(height: f32) => set_height(height);

    #[pyo3(text_signature = "($self, size)")]
    update set_ground_plane_size(size: f32) => set_size(size);

    #[pyo3(text_signature = "($self, major_spacing, minor_spacing)")]
    update set_ground_plane_grid_spacing(major_spacing: f32, minor_spacing: f32)
        => set_grid_spacing(major_spacing, minor_spacing);

    #[pyo3(text_signature = "($self, major_width, minor_width)")]
    update set_ground_plane_grid_width(major_width: f32, minor_width: f32)
        => set_grid_width(major_width, minor_width);

    #[pyo3(text_signature = "($self, r, g, b, alpha)")]
    update set_ground_plane_color(r: f32, g: f32, b: f32, alpha: f32)
        => set_albedo(glam::Vec3::new(r, g, b), alpha);

    #[pyo3(
        text_signature = "($self, major_r, major_g, major_b, major_alpha, minor_r, minor_g, minor_b, minor_alpha)"
    )]
    pub fn set_ground_plane_grid_colors(
        &mut self,
        major_r: f32,
        major_g: f32,
        major_b: f32,
        major_alpha: f32,
        minor_r: f32,
        minor_g: f32,
        minor_b: f32,
        minor_alpha: f32,
    ) -> PyResult<()> {
        let renderer =
            require_renderer(self.ground_plane_renderer.as_mut())?;
        let major_color = glam::Vec3::new(major_r, major_g, major_b);
        let minor_color = glam::Vec3::new(minor_r, minor_g, minor_b);
        renderer.set_grid_colors(major_color, major_alpha, minor_color, minor_alpha);
        Ok(())
    }

    #[pyo3(text_signature = "($self, z_bias)")]
    update set_ground_plane_z_bias(z_bias: f32) => set_z_bias(z_bias);

    #[pyo3(text_signature = "($self, preset)")]
    pub fn set_ground_plane_preset(&mut self, preset: &str) -> PyResult<()> {
        let renderer =
            require_renderer(self.ground_plane_renderer.as_mut())?;
        let params = match preset {
            "engineering" => crate::core::ground_plane::GroundPlaneParams::engineering_grid(),
            "architectural" => crate::core::ground_plane::GroundPlaneParams::architectural_grid(),
            "simple" => crate::core::ground_plane::GroundPlaneParams::simple_ground(),
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Preset must be one of: 'engineering', 'architectural', 'simple'",
                ))
            }
        };
        renderer.update_params(params);
        Ok(())
    }

    #[pyo3(text_signature = "($self)")]
    pub fn get_ground_plane_params(&self) -> PyResult<(f32, f32, f32, f32)> {
        let renderer =
            require_renderer(self.ground_plane_renderer.as_ref())?;
        Ok(renderer.get_params())
    }
}
