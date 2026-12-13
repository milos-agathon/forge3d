use crate::lighting::types::{SSAOSettings, SSGISettings, SSRSettings};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

lighting_parameters! {
    "SSAOSettings" => PySSAOSettings(
        radius: f32 = 0.5,
        intensity: f32 = 1.0,
        bias: f32 = 0.025,
        sample_count: u32 = 16,
        spiral_turns: f32 = 7.0,
        technique: &str = "SSAO" => to_string,
        blur_radius: u32 = 2,
        temporal_alpha: f32 = 0.0,
    )

    #[staticmethod]
    pub fn ssao(radius: f32, intensity: f32) -> PyResult<Self> {
        let settings = SSAOSettings::ssao(radius, intensity);
        Ok(Self::from_preset(settings, "SSAO"))
    }

    #[staticmethod]
    pub fn gtao(radius: f32, intensity: f32) -> PyResult<Self> {
        let settings = SSAOSettings::gtao(radius, intensity);
        Ok(Self::from_preset(settings, "GTAO"))
    }
}

impl PySSAOSettings {
    fn from_preset(settings: SSAOSettings, technique: &str) -> Self {
        record_fields! { Self;
            (from settings; radius, intensity, bias, sample_count, spiral_turns)
            (fields
                technique: technique.to_string(),
            )
            (from settings; blur_radius, temporal_alpha)
        }
    }

    pub fn to_native(&self) -> PyResult<SSAOSettings> {
        let technique = match self.technique.as_str() {
            "SSAO" => 0u32,
            "GTAO" => 1u32,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown SSAO technique: {}",
                    self.technique
                )))
            }
        };

        validated_lighting_settings!(self => SSAOSettings {
            radius, intensity, bias, sample_count, spiral_turns,
            technique: technique,
            blur_radius, temporal_alpha,
        })
    }
}

lighting_parameters! {
    "SSGISettings" => PySSGISettings(
        ray_steps: u32 = 24,
        ray_radius: f32 = 5.0,
        ray_thickness: f32 = 0.5,
        intensity: f32 = 1.0,
        temporal_alpha: f32 = 0.0,
        use_half_res: bool = true,
        ibl_fallback: f32 = 0.3,
    )
}

impl PySSGISettings {
    pub fn to_native(&self) -> PyResult<SSGISettings> {
        validated_lighting_settings!(self => SSGISettings {
            ray_steps, ray_radius, ray_thickness, intensity, temporal_alpha,
            use_half_res: u32::from(self.use_half_res),
            ibl_fallback,
            _pad: 0.0,
        })
    }
}

lighting_parameters! {
    "SSRSettings" => PySSRSettings(
        max_steps: u32 = 48,
        max_distance: f32 = 50.0,
        thickness: f32 = 0.5,
        stride: f32 = 1.0,
        intensity: f32 = 1.0,
        roughness_fade: f32 = 0.8,
        edge_fade: f32 = 0.1,
        temporal_alpha: f32 = 0.0,
    )
}

impl PySSRSettings {
    pub fn to_native(&self) -> PyResult<SSRSettings> {
        validated_lighting_settings!(self => SSRSettings {
            max_steps, max_distance, thickness, stride, intensity, roughness_fade,
            edge_fade, temporal_alpha,
        })
    }
}
