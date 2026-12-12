use crate::lighting::types::{ShadowSettings, ShadowTechnique};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

lighting_parameters! {
    "ShadowSettings" => PyShadowSettings [validate_with(to_native)](
        technique: &str = "PCF" => to_string,
        map_res: u32 = 2048,
        bias: f32 = 0.002,
        normal_bias: f32 = 0.5,
        softness: f32 = 1.25,
        pcss_blocker_radius: f32 = 0.03,
        pcss_filter_radius: f32 = 0.06,
        light_size: f32 = 0.25,
        moment_bias: f32 = 0.0005,
    )

    pub fn memory_mb(&self) -> PyResult<f64> {
        let settings = self.to_native()?;
        Ok(settings.memory_budget() as f64 / (1024.0 * 1024.0))
    }
}

impl PyShadowSettings {
    pub fn to_native(&self) -> PyResult<ShadowSettings> {
        let tech = match self.technique.as_str() {
            "Hard" => ShadowTechnique::Hard,
            "PCF" => ShadowTechnique::PCF,
            "PCSS" => ShadowTechnique::PCSS,
            "VSM" => ShadowTechnique::VSM,
            "EVSM" => ShadowTechnique::EVSM,
            "MSM" => ShadowTechnique::MSM,
            "CSM" => ShadowTechnique::CSM,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown shadow technique: {}",
                    self.technique
                )))
            }
        };

        validated_lighting_settings!(self => ShadowSettings {
            tech: tech.as_u32(),
            map_res, bias, normal_bias, softness, pcss_blocker_radius,
            pcss_filter_radius, light_size, moment_bias,
            _pad: [0.0; 3],
        })
    }
}
