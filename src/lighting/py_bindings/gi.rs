use crate::lighting::types::{GiSettings, GiTechnique};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

lighting_parameters! {
    "GiSettings" => PyGiSettings(
        technique: &str = "IBL" => to_string,
        ibl_intensity: f32 = 1.0,
        ibl_rotation: f32 = 0.0,
    )
}

impl PyGiSettings {
    pub fn to_native(&self) -> PyResult<GiSettings> {
        let tech = match self.technique.as_str() {
            "None" => GiTechnique::None,
            "IBL" => GiTechnique::Ibl,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown GI technique: {}",
                    self.technique
                )))
            }
        };

        Ok(GiSettings {
            tech: tech.as_u32(),
            ibl_intensity: self.ibl_intensity,
            ibl_rotation_deg: self.ibl_rotation,
            _pad: 0.0,
        })
    }
}
