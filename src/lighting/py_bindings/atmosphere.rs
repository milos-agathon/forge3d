use crate::lighting::types::Atmosphere;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

lighting_parameters! {
    "Atmosphere" => PyAtmosphere(
        fog_density: f32 = 0.0,
        exposure: f32 = 1.0,
        sky_model: &str = "Off" => to_string,
    )
}

impl PyAtmosphere {
    pub fn to_native(&self) -> PyResult<Atmosphere> {
        let sky = match self.sky_model.as_str() {
            "Off" => 0u32,
            "Preetham" => 1u32,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown sky model: {}",
                    self.sky_model
                )))
            }
        };

        Ok(Atmosphere {
            fog_density: self.fog_density,
            exposure: self.exposure,
            sky_model: sky,
            _pad: 0.0,
        })
    }
}
