use crate::lighting::types::{SkyModel, SkySettings};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

lighting_parameters! {
    "SkySettings" => PySkySettings(
        sun_direction: [f32; 3] = [0.3, 0.8, 0.5],
        turbidity: f32 = 2.5,
        ground_albedo: f32 = 0.2,
        model: &str = "hosek-wilkie" => to_string,
        sun_intensity: f32 = 20.0,
        exposure: f32 = 1.0,
    )

    #[staticmethod]
    pub fn preetham(turbidity: f32, ground_albedo: f32) -> PyResult<Self> {
        let settings = SkySettings::preetham(turbidity, ground_albedo);
        Ok(Self::from_preset(settings, "preetham"))
    }

    #[staticmethod]
    pub fn hosek_wilkie(turbidity: f32, ground_albedo: f32) -> PyResult<Self> {
        let settings = SkySettings::hosek_wilkie(turbidity, ground_albedo);
        Ok(Self::from_preset(settings, "hosek-wilkie"))
    }

    pub fn with_sun_angles(&mut self, azimuth_deg: f32, elevation_deg: f32) {
        let az_rad = azimuth_deg.to_radians();
        let el_rad = elevation_deg.to_radians();
        self.sun_direction = [
            el_rad.cos() * az_rad.sin(),
            el_rad.sin(),
            el_rad.cos() * az_rad.cos(),
        ];
    }
}

impl PySkySettings {
    fn from_preset(settings: SkySettings, model: &str) -> Self {
        record_fields! { Self;
            (from settings; sun_direction, turbidity, ground_albedo)
            (fields
                model: model.to_string(),
            )
            (from settings; sun_intensity, exposure)
        }
    }

    pub fn to_native(&self) -> PyResult<SkySettings> {
        let model = SkyModel::from_name(&self.model)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown sky model: {}", self.model)))?
            .as_u32();

        validated_lighting_settings!(self => SkySettings {
            sun_direction, turbidity, ground_albedo,
            model: model,
            sun_intensity, exposure,
            _pad: [0.0; 4],
        })
    }
}
