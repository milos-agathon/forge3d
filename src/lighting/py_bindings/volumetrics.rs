use crate::lighting::types::{VolumetricPhase, VolumetricSettings};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

lighting_parameters! {
    "VolumetricSettings" => PyVolumetricSettings(
        density: f32 = 0.015,
        height_falloff: f32 = 0.1,
        phase_g: f32 = 0.7,
        max_steps: u32 = 48,
        start_distance: f32 = 0.1,
        max_distance: f32 = 100.0,
        absorption: f32 = 0.5,
        sun_intensity: f32 = 1.0,
        scattering_color: [f32; 3] = [1.0, 1.0, 1.0],
        temporal_alpha: f32 = 0.0,
        ambient_color: [f32; 3] = [0.3, 0.4, 0.5],
        use_shadows: bool = true,
        jitter_strength: f32 = 0.5,
        phase_function: &str = "hg" => to_string,
    )

    #[staticmethod]
    pub fn with_god_rays(density: f32, phase_g: f32) -> PyResult<Self> {
        let settings = VolumetricSettings::with_god_rays(density, phase_g);
        Ok(Self::from_preset(settings, "hg"))
    }

    #[staticmethod]
    pub fn uniform_fog(density: f32) -> PyResult<Self> {
        let fog = VolumetricSettings {
            max_steps: 32,
            ..VolumetricSettings::uniform_fog(density)
        };
        Ok(Self::from_preset(fog, "isotropic"))
    }
}

impl PyVolumetricSettings {
    fn from_preset(settings: VolumetricSettings, phase_function: &str) -> Self {
        record_fields! { Self;
            (from settings;
                density, height_falloff, phase_g, max_steps, start_distance, max_distance,
                absorption, sun_intensity, scattering_color, temporal_alpha, ambient_color,
            )
            (fields
                use_shadows: settings.use_shadows != 0,
                jitter_strength: settings.jitter_strength,
                phase_function: phase_function.to_string(),
            )
        }
    }

    pub fn to_native(&self) -> PyResult<VolumetricSettings> {
        let phase_function = VolumetricPhase::from_name(&self.phase_function)
            .ok_or_else(|| {
                PyValueError::new_err(format!("Unknown phase function: {}", self.phase_function))
            })?
            .as_u32();

        validated_lighting_settings!(self => VolumetricSettings {
            density, height_falloff, phase_g, max_steps, start_distance, max_distance,
            absorption, sun_intensity, scattering_color, temporal_alpha, ambient_color,
            use_shadows: u32::from(self.use_shadows),
            jitter_strength,
            phase_function: phase_function,
            _pad: [0.0; 2],
        })
    }
}
