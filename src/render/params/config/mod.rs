use super::atmosphere::{AtmosphereParams, SkyModel, VolumetricPhase};
use super::gi::{GiMode, GiParams};
use super::lights::{LightType, LightingParams};
use super::shading::{BrdfModel, ShadingParams};
use super::shadows::{ShadowParams, ShadowTechnique};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, thiserror::Error)]
#[error("RendererConfig validation failed: {message}")]
pub struct ConfigError {
    message: String,
}

impl ConfigError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct RendererConfig {
    #[serde(default)]
    pub lighting: LightingParams,
    #[serde(default)]
    pub shading: ShadingParams,
    #[serde(default)]
    pub shadows: ShadowParams,
    #[serde(default)]
    pub gi: GiParams,
    #[serde(default)]
    pub atmosphere: AtmosphereParams,
    #[serde(default)]
    pub brdf_override: Option<BrdfModel>,
}

impl RendererConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (index, light) in self.lighting.lights.iter().enumerate() {
            let label = format!("lights[{index}]");
            match light.light_type {
                LightType::Directional => {
                    reject_if!(light.direction.is_none() =>
                        ConfigError::new(format!("{label}.direction required for directional lights")));
                }
                LightType::Point | LightType::Spot | LightType::AreaRect | LightType::AreaDisk => {
                    reject_if!(light.position.is_none() =>
                        ConfigError::new(format!("{label}.position required for positional lights")));
                }
                LightType::AreaSphere => {
                    reject_if!(light.position.is_none() =>
                        ConfigError::new(format!("{label}.position required for area-sphere lights")));
                }
                LightType::Environment => {
                    reject_if!(light.hdr_path.is_none() && self.atmosphere.hdr_path.is_none() =>
                        ConfigError::new(format!(
                            "{label}.hdr_path required for environment lights unless atmosphere.hdr_path is set"
                        )));
                }
            }

            if let Some(cone) = light.cone_angle {
                reject_if!(!(0.0..=180.0).contains(&cone) =>
                    ConfigError::new(format!("{label}.cone_angle must be within [0, 180] degrees")));
            }

            if let Some(extent) = light.area_extent {
                reject_if!(extent[0] <= 0.0 || extent[1] <= 0.0 =>
                    ConfigError::new(format!("{label}.area_extent entries must be positive")));
            }
        }

        if self.shadows.enabled {
            reject_if! {
                via ConfigError::new;
                self.shadows.map_size == 0 =>
                    "shadows.map_size must be greater than zero when shadows are enabled",
                !self.shadows.is_power_of_two_map() =>
                    "shadows.map_size must be a power of two when shadows are enabled",
                matches!(
                        self.shadows.technique,
                        ShadowTechnique::Pcss
                            | ShadowTechnique::Pcf
                            | ShadowTechnique::Vsm
                            | ShadowTechnique::Evsm
                            | ShadowTechnique::Msm
                            | ShadowTechnique::Csm
                    ) && self.shadows.map_size < 256 =>
                    "shadows.map_size should be at least 256 for filtered techniques",
                self.shadows.cascades == 0 || self.shadows.cascades > 4 =>
                    "shadows.cascades must be within [1, 4]",
                matches!(self.shadows.technique, ShadowTechnique::Csm) && self.shadows.cascades < 2 =>
                    "shadows.cascades must be >= 2 when using cascaded shadow maps",
            }
            if matches!(self.shadows.technique, ShadowTechnique::Pcss) {
                reject_if! {
                    via ConfigError::new;
                    self.shadows.pcss_blocker_radius < 0.0 =>
                        "shadows.pcss_blocker_radius must be non-negative",
                    self.shadows.pcss_filter_radius < 0.0 =>
                        "shadows.pcss_filter_radius must be non-negative",
                    self.shadows.light_size <= 0.0 => "shadows.light_size must be positive for PCSS",
                }
            }
            reject_if!(self.shadows.requires_moments() && self.shadows.moment_bias <= 0.0 =>
                ConfigError::new("shadows.moment_bias must be positive for moment-based techniques"));
            let max_bytes = 256 * 1024 * 1024;
            reject_if!(self.shadows.atlas_memory_bytes() > max_bytes =>
                ConfigError::new("shadow atlas exceeds 256 MiB budget; reduce cascades or resolution"));
        }

        if self.atmosphere.enabled && matches!(self.atmosphere.sky, SkyModel::Hdri) {
            reject_if!(self.atmosphere.hdr_path.is_none()
                && !self.lighting.lights.iter().any(|light| {
                    light.light_type == LightType::Environment && light.hdr_path.is_some()
                }) => ConfigError::new(
                "atmosphere.sky=hdri requires atmosphere.hdr_path or an environment light with hdr_path",
            ));
        }

        if let Some(vol) = &self.atmosphere.volumetric {
            reject_if!(vol.density < 0.0 =>
                ConfigError::new("atmosphere.volumetric.density must be non-negative"));
            reject_if!(matches!(vol.phase, VolumetricPhase::HenyeyGreenstein)
                && !(-0.999..=0.999).contains(&vol.anisotropy) => ConfigError::new(
                "atmosphere.volumetric.anisotropy must be within [-0.999, 0.999] for Henyey-Greenstein",
            ));
        }

        for mode in &self.gi.modes {
            reject_if!(matches!(mode, GiMode::Ibl)
                && !self
                    .lighting
                    .lights
                    .iter()
                    .any(|light| light.light_type == LightType::Environment)
                && self.atmosphere.hdr_path.is_none() => ConfigError::new(
                "gi mode 'ibl' requires either an environment light or atmosphere.hdr_path",
            ));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests;
