use super::common::normalize_key;
use serde::{Deserialize, Serialize};
use std::str::FromStr;

render_parameter_enum! {
    pub enum SkyModel {
        HosekWilkie => "hosek-wilkie" | "hosekwilkie",
        Preetham => "preetham",
        Hdri => "hdri" | "environment" | "envmap",
    }
    error "unknown sky model"
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VolumetricMode {
    Raymarch,
    Froxels,
}

impl FromStr for VolumetricMode {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let key = normalize_key(value);
        Ok(match key.as_str() {
            "raymarch" | "rm" | "0" => Self::Raymarch,
            "froxels" | "fx" | "1" => Self::Froxels,
            _ => return Err("unknown volumetric mode"),
        })
    }
}

render_parameter_enum! {
    pub enum VolumetricPhase {
        Isotropic => "isotropic",
        #[serde(rename = "henyey-greenstein")]
        HenyeyGreenstein => "henyey-greenstein" | "henyeygreenstein" | "hg",
    }
    error "unknown volumetric phase"
}

settings_with_defaults! {
    #[derive(Clone, Debug, Serialize, Deserialize)]
    #[serde(default)]
    pub struct VolumetricParams {
        pub density: f32 = 0.02,
        pub phase: VolumetricPhase = VolumetricPhase::Isotropic,
        pub anisotropy: f32 = 0.0,
        pub mode: VolumetricMode = VolumetricMode::Raymarch,
        pub height_falloff: f32 = 0.0,
        pub max_steps: u32 = 64,
        pub start_distance: f32 = 0.0,
        pub max_distance: f32 = 1000.0,
        pub absorption: f32 = 0.0,
        pub scattering_color: [f32; 3] = [1.0, 1.0, 1.0],
        pub ambient_color: [f32; 3] = [0.0, 0.0, 0.0],
        pub temporal_alpha: f32 = 0.2,
        pub use_shadows: bool = false,
        pub jitter_strength: f32 = 0.25,
    }
}

settings_with_defaults! {
    #[derive(Clone, Debug, Serialize, Deserialize)]
    #[serde(default)]
    pub struct AtmosphereParams {
        pub enabled: bool = true,
        pub sky: SkyModel = SkyModel::HosekWilkie,
        pub hdr_path: Option<String> = None,
        pub volumetric: Option<VolumetricParams> = None,
    }
}
