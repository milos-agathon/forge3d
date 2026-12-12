/// Keep a renderer option's canonical name and command aliases with its variant.
macro_rules! render_parameter_enum {
    (pub enum $name:ident {
        $($(#[$attr:meta])* $variant:ident => $canonical:literal $(| $alias:literal)*),+ $(,)?
    } error $error:literal) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
        #[serde(rename_all = "kebab-case")]
        pub enum $name {
            $($(#[$attr])* $variant,)+
        }

        impl $name {
            pub fn canonical(self) -> &'static str {
                match self {
                    $(Self::$variant => $canonical,)+
                }
            }
        }

        impl std::str::FromStr for $name {
            type Err = &'static str;

            fn from_str(value: &str) -> Result<Self, Self::Err> {
                match super::common::normalize_key(value).as_str() {
                    $($canonical $(| $alias)* => Ok(Self::$variant),)+
                    _ => Err($error),
                }
            }
        }
    };
}

pub mod atmosphere;
pub mod common;
pub mod config;
pub mod gi;
pub mod lights;
pub mod shading;
pub mod shadows;

// Re-export specific types to match original API
pub use atmosphere::{
    AtmosphereParams, SkyModel, VolumetricMode, VolumetricParams, VolumetricPhase,
};
pub use config::{ConfigError, RendererConfig};
pub use gi::{GiMode, GiParams, SsrParams};
pub use lights::{LightConfig, LightType, LightingParams};
pub use shading::{BrdfModel, ShadingParams};
pub use shadows::{ShadowParams, ShadowTechnique};
