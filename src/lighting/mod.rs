// src/lighting/mod.rs
// P0 Milestone: Production-ready lighting stack
// Implements light types, BRDFs, shadows, and IBL for terrain rendering
// RELEVANT FILES: src/shaders/lighting.wgsl, examples/terrain_demo.py

// Keep each GPU discriminant, canonical name, and accepted aliases together.
macro_rules! named_lighting_mode {
    ($(#[$attr:meta])* pub enum $mode:ident {
        $($variant:ident = $code:literal => $name:literal $(| $alias:literal)*),+ $(,)?
    }) => {
        $(#[$attr])*
        #[repr(u32)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum $mode { $($variant = $code,)+ }

        impl $mode {
            pub fn as_u32(self) -> u32 {
                self as u32
            }

            pub fn name(&self) -> &'static str {
                match self { $(Self::$variant => $name,)+ }
            }

            pub fn from_name(name: &str) -> Option<Self> {
                match name.to_lowercase().as_str() {
                    $($name $(| $alias)* => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }
    };
}

// Focused submodules (refactored from types.rs)
pub mod atmospherics;
pub mod ephemeris;
pub mod light;
pub mod material;
pub mod screen_space;
pub mod shadow;

// Core modules
pub mod ibl_cache;
#[cfg(feature = "extension-module")]
pub mod ibl_wrapper;
pub mod light_buffer;
pub mod shadow_map;
pub mod types;

#[cfg(feature = "extension-module")]
pub mod py_bindings;

// Re-export main types
pub use ibl_cache::IblResourceCache;
pub use light_buffer::LightBuffer;
pub use shadow_map::{SceneBounds, ShadowMap, ShadowMatrixCalculator};
pub use types::{
    Atmosphere, AtmosphericsSettings, BrdfModel, GiSettings, GiTechnique, Light, LightType,
    MaterialShading, SSAOSettings, SSGISettings, SSRSettings, ScreenSpaceEffect,
    ScreenSpaceSettings, ShadowSettings, ShadowTechnique, SkyModel, SkySettings, VolumetricPhase,
    VolumetricSettings,
};

#[cfg(feature = "extension-module")]
pub use py_bindings::{
    PyAtmosphere, PyGiSettings, PyLight, PyMaterialShading, PySSAOSettings, PySSGISettings,
    PySSRSettings, PyShadowSettings, PySkySettings, PyVolumetricSettings,
};
