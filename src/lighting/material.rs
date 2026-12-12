// src/lighting/material.rs
// Material shading definitions with GPU-aligned layouts
// Split from types.rs for single-responsibility

use bytemuck::{Pod, Zeroable};

/// BRDF model enumeration (P0/P2)
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrdfModel {
    Lambert = 0,
    Phong = 1,
    BlinnPhong = 2,
    OrenNayar = 3,
    CookTorranceGgx = 4,
    CookTorranceBeckmann = 5,
    DisneyPrincipled = 6,
    AshikhminShirley = 7,
    Ward = 8,
    Toon = 9,
    Minnaert = 10,
    Subsurface = 11,
    Hair = 12,
}

impl BrdfModel {
    pub fn as_u32(self) -> u32 {
        self as u32
    }
}

settings_with_defaults! {
    /// Material shading parameters
    /// GPU-aligned struct for uniform buffer upload
    /// Size: 32 bytes (2 vec4s)
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct MaterialShading {
        pub brdf: u32 = BrdfModel::CookTorranceGgx.as_u32(),
        pub metallic: f32 = 0.0,
        pub roughness: f32 = 0.5,
        pub sheen: f32 = 0.0,
        pub clearcoat: f32 = 0.0,
        pub subsurface: f32 = 0.0,
        pub anisotropy: f32 = 0.0,
        pub _pad: f32 = 0.0,
    }
}

/// Type alias for GPU upload
pub type ShadingParamsGPU = MaterialShading;

impl MaterialShading {
    pub fn validate(&self) -> Result<(), String> {
        reject_if! {
            self.roughness < 0.0 || self.roughness > 1.0 => format!(
                "roughness must be in [0,1], got {}",
                self.roughness
            ),
            self.metallic < 0.0 || self.metallic > 1.0 =>
                format!("metallic must be in [0,1], got {}", self.metallic),
            self.sheen < 0.0 || self.sheen > 1.0 =>
                format!("sheen must be in [0,1], got {}", self.sheen),
            self.clearcoat < 0.0 || self.clearcoat > 1.0 => format!(
                "clearcoat must be in [0,1], got {}",
                self.clearcoat
            ),
            self.subsurface < 0.0 || self.subsurface > 1.0 => format!(
                "subsurface must be in [0,1], got {}",
                self.subsurface
            ),
            self.anisotropy < -1.0 || self.anisotropy > 1.0 => format!(
                "anisotropy must be in [-1,1], got {}",
                self.anisotropy
            ),
        }
        Ok(())
    }

    pub fn lambert(roughness: f32) -> Self {
        Self {
            brdf: BrdfModel::Lambert.as_u32(),
            roughness,
            ..Default::default()
        }
    }

    pub fn phong(roughness: f32, metallic: f32) -> Self {
        Self {
            brdf: BrdfModel::Phong.as_u32(),
            roughness,
            metallic,
            ..Default::default()
        }
    }

    pub fn disney(
        roughness: f32,
        metallic: f32,
        sheen: f32,
        clearcoat: f32,
        subsurface: f32,
    ) -> Self {
        Self {
            brdf: BrdfModel::DisneyPrincipled.as_u32(),
            metallic,
            roughness,
            sheen,
            clearcoat,
            subsurface,
            anisotropy: 0.0,
            _pad: 0.0,
        }
    }

    pub fn anisotropic(brdf_model: BrdfModel, roughness: f32, anisotropy: f32) -> Self {
        Self {
            brdf: brdf_model.as_u32(),
            roughness,
            anisotropy,
            ..Default::default()
        }
    }
}
