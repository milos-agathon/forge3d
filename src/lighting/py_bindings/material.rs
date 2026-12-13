use crate::lighting::types::{BrdfModel, MaterialShading};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[cfg(feature = "extension-module")]
#[pyclass(
    get_all,
    set_all,
    module = "forge3d._forge3d",
    name = "MaterialShading"
)]
#[derive(Clone)]
pub struct PyMaterialShading {
    pub brdf: String,
    pub metallic: f32,
    pub roughness: f32,
    pub sheen: f32,
    pub clearcoat: f32,
    pub subsurface: f32,
    pub anisotropy: f32,
}

lighting_parameters! {
    PyMaterialShading [validate_with(to_native)](
        brdf: &str = "CookTorranceGgx" => to_string,
        roughness: f32 = 0.5,
        metallic: f32 = 0.0,
        sheen: f32 = 0.0,
        clearcoat: f32 = 0.0,
        subsurface: f32 = 0.0,
        anisotropy: f32 = 0.0,
    )

    #[staticmethod]
    pub fn lambert(roughness: f32) -> PyResult<Self> {
        Self::new("Lambert", roughness, 0.0, 0.0, 0.0, 0.0, 0.0)
    }

    #[staticmethod]
    pub fn phong(roughness: f32, metallic: f32) -> PyResult<Self> {
        Self::new("Phong", roughness, metallic, 0.0, 0.0, 0.0, 0.0)
    }

    #[staticmethod]
    pub fn disney(
        roughness: f32,
        metallic: f32,
        sheen: f32,
        clearcoat: f32,
        subsurface: f32,
    ) -> PyResult<Self> {
        Self::new(
            "DisneyPrincipled",
            roughness,
            metallic,
            sheen,
            clearcoat,
            subsurface,
            0.0,
        )
    }

    #[staticmethod]
    pub fn anisotropic(brdf: &str, roughness: f32, anisotropy: f32) -> PyResult<Self> {
        Self::new(brdf, roughness, 0.0, 0.0, 0.0, 0.0, anisotropy)
    }
}

impl PyMaterialShading {
    pub fn to_native(&self) -> PyResult<MaterialShading> {
        let brdf_model = match self.brdf.as_str() {
            "Lambert" => BrdfModel::Lambert,
            "Phong" => BrdfModel::Phong,
            "BlinnPhong" => BrdfModel::BlinnPhong,
            "OrenNayar" => BrdfModel::OrenNayar,
            "CookTorranceGgx" => BrdfModel::CookTorranceGgx,
            "CookTorranceBeckmann" => BrdfModel::CookTorranceBeckmann,
            "DisneyPrincipled" => BrdfModel::DisneyPrincipled,
            "AshikhminShirley" => BrdfModel::AshikhminShirley,
            "Ward" => BrdfModel::Ward,
            "Toon" => BrdfModel::Toon,
            "Minnaert" => BrdfModel::Minnaert,
            "Subsurface" => BrdfModel::Subsurface,
            "Hair" => BrdfModel::Hair,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown BRDF model: {}",
                    self.brdf
                )))
            }
        };

        validated_lighting_settings!(self => MaterialShading {
            brdf: brdf_model.as_u32(),
            metallic, roughness, sheen, clearcoat, subsurface, anisotropy,
            _pad: 0.0,
        })
    }
}
