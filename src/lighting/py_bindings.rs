// src/lighting/py_bindings.rs
// PyO3 bindings for lighting wrapper families.

/// A Python lighting record and its constructor share the same ordered field list.
/// Records with a different storage order declare their Rust struct separately.
macro_rules! lighting_parameters {
    ($label:literal => $name:ident $($definition:tt)*) => {
        lighting_parameters!(@record $label => $name $($definition)*);
        lighting_parameters!($name $($definition)*);
    };
    (@record $label:literal => $name:ident $([$($validation:tt)*])?
        ($($field:ident: $ty:ty = $default:tt $(=> $convert:ident)?),* $(,)?) $($methods:tt)*
    ) => {
        #[cfg(feature = "extension-module")]
        #[pyclass(get_all, set_all, module = "forge3d._forge3d", name = $label)]
        #[derive(Clone)]
        pub struct $name {
            $(pub $field: lighting_parameters!(@storage $ty $(=> $convert)?),)*
        }
    };
    (@storage $ty:ty => to_string) => { String };
    (@storage $ty:ty) => { $ty };
    ($name:ident $([validate_with($validate:ident)])? ($($field:ident: $ty:ty = $default:tt $(=> $convert:ident)?),* $(,)?)
        $($method:item)*
    ) => {
        #[cfg(feature = "extension-module")]
        #[pymethods]
        impl $name {
            #[new]
            #[pyo3(signature = ($($field = $default),*))]
            pub fn new($($field: $ty),*) -> PyResult<Self> {
                $($(let $field = $field.$convert();)? )*
                let settings = Self { $($field,)* };
                $(settings.$validate()?;)?
                Ok(settings)
            }
            $($method)*
        }
    };
}

// Bare fields copy from the Python record. Explicit values handle native enums, flags and padding.
macro_rules! validated_lighting_settings {
    ($source:ident => $native:ident { $($field:ident $(: $value:expr)?),+ $(,)? }) => {{
        let settings = $native {
            $($field: validated_lighting_settings!(@value $source.$field $(: $value)?),)+
        };
        settings.validate().map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(settings)
    }};
    (@value $source:ident.$field:ident: $value:expr) => { $value };
    (@value $source:ident.$field:ident) => { $source.$field };
}

mod atmosphere;
mod gi;
mod light;
mod material;
mod screen_space;
mod shadow;
mod sky;
#[path = "py_bindings/sun_position.rs"]
mod sun_position_api;
mod volumetrics;

pub use atmosphere::PyAtmosphere;
pub use gi::PyGiSettings;
pub use light::{parse_light_dict, PyLight};
pub use material::PyMaterialShading;
pub use screen_space::{PySSAOSettings, PySSGISettings, PySSRSettings};
pub use shadow::PyShadowSettings;
pub use sky::PySkySettings;
pub use sun_position_api::{sun_position, sun_position_utc, PySunPosition};
pub use volumetrics::PyVolumetricSettings;
