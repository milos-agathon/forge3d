use super::*;

mod atmosphere;
mod base;
mod bloom;
mod cloud_shadows;
mod clouds;
mod dof;
mod ground_plane;
mod ibl;
mod instanced_mesh;
mod native_overlays;
mod native_text;
mod oit;
mod point_spot_lights_core;
mod point_spot_lights_query;
mod point_spot_lights_update;
pub(super) mod raster_overlay;
mod rect_area_lights;
mod reflections;
mod shoreline;
mod soft_light;
mod ssgi;
mod ssr;
mod stats;
mod text_mesh;
mod water_surface;

pub(super) enum ImageInput {
    Atlas,
    Overlay(&'static str),
}

impl ImageInput {
    pub(super) fn read(self, image: &PyAny) -> PyResult<(u32, u32, u32, Vec<u8>)> {
        use pyo3::exceptions::{PyTypeError, PyValueError};
        let array = image
            .extract::<PyReadonlyArray3<u8>>()
            .map_err(|_| PyTypeError::new_err("Expected numpy uint8 array HxWxC"))?;
        let (rank_error, allowed, channel_error): (_, &[u32], _) = match self {
            Self::Atlas => (
                "atlas must be HxWxC uint8",
                &[1, 3, 4],
                "atlas channels must be 1, 3, or 4",
            ),
            Self::Overlay(message) => (message, &[3, 4], "overlay channels must be 3 or 4"),
        };
        let [height, width, channels] = array.shape() else {
            return Err(PyValueError::new_err(rank_error));
        };
        let channels = *channels as u32;
        reject_if!(!allowed.contains(&channels) => PyValueError::new_err(channel_error));
        let bytes = array.as_array().to_owned().into_raw_vec();
        Ok((*height as u32, *width as u32, channels, bytes))
    }
}

fn append_opaque_rgb(rgba: &mut Vec<u8>, rgb: &[u8]) {
    extend_slices!(rgba, for i in (0..rgb.len()).step_by(3) => &[rgb[i], rgb[i + 1], rgb[i + 2], 255]);
}

pub(super) fn rgba8_pixels(height: u32, width: u32, channels: u32, data: Vec<u8>) -> Vec<u8> {
    let mut rgba = Vec::with_capacity((height * width * 4) as usize);
    match channels {
        4 => return data,
        3 => append_opaque_rgb(&mut rgba, &data),
        _ => {
            extend_slices!(rgba, for value in data => &[value, value, value, 255]);
        }
    }
    rgba
}

trait OptionalSceneRenderer {
    const DISABLED_MESSAGE: &'static str;
}

fn require_renderer<R>(renderer: Option<R>) -> PyResult<R>
where
    R: std::ops::Deref,
    R::Target: OptionalSceneRenderer,
{
    renderer.ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err(R::Target::DISABLED_MESSAGE))
}

// Expand each effect API as a single PyO3 registration block, in source order.
// An update obtains the optional renderer before evaluating its call arguments.
macro_rules! scene_effect_methods {
    ($field:ident; $($methods:tt)*) => {
        scene_effect_methods!(@collect $field [] $($methods)*);
    };
    (@collect $field:ident [$($methods:tt)*]) => {
        #[pymethods]
        impl Scene { $($methods)* }
    };
    (@collect $field:ident [$($methods:tt)*]
        $(#[$attr:meta])* update $name:ident($($arg:ident: $ty:ident),*) => $target:ident($($value:expr),*);
        $($rest:tt)*) => {
        scene_effect_methods!(@collect $field [
            $($methods)*
            $(#[$attr])*
            pub fn $name(&mut self, $($arg: $ty),*) -> PyResult<()> {
                let renderer = require_renderer(self.$field.as_mut())?;
                renderer.$target($($value),*);
                Ok(())
            }
        ] $($rest)*);
    };
    (@collect $field:ident [$($methods:tt)*]
        release_controls $enabled:ident, $disable:ident, $query:ident; $($rest:tt)*) => {
        scene_effect_methods!(@collect $field [
            $($methods)*
            #[pyo3(text_signature = "($self)")]
            pub fn $disable(&mut self) {
                self.$enabled = false;
                self.$field = None;
            }

            #[pyo3(text_signature = "($self)")]
            pub fn $query(&self) -> bool {
                self.$enabled && self.$field.is_some()
            }
        ] $($rest)*);
    };
    (@collect $field:ident [$($methods:tt)*] $method:item $($rest:tt)*) => {
        scene_effect_methods!(@collect $field [$($methods)* $method] $($rest)*);
    };
}

pub(super) use scene_effect_methods;

// These effects expose the same Python controls and store independent native settings.
#[cfg(feature = "extension-module")]
macro_rules! screen_space_methods {
    ($label:literal, $description:literal, $enabled:ident, $settings:ident: $ty:ident,
     $enable:ident, $disable:ident, $query:ident, $set:ident, $get:ident,
     [$($field:ident $(!= $zero:literal)?),+ $(,)?]) => {
        #[pymethods]
        impl Scene {
            #[doc = concat!("Enable ", $description, ".")]
            #[pyo3(text_signature = "()")]
            pub fn $enable(&mut self) -> PyResult<()> {
                self.$enabled = true;
                Ok(())
            }

            #[doc = concat!("Disable ", $description, ".")]
            #[pyo3(text_signature = "()")]
            pub fn $disable(&mut self) -> PyResult<()> {
                self.$enabled = false;
                Ok(())
            }

            #[doc = concat!("Query whether ", $label, " is enabled.")]
            #[pyo3(text_signature = "()")]
            pub fn $query(&self) -> bool {
                self.$enabled
            }

            #[doc = concat!(
                "Apply ", $label, " settings. Validates before storing.\n\n",
                "Parameters\n----------\nsettings : ", $label,
                "Settings\n    The ", $label, " configuration to apply."
            )]
            #[pyo3(text_signature = "($self, settings)")]
            pub fn $set(&mut self, settings: crate::lighting::py_bindings::$ty) -> PyResult<()> {
                self.$settings = settings.to_native()?;
                Ok(())
            }

            #[doc = concat!("Return current ", $label, " settings as a dict.")]
            #[pyo3(text_signature = "()")]
            pub fn $get(&self, py: Python<'_>) -> PyResult<PyObject> {
                let dict = pyo3::types::PyDict::new(py);
                $(dict.set_item(stringify!($field), self.$settings.$field $(!= $zero)?)?;)+
                Ok(dict.into())
            }
        }
    };
}
#[cfg(feature = "extension-module")]
pub(super) use screen_space_methods;
