use super::*;

pub(super) fn extract_attr<'py, T: FromPyObject<'py>>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<T> {
    obj.getattr(name)?.extract()
}


/// Keep the native defaults for attributes that are absent or cannot be extracted.
macro_rules! read_attrs {
    ($obj:expr, $settings:ident; $($field:ident),+ $(,)?) => {
        $(
            if let Ok(value) = super::parse::extract_attr($obj, stringify!($field)) {
                $settings.$field = value;
            }
        )+
    };
}
pub(super) use read_attrs;

pub(super) fn read_settings<T: Default>(
    params: &Bound<'_, PyAny>,
    name: &str,
    read: impl FnOnce(&Bound<'_, PyAny>, &mut T),
) -> T {
    let mut settings = T::default();
    apply_if!(let Ok(obj) = params.getattr(name) => read(&obj, &mut settings));
    settings
}

pub(super) fn read_optional_settings<T: Default>(
    params: &Bound<'_, PyAny>,
    name: &str,
    read: impl FnOnce(&Bound<'_, PyAny>, &mut T),
) -> T {
    read_settings(params, name, |obj, settings| {
        apply_if!(!obj.is_none() => read(obj, settings));
    })
}

pub(super) fn extract_array_attr<const N: usize>(
    obj: &Bound<'_, PyAny>,
    name: &str,
    mut fallback: [f32; N],
) -> [f32; N] {
    if let Ok(values) = extract_attr::<Vec<f32>>(obj, name) {
        for (slot, value) in fallback.iter_mut().zip(values) {
            *slot = value;
        }
    }
    fallback
}

pub(super) fn extract_optional_value<'py, T: FromPyObject<'py>>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> Option<T> {
    let value = obj.getattr(name).ok()?;
    return_if!(value.is_none() => None);
    value.extract().ok()
}

pub(crate) fn tuple_to_u32_pair(value: &PyAny, name: &str) -> PyResult<(u32, u32)> {
    let pair: (i64, i64) = value.extract().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a tuple of two integers, got {value:?}"))
    })?;
    reject_if!(pair.0 < 0 || pair.1 < 0 =>
        PyValueError::new_err(format!("{} components must be non-negative", name)));
    Ok((pair.0 as u32, pair.1 as u32))
}

cfg_items! { feature = "extension-module";
    pub(crate) fn tuple_to_f32_pair(value: &PyAny, name: &str) -> PyResult<(f32, f32)> {
        let pair: (f32, f32) = value.extract().map_err(|_| {
            PyValueError::new_err(format!(
                "{} must be a tuple of two floats, got {:?}",
                name, value
            ))
        })?;
        if !pair.0.is_finite() || !pair.1.is_finite() {
            return Err(PyValueError::new_err(format!(
                "{} values must be finite floats",
                name
            )));
        }
        Ok(pair)
    }

    pub(crate) fn list_to_vec3(value: &PyAny, name: &str) -> PyResult<[f32; 3]> {
        let seq: Vec<f32> = value.extract().map_err(|_| {
            PyValueError::new_err(format!(
                "{} must be a list of three floats, got {:?}",
                name, value
            ))
        })?;
        reject_if! {
            seq.len() != 3 => PyValueError::new_err(format!(
                "{} must contain exactly three floats",
                name
            )),
            seq.iter().any(|v| !v.is_finite()) => PyValueError::new_err(format!(
                "{} entries must be finite floats",
                name
            )),
        }
        Ok([seq[0], seq[1], seq[2]])
    }

    pub(crate) fn to_finite_f32(value: &PyAny, name: &str) -> PyResult<f32> {
        let v: f32 = value
            .extract()
            .map_err(|_| PyValueError::new_err(format!("{} must be a float value", name)))?;
        if !v.is_finite() {
            return Err(PyValueError::new_err(format!(
                "{} must be a finite float",
                name
            )));
        }
        Ok(v)
    }

    pub(crate) fn extract_overlays(
        obj: &PyAny,
    ) -> PyResult<Vec<Py<crate::core::overlay_layer::OverlayLayer>>> {
        return_if!(obj.is_none() => Ok(Vec::new()));
        obj.extract().map_err(|_| {
            PyValueError::new_err("overlays must be a sequence of forge3d.OverlayLayer objects")
        })
    }

    pub(crate) fn normalize_direction(x: f32, y: f32, z: f32) -> [f32; 3] {
        let len = (x * x + y * y + z * z).sqrt();
        if len <= 1e-6 {
            [0.0, 1.0, 0.0]
        } else {
            [x / len, y / len, z / len]
        }
    }

    pub(crate) fn parse_filter_mode(
        sampling: &Bound<'_, PyAny>,
        field: &str,
    ) -> PyResult<FilterModeNative> {
        match extract_attr::<String>(sampling, field)?.as_str() {
            "Linear" | "linear" => Ok(FilterModeNative::Linear),
            "Nearest" | "nearest" => Ok(FilterModeNative::Nearest),
            other => Err(PyValueError::new_err(format!(
                "sampling.{field} must be 'Linear' or 'Nearest', got {other}"
            ))),
        }
    }

    pub(crate) fn parse_address_mode(
        sampling: &Bound<'_, PyAny>,
        field: &str,
    ) -> PyResult<AddressModeNative> {
        match extract_attr::<String>(sampling, field)?.as_str() {
            "Repeat" | "repeat" => Ok(AddressModeNative::Repeat),
            "ClampToEdge" | "clamp_to_edge" | "Clamp" | "clamp" => Ok(AddressModeNative::ClampToEdge),
            "MirrorRepeat" | "mirror_repeat" => Ok(AddressModeNative::MirrorRepeat),
            other => Err(PyValueError::new_err(format!(
                "sampling.{field} must be 'Repeat', 'ClampToEdge', or 'MirrorRepeat', got {other}"
            ))),
        }
    }
}
