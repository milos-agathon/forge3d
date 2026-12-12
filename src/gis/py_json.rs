use serde_json::{Map, Number, Value};

use crate::gis::{error::GisError, raster_write::RasterArray, types::{RasterInfo, RasterWarning}};

use pyo3::prelude::*;
use pyo3::{types::{PyAny, PyDict, PyDictMethods, PyList, PyTuple}, IntoPy};

// Keep field accessors and conversion methods in a single PyO3 registration.
macro_rules! metadata_accessors {
    ($class:ident $(fields { $($field:ident: $ty:ty $(=> $read:ident)?,)+ } methods { $($method:item)* })+) => {
        #[pyo3::pymethods]
        impl $class {
            $(
                $(
                    #[getter]
                    fn $field(&self) -> $ty {
                        self.$field $(.$read())?
                    }
                )+
                $($method)*
            )+
        }
    };
}
pub(super) use metadata_accessors;

fn required_u32(dict: &Bound<'_, PyDict>, key: &'static str) -> PyResult<u32> {
    dict.get_item(key)?
        .ok_or_else(|| GisError::invalid_argument(format_args!("raster info missing {key}")))?
        .extract()
}

/// Only missing keys take the default. Explicit None goes through extraction.
pub(super) fn supplied_field<T>(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<T>>
where
    T: for<'py> FromPyObject<'py>,
{
    dict.get_item(key)?.map(|item| item.extract()).transpose()
}

/// Read nullable metadata. An explicit None and an absent key use the same default.
pub(super) fn optional_field<T>(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<T>>
where
    T: for<'py> FromPyObject<'py>,
{
    dict.get_item(key)?
        .filter(|item| !item.is_none())
        .map(|item| item.extract())
        .transpose()
}

type RasterInfoReader = fn(&Bound<'_, PyDict>, u32, u32) -> PyResult<RasterInfo>;

pub(super) fn read_raster_info(
    value: &Bound<'_, PyAny>,
    read: RasterInfoReader,
) -> PyResult<RasterInfo> {
    apply_if!(let Ok(info) = value.extract::<PyRef<'_, RasterInfo>>() => return Ok(info.clone()));
    let dict = value
        .downcast::<PyDict>()
        .map_err(|_| GisError::invalid_argument("raster info must be RasterInfo or dict"))?;
    read(
        dict,
        required_u32(dict, "width")?,
        required_u32(dict, "height")?,
    )
}

pub(super) fn array_info(
    dict: &Bound<'_, PyDict>,
    array: &RasterArray,
    read: RasterInfoReader,
) -> PyResult<RasterInfo> {
    match dict.get_item("info")? {
        Some(value) => read_raster_info(&value, read),
        None => Ok(array.in_memory_info()),
    }
}

pub(super) fn band_dtypes(
    dict: &Bound<'_, PyDict>,
    band_count: u16,
    default: &str,
) -> PyResult<Vec<String>> {
    Ok(supplied_field(dict, "dtype_per_band")?
        .unwrap_or_else(|| vec![default.to_string(); usize::from(band_count)]))
}

pub(super) fn band_nodata(dict: &Bound<'_, PyDict>, band_count: u16) -> PyResult<Vec<Option<f64>>> {
    Ok(supplied_field(dict, "nodata_per_band")?
        .unwrap_or_else(|| vec![None; usize::from(band_count)]))
}

/// Rasterization and thematic inputs accept unrecognized path/driver values as absent.
pub(super) fn memory_raster_info(
    dict: &Bound<'_, PyDict>,
    width: u32,
    height: u32,
    band_count: u16,
) -> PyResult<RasterInfo> {
    let text = |key| -> PyResult<Option<String>> {
        Ok(dict.get_item(key)?.and_then(|value| value.extract().ok()))
    };
    let mut info = RasterInfo::new(
        text("path")?.unwrap_or_default().into(),
        width,
        height,
        band_count,
    );
    info.driver = text("driver")?.unwrap_or_else(|| "memory".to_string());
    Ok(info)
}

pub(crate) fn warnings_to_py(py: Python<'_>, warnings: &[RasterWarning]) -> PyResult<PyObject> {
    let mut items = Vec::with_capacity(warnings.len());
    for warning in warnings {
        let dict = PyDict::new_bound(py);
        set_dict_fields!(dict, ref warning; code, message, field);
        items.push(dict.into_py(py));
    }
    Ok(PyList::new_bound(py, items).into_py(py))
}

pub(crate) fn py_to_json(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    json_value(
        value,
        |message| GisError::InvalidArgument(message.to_string()),
        "source must be a vector path, VectorInfo, or GeoJSON-like dict",
    )
}

pub(crate) fn py_to_json_strict(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    json_value(
        value,
        |message| GisError::invalid_geometry(format_args!("{message}")),
        "GeoJSON values must be JSON-compatible",
    )
}

fn json_value(
    value: &Bound<'_, PyAny>,
    error: fn(&str) -> GisError,
    unsupported: &str,
) -> PyResult<Value> {
    return_if!(value.is_none() => Ok(Value::Null));
    apply_if! {
        let Ok(value) = value.extract::<bool>() => return Ok(Value::Bool(value)),
        let Ok(value) = value.extract::<i64>() => return Ok(Value::Number(value.into())),
        let Ok(value) = value.extract::<u64>() => return Ok(Value::Number(value.into())),
        let Ok(value) = value.extract::<f64>() => return Number::from_f64(value)
            .map(Value::Number)
            .ok_or_else(|| error("JSON numbers must be finite").into()),
        let Ok(value) = value.extract::<String>() => return Ok(Value::String(value)),
    }
    if let Ok(dict) = value.downcast::<PyDict>() {
        let mut out = Map::new();
        for (key, item) in dict.iter() {
            let key = key
                .extract::<String>()
                .map_err(|_| error("JSON object keys must be strings"))?;
            continue_if!(key == "vector_info");
            out.insert(key, json_value(&item, error, unsupported)?);
        }
        return Ok(Value::Object(out));
    }
    list_or_tuple(value, |item| json_value(&item, error, unsupported), || error(unsupported))
        .map(Value::Array)
}

/// Only lists and tuples are accepted. Use their native iterators so subclasses
/// cannot change item extraction by overriding Python's iteration protocol.
pub(super) fn list_or_tuple<'py, T>(
    value: &Bound<'py, PyAny>,
    convert: impl FnMut(Bound<'py, PyAny>) -> PyResult<T>,
    unsupported: impl FnOnce() -> GisError,
) -> PyResult<Vec<T>> {
    apply_if! {
        let Ok(list) = value.downcast::<PyList>() => return list.iter().map(convert).collect(),
        let Ok(tuple) = value.downcast::<PyTuple>() => return tuple.iter().map(convert).collect(),
    }
    Err(unsupported().into())
}

pub(super) fn string_or_sequence(value: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<String>> {
    apply_if!(let Ok(text) = value.extract::<String>() => return Ok(vec![text]));
    list_or_tuple(value, |item| item.extract(), || {
        GisError::invalid_argument(format_args!("{field} must be a string or sequence of strings"))
    })
}

pub(super) fn parse_nodata(value: &Bound<'_, PyAny>, bands: usize) -> PyResult<Vec<Option<f64>>> {
    apply_if!(let Ok(number) = value.extract::<f64>() => return Ok(vec![Some(number); bands]));
    list_or_tuple(value, nodata_item, || {
        GisError::invalid_nodata("nodata must be a scalar or per-band list")
    })
}

fn nodata_item(item: Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    return_if!(item.is_none() => Ok(None));
    item.extract::<f64>()
        .map(Some)
        .map_err(|_| GisError::invalid_nodata("nodata list values must be numeric or None").into())
}

pub(crate) fn json_to_py(py: Python<'_>, value: &Value) -> PyResult<PyObject> {
    match value {
        Value::Null => Ok(py.None()),
        Value::Bool(value) => Ok(value.into_py(py)),
        Value::Number(number) => {
            if let Some(value) = number.as_i64() {
                Ok(value.into_py(py))
            } else if let Some(value) = number.as_u64() {
                Ok(value.into_py(py))
            } else if let Some(value) = number.as_f64() {
                Ok(value.into_py(py))
            } else {
                Ok(py.None())
            }
        }
        Value::String(value) => Ok(value.clone().into_py(py)),
        Value::Array(items) => {
            let items = crate::util::map_collect::<_, _, PyResult<Vec<_>>>(items.iter(), |item| {
                json_to_py(py, item)
            })?;
            Ok(PyList::new_bound(py, items).into_py(py))
        }
        Value::Object(items) => {
            let dict = PyDict::new_bound(py);
            try_each!((key, item) in items => dict.set_item(key, json_to_py(py, item)?));
            Ok(dict.into_py(py))
        }
    }
}
