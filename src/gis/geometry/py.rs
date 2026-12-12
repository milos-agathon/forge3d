use pyo3::prelude::*;
use pyo3::types::PyAny;

use serde_json::Value;

use crate::gis::{error::GisResult, py_json::{json_to_py, py_to_json_strict, string_or_sequence}};
use crate::gis::raster_write::CrsSpec;


fn geometry_with_crs(
    py: Python<'_>,
    geometry: &Bound<'_, PyAny>,
    crs: Option<&Bound<'_, PyAny>>,
    operation: impl FnOnce(&Value, Option<CrsSpec>) -> GisResult<Value>,
) -> PyResult<PyObject> {
    let source = py_to_json_strict(geometry)?;
    let spec = crate::gis::extract_crs(crs)?;
    json_to_py(py, &operation(&source, spec)?)
}

#[pyfunction(name = "validate_geometry")]
pub fn validate_geometry_py(py: Python<'_>, geometry: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let source = py_to_json_strict(geometry)?;
    let result = super::validate_geometry(&source)?;
    json_to_py(py, &result)
}

#[pyfunction(name = "is_valid")]
pub fn is_valid_py(py: Python<'_>, geometry: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    let source = py_to_json_strict(geometry)?;
    let result = super::is_valid(&source)?;
    json_to_py(py, &result)
}

#[pyfunction(name = "repair_geometry", signature = (geometry, *, method = "make_valid"))]
pub fn repair_geometry_py(
    py: Python<'_>,
    geometry: &Bound<'_, PyAny>,
    method: &str,
) -> PyResult<PyObject> {
    let source = py_to_json_strict(geometry)?;
    let result = super::repair_geometry(&source, method)?;
    json_to_py(py, &result)
}

#[pyfunction(name = "geometry_measure", signature = (geometry, *, crs, metrics = None))]
pub fn geometry_measure_py(
    py: Python<'_>,
    geometry: &Bound<'_, PyAny>,
    crs: &Bound<'_, PyAny>,
    metrics: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    // MENSURA: the CRS is mandatory — without it a measurement cannot know
    // whether coordinates are degrees or metres, and square degrees must
    // never be reported as a length or area.
    let source = py_to_json_strict(geometry)?;
    let metrics = metrics_from_py(metrics)?;
    let spec = crate::gis::extract_required_crs(Some(crs))?;
    let mode = super::measure_mode_for_crs(&spec)?;
    let result = super::geometry_measure(&source, &metrics, mode)?;
    json_to_py(py, &result)
}

#[pyfunction(name = "measure_geometries", signature = (geometry, *, crs, metrics = None))]
pub fn measure_geometries_py(
    py: Python<'_>,
    geometry: &Bound<'_, PyAny>,
    crs: &Bound<'_, PyAny>,
    metrics: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    geometry_measure_py(py, geometry, crs, metrics)
}

// Keep Python argument names and defaults next to their native operation.
macro_rules! geometry_crs_bindings {
    ($(
        $binding:ident => $name:literal($input:ident $(, $arg:ident: $kind:tt)? $(; $option:ident: $option_kind:tt = $default:tt)?)
            => $operation:path;
    )+) => {
        $(
            #[pyfunction(name = $name, signature = ($input $(, $arg)?, *, $($option = $default,)? crs = None))]
            pub fn $binding(
                py: Python<'_>,
                $input: &Bound<'_, PyAny>,
                $($arg: $kind,)?
                $($option: $option_kind,)?
                crs: Option<&Bound<'_, PyAny>>,
            ) -> PyResult<PyObject> {
                geometry_with_crs(
                    py, $input, crs,
                    geometry_crs_bindings!(@operation $operation $(, $arg)? $(, $option)?),
                )
            }
        )+
    };
    (@operation $operation:path) => { $operation };
    (@operation $operation:path, $($arg:ident),+) => {
        |source, spec| {
            $operation(source, $($arg,)+ spec)
        }
    };
}

geometry_crs_bindings! {
    geometry_centroid_py => "geometry_centroid"(geometry) => super::geometry_centroid;
    representative_point_py => "representative_point"(geometry) => super::representative_point;
    interpolate_line_py => "interpolate_line"(geometry, distance: f64; normalized: bool = false)
        => super::interpolate_line;
    union_geometries_py => "union_geometries"(geometries) => super::union_geometries;
}

#[pyfunction(name = "union", signature = (geometries, *, crs = None))]
pub fn union_py(
    py: Python<'_>,
    geometries: &Bound<'_, PyAny>,
    crs: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    union_geometries_py(py, geometries, crs)
}

geometry_crs_bindings! {
    intersection_geometries_py => "intersection"(geometries) => super::intersection_geometries;
    difference_geometries_py => "difference"(geometries) => super::difference_geometries;
    symmetric_difference_geometries_py => "symmetric_difference"(geometries)
        => super::symmetric_difference_geometries;
    buffer_geometry_py => "buffer_geometry"(geometry, distance: f64; quad_segs: i64 = 8)
        => super::buffer_geometry;
    simplify_geometry_py => "simplify_geometry"(geometry, tolerance: f64; preserve_topology: bool = true)
        => super::simplify_geometry;
}

fn metrics_from_py(metrics: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<String>> {
    match metrics {
        Some(value) if !value.is_none() => string_or_sequence(value, "metrics"),
        _ => Ok(vec!["area".to_string(), "length".to_string()]),
    }
}
