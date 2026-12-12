// src/geometry/array_convert.rs
// Python array conversion helpers for geometry module
// RELEVANT FILES: python/forge3d/geometry.py

use numpy::PyArray2;
#[cfg(feature = "extension-module")]
use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
#[cfg(feature = "extension-module")]
use pyo3::{exceptions::PyValueError, types::PyDict};

/// Keep complete rows. A missing per-vertex channel is an empty array of its declared width.
#[cfg(feature = "extension-module")]
pub(super) fn write_attribute<'py, const N: usize>(
    py: Python<'py>,
    values: &[[f32; N]],
    vertex_count: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    return_if!(values.len() != vertex_count => Ok(PyArray2::zeros_bound(py, [0, N], false)));
    write_rows(py, values)
}

pub(crate) fn write_rows<'py, R: AsRef<[f32]>>(
    py: Python<'py>,
    values: impl IntoIterator<Item = R>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let rows: Vec<_> = crate::util::map_collect(values.into_iter(), |row| row.as_ref().to_vec());
    Ok(PyArray2::from_vec2_bound(py, &rows)?)
}

/// Expose glam's columns as a C-contiguous array indexed by row, then column.
pub(crate) fn mat4_to_numpy<'py>(
    py: Python<'py>,
    mat: glam::Mat4,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    write_rows(py, mat.transpose().to_cols_array_2d())
}

#[cfg(feature = "extension-module")]
pub(super) fn read_rows<const N: usize>(
    array: PyReadonlyArray2<'_, f32>,
    label: impl std::fmt::Display,
) -> PyResult<Vec<[f32; N]>> {
    reject_if!(
        array.shape()[1] != N => PyValueError::new_err(format!("{label} must have shape (N, {N})"))
    );
    Ok(crate::util::map_collect(array.as_array().outer_iter(), |row| std::array::from_fn(|i| row[i])))
}

#[cfg(feature = "extension-module")]
pub(super) fn optional_attribute<const N: usize>(
    mesh: &PyDict,
    name: &str,
) -> PyResult<Vec<[f32; N]>> {
    match mesh.get_item(name)? {
        Some(value) if !value.is_none() => {
            read_rows(value.extract()?, format_args!("{name} array"))
        }
        _ => Ok(Vec::new()),
    }
}
