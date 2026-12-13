// src/geometry/mesh_python.rs
// Mesh <-> Python dict conversion utilities
// RELEVANT FILES: python/forge3d/geometry.py

use crate::core::error::OrError as _;
use super::array_convert::{optional_attribute, read_rows, write_attribute, write_rows};
use super::{GeometryResult, MeshBuffers};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

/// Convert MeshBuffers to Python dict
pub fn mesh_to_python<'py>(py: Python<'py>, mesh: &MeshBuffers) -> PyResult<PyObject> {
    let dict = PyDict::new_bound(py);

    let vertex_count = mesh.positions.len();
    set_dict_fields!(dict; items
        "positions" => write_rows(py, &mesh.positions)?,
        "normals" => write_attribute(py, &mesh.normals, vertex_count)?,
        "uvs" => write_attribute(py, &mesh.uvs, vertex_count)?,
        "tangents" => write_attribute(py, &mesh.tangents, vertex_count)?,
    );
    let indices = PyArray1::from_vec_bound(py, mesh.indices.clone());
    dict.set_item("indices", indices)?;
    dict.set_item("vertex_count", mesh.vertex_count())?;
    dict.set_item("triangle_count", mesh.triangle_count())?;

    Ok(dict.into_py(py))
}

/// Convert Python dict to MeshBuffers
pub fn mesh_from_python(mesh: &Bound<'_, PyDict>) -> PyResult<MeshBuffers> {
    mesh_from_python_dict(mesh.as_gil_ref())
}

/// Convert a borrowed PyDict to MeshBuffers.
pub fn mesh_from_python_dict(mesh: &PyDict) -> PyResult<MeshBuffers> {
    let positions_obj = mesh
        .get_item("positions")?.or_value_error("mesh dict missing 'positions'")?;
    let positions = read_rows(positions_obj.extract()?, "positions array")?;
    let normals = optional_attribute(mesh, "normals")?;
    let uvs = optional_attribute(mesh, "uvs")?;
    let tangents = optional_attribute(mesh, "tangents")?;

    let indices_obj = mesh
        .get_item("indices")?.or_value_error("mesh dict missing 'indices'")?;
    let indices: Vec<u32>;
    if let Ok(array) = indices_obj.extract::<PyReadonlyArray2<u32>>() {
        reject_if!(array.shape()[1] != 3 =>
            PyValueError::new_err("indices array must have shape (M, 3) when 2D"));
        indices = array.as_array().iter().copied().collect();
    } else {
        let array: PyReadonlyArray1<u32> = indices_obj.extract()?;
        let slice = array.as_slice()?;
        reject_if!(!slice.len().is_multiple_of(3) =>
            PyValueError::new_err("indices length must be a multiple of 3"));
        indices = slice.to_vec();
    }

    reject_if!(!indices.len().is_multiple_of(3) =>
        PyValueError::new_err("indices length must be a multiple of 3"));

    Ok(MeshBuffers {
        positions,
        normals,
        uvs,
        tangents,
        indices,
    })
}

/// Map geometry error to PyResult
pub fn map_geometry_err<T>(result: GeometryResult<T>) -> PyResult<T> {
    result.map_err(|err| PyValueError::new_err(err.message().to_string()))
}
