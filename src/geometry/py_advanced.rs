// src/geometry/py_advanced.rs
// Advanced PyO3 bindings: subdivision, displacement, curves, tangents
// RELEVANT FILES: python/forge3d/geometry.py

use super::array_convert::{read_rows, write_rows};
use super::mesh_python::{mesh_from_python, mesh_to_python};
use super::{curves, displacement, subdivision, tangents};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

fn read_creases(array: PyReadonlyArray2<'_, u32>) -> PyResult<Vec<(u32, u32)>> {
    reject_if!(array.shape()[1] != 2 => PyValueError::new_err("creases must have shape (K, 2)"));
    Ok(crate::util::map_collect(array.as_array().outer_iter(), |row| (row[0], row[1])))
}

#[pyfunction]
pub fn geometry_subdivide_py(
    py: Python<'_>,
    mesh: &Bound<'_, PyDict>,
    levels: u32,
    creases: Option<PyReadonlyArray2<'_, u32>>,
    preserve_boundary: Option<bool>,
) -> PyResult<PyObject> {
    let mesh_in = mesh_from_python(mesh)?;
    let crease_vec = creases.map(read_creases).transpose()?;
    let pres = preserve_boundary.unwrap_or(true);
    let mesh_out = subdivision::subdivide_triangles_with_options(
        &mesh_in,
        levels,
        crease_vec.as_deref(),
        pres,
    );
    mesh_to_python(py, &mesh_out)
}

#[pyfunction]
pub fn geometry_displace_heightmap_py(
    py: Python<'_>,
    mesh: &Bound<'_, PyDict>,
    heightmap: PyReadonlyArray2<'_, f32>,
    scale: f32,
    uv_space: Option<bool>,
) -> PyResult<PyObject> {
    let mut mesh_buf = mesh_from_python(mesh)?;
    let shape = heightmap.shape();
    let (h, w) = (shape[0], shape[1]);
    let hm: Vec<f32> = heightmap.as_array().iter().copied().collect();
    let uv_mode = uv_space.unwrap_or(false);
    displacement::displace_heightmap(&mut mesh_buf, &hm, w, h, scale, uv_mode);
    mesh_to_python(py, &mesh_buf)
}

#[pyfunction]
pub fn geometry_displace_procedural_py(
    py: Python<'_>,
    mesh: &Bound<'_, PyDict>,
    amplitude: f32,
    frequency: f32,
) -> PyResult<PyObject> {
    let mut mesh_buf = mesh_from_python(mesh)?;
    displacement::displace_procedural(&mut mesh_buf, amplitude, frequency);
    mesh_to_python(py, &mesh_buf)
}

#[pyfunction]
pub fn geometry_generate_ribbon_py(
    py: Python<'_>,
    path: PyReadonlyArray2<'_, f32>,
    width_start: f32,
    width_end: f32,
    join_style: Option<&str>,
    miter_limit: Option<f32>,
    join_styles: Option<PyReadonlyArray1<'_, u8>>,
) -> PyResult<PyObject> {
    let pts = read_rows(path, "path")?;
    let style = join_style.unwrap_or("miter");
    let limit = miter_limit.unwrap_or(4.0);
    let join_vec: Option<Vec<u8>> = join_styles.map(|arr| arr.as_slice().unwrap().to_vec());
    let mesh = curves::generate_ribbon(
        &pts,
        width_start,
        width_end,
        style,
        limit,
        join_vec.as_deref(),
    );
    mesh_to_python(py, &mesh)
}

#[pyfunction]
pub fn geometry_generate_tube_py(
    py: Python<'_>,
    path: PyReadonlyArray2<'_, f32>,
    radius_start: f32,
    radius_end: f32,
    radial_segments: u32,
    cap_ends: bool,
) -> PyResult<PyObject> {
    let pts = read_rows(path, "path")?;
    let mesh = curves::generate_tube(&pts, radius_start, radius_end, radial_segments, cap_ends);
    mesh_to_python(py, &mesh)
}

#[pyfunction]
pub fn geometry_generate_tangents_py(
    py: Python<'_>,
    mesh: &Bound<'_, PyDict>,
) -> PyResult<PyObject> {
    let mesh_buf = mesh_from_python(mesh)?;
    let tans = tangents::generate_tangents(&mesh_buf);
    Ok(write_rows(py, &tans)?.into_py(py))
}

#[pyfunction]
pub fn geometry_attach_tangents_py(py: Python<'_>, mesh: &Bound<'_, PyDict>) -> PyResult<PyObject> {
    let mut mesh_buf = mesh_from_python(mesh)?;
    let tans = tangents::generate_tangents(&mesh_buf);
    mesh_buf.tangents = tans;
    mesh_to_python(py, &mesh_buf)
}

py_signature! { raw
#[pyfunction]
pub fn geometry_subdivide_adaptive_py(
    #[python] py: Python<'_>,
    mesh: [&Bound<'_, PyDict>],
    edge_length_limit: [Option<f32>] = [None],
    curvature_threshold: [Option<f32>] = [None],
    max_levels: [u32] = [3],
    creases: [Option<PyReadonlyArray2<'_, u32>>] = [None],
    preserve_boundary: [Option<bool>] = [None],
) -> PyResult<PyObject> {
    let mesh_in = mesh_from_python(mesh)?;
    let crease_vec = creases.map(read_creases).transpose()?;
    let pres = preserve_boundary.unwrap_or(true);
    let mesh_out = subdivision::subdivide_adaptive(
        &mesh_in,
        edge_length_limit,
        curvature_threshold,
        max_levels,
        crease_vec.as_deref(),
        pres,
    );
    mesh_to_python(py, &mesh_out)
}
}
