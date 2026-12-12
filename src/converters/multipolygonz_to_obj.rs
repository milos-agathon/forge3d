//! F7: MultipolygonZ → OBJ mesh converter.
//!
//! Minimal triangulation (fan) per polygon ring without holes. Intended for simple demo use.

use crate::geometry::{mesh_math::face_normal, MeshBuffers};

pub fn multipolygonz_to_mesh(polygons: &[Vec<[f32; 3]>]) -> MeshBuffers {
    let mut mesh = MeshBuffers::new();
    for ring in polygons.iter() {
        continue_if!(ring.len() < 3);
        // Append ring vertices to mesh
        let base = mesh.positions.len() as u32;
        push_each! { mesh.positions, for p in ring.iter() => *p }
        // Triangulate fan
        extend_slices!(mesh.indices, for i in 1..(ring.len() - 1) =>
            &[base, base + i as u32, base + (i as u32 + 1)]);
    }
    // Compute flat-shaded normals per triangle and assign per vertex (duplicate per-vertex per triangle for simplicity)
    // Here we simply create a normal per position if not present; for flat shading we can average contributing faces
    // For simplicity, set normals to face normals averaged into vertex normals.
    mesh.normals.resize(mesh.positions.len(), [0.0, 0.0, 0.0]);
    let mut accum = vec![[0.0f32; 3]; mesh.positions.len()];
    let mut counts = vec![0u32; mesh.positions.len()];
    for tri in mesh.indices.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|i| mesh.positions[tri[i] as usize]);
        let n = face_normal(a, b, c, [0.0; 3]);
        for &vid in tri {
            let e = &mut accum[vid as usize];
            e[0] += n[0];
            e[1] += n[1];
            e[2] += n[2];
            counts[vid as usize] += 1;
        }
    }
    for (i, e) in accum.iter().enumerate() {
        let count = counts[i].max(1) as f32;
        let [nx, ny, nz] = [0, 1, 2].map(|i| e[i] / count);
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        mesh.normals[i] = select_value!(len > 0.0 =>
            [nx / len, ny / len, nz / len]; otherwise [0.0, 0.0, 1.0]);
    }
    mesh
}

// ---------------- PyO3 bridge -----------------
#[cfg(feature = "extension-module")]
use {
    crate::geometry::mesh_to_python,
    numpy::{PyReadonlyArray2, PyUntypedArrayMethods},
    pyo3::prelude::*,
    pyo3::types::PyList,
};

#[cfg(feature = "extension-module")]
#[pyfunction]
pub fn converters_multipolygonz_to_obj_py(
    py: Python<'_>,
    polys: &Bound<'_, PyList>,
) -> PyResult<PyObject> {
    // polys: list of (N,3) float32 arrays
    let mut rings: Vec<Vec<[f32; 3]>> = Vec::with_capacity(polys.len());
    for item in polys.iter() {
        let arr: PyReadonlyArray2<f32> = item.extract()?;
        reject_if!(arr.shape()[1] != 3 =>
            pyo3::exceptions::PyValueError::new_err("polygon must have shape (N,3)"));
        let ring: Vec<[f32; 3]> =
            crate::util::map_collect(arr.as_array().outer_iter(), |row| [row[0], row[1], row[2]]);
        rings.push(ring);
    }
    let mesh = multipolygonz_to_mesh(&rings);
    mesh_to_python(py, &mesh)
}
