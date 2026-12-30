//! Binary STL writer (F6) for 3D print export.
//!
//! Writes binary STL from `MeshBuffers`. Computes face normals per triangle.
//! Optional watertightness check ensures each edge is shared by exactly two triangles.

use std::{collections::HashMap, io::Write, path::Path};

use crate::{core::error::RenderError, geometry::{mesh_math::{edge_key, face_normal}, MeshBuffers}};

fn watertight_edge_check(indices: &[u32]) -> bool {
    return_if!(!indices.len().is_multiple_of(3) => false);
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    for tri in indices.chunks_exact(3) {
        let tri_edges = [
            edge_key(tri[0], tri[1]),
            edge_key(tri[1], tri[2]),
            edge_key(tri[2], tri[0]),
        ];
        for e in tri_edges.iter() {
            *edges.entry(*e).or_insert(0) += 1;
        }
    }
    edges.values().all(|&c| c == 2)
}

pub fn export_stl_binary<P: AsRef<Path>>(
    path: P,
    mesh: &MeshBuffers,
    validate_watertight: bool,
) -> Result<bool, RenderError> {
    super::validate_export_indices(mesh)?;
    let tri_count = mesh.indices.len() / 3;
    let (output, mut w) = super::StagedOutput::open(path.as_ref())?;

    // 80-byte header
    let mut header = [0u8; 80];
    let tag = b"forge3d stl export";
    header[..tag.len()].copy_from_slice(tag);
    w.write_all(&header).map_err(RenderError::io)?;

    // Triangle count (u32 LE)
    w.write_all(&(tri_count as u32).to_le_bytes())
        .map_err(RenderError::io)?;

    for tri in mesh.indices.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|i| mesh.positions[tri[i] as usize]);
        let n = face_normal(a, b, c, [0.0; 3]);
        for v in [n, a, b, c].iter() {
            try_each!(comp in v.iter() => w.write_all(&comp.to_le_bytes()).map_err(RenderError::io));
        }
        // Attribute byte count (u16)
        w.write_all(&0u16.to_le_bytes()).map_err(RenderError::io)?;
    }
    w.flush()?;
    drop(w);
    output.publish()?;
    let watertight = select_value!(validate_watertight =>
        watertight_edge_check(&mesh.indices); otherwise false);
    Ok(watertight)
}

#[cfg(feature = "extension-module")]
use {crate::geometry::mesh_from_python, pyo3::prelude::*, pyo3::types::PyDict};

#[cfg(feature = "extension-module")]
#[pyfunction]
pub fn io_export_stl_py(
    path: &str,
    mesh: &Bound<'_, PyDict>,
    validate: Option<bool>,
) -> PyResult<bool> {
    let mesh_buf = mesh_from_python(mesh)?;
    export_stl_binary(path, &mesh_buf, validate.unwrap_or(false)).map_err(|e| e.to_py_err())
}
