use super::super::*;

#[cfg(feature = "extension-module")]
fn las_sample(path: &str, limit: usize) -> PyResult<(u64, crate::pointcloud::PointData)> {
    use las::{Read as LasRead, Reader};

    let mut reader =
        Reader::from_path(path).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
    let count = reader.header().number_of_points();
    let mut data = crate::pointcloud::PointData::default();
    for result in reader.points().take(limit) {
        data.push_las(
            result.map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?,
        );
    }
    Ok((count, data))
}

/// Read the LAS/LAZ count, up to three XYZ triples and the presence of colour.
#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(name = "read_laz_points_info")]
pub(crate) fn read_laz_points_info_py(path: &str) -> PyResult<(u64, Vec<f64>, bool)> {
    let (count, data) = las_sample(path, 3)?;
    Ok((count, data.positions, data.colors.is_some()))
}

/// Read up to sample_count LAS/LAZ points in file order, including RGB8 when present.
#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(name = "read_laz_point_attributes")]
#[pyo3(signature = (path, sample_count = 3))]
pub(crate) fn read_laz_point_attributes_py(
    py: Python<'_>,
    path: &str,
    sample_count: usize,
) -> PyResult<Py<PyDict>> {
    let (count, data) = las_sample(path, sample_count)?;
    let d = PyDict::new_bound(py);
    d.set_item("point_count", count)?;
    d.set_item("coords", data.positions)?;
    d.set_item("has_rgb", data.colors.is_some())?;
    d.set_item("colors", data.colors)?;
    d.set_item("intensities", data.intensities.unwrap_or_default())?;
    d.set_item("classifications", data.classifications.unwrap_or_default())?;
    Ok(d.into())
}

/// Read points for one COPC octree node using the native Rust decoder.
#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(name = "copc_read_node_points")]
#[pyo3(signature = (path, depth = 0, x = 0, y = 0, z = 0, budget = None))]
pub(crate) fn copc_read_node_points_py(
    py: Python<'_>,
    path: &str,
    depth: u32,
    x: u32,
    y: u32,
    z: u32,
    budget: Option<usize>,
) -> PyResult<Py<PyDict>> {
    let dataset = crate::pointcloud::CopcDataset::open(path)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;
    let key = crate::pointcloud::OctreeKey::new(depth, x, y, z);
    let mut data = dataset
        .read_points(&key)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{}", e)))?;

    let point_count = data.positions.len() / 3;
    if let Some(limit) = budget {
        if limit < point_count {
            data.positions.truncate(limit * 3);
            if let Some(colors) = data.colors.as_mut() {
                colors.truncate(limit * 3);
            }
            if let Some(intensities) = data.intensities.as_mut() {
                intensities.truncate(limit);
            }
            if let Some(classifications) = data.classifications.as_mut() {
                classifications.truncate(limit);
            }
        }
    }

    let d = PyDict::new_bound(py);
    d.set_item("positions", PyArray1::from_vec_bound(py, data.positions))?;
    d.set_item(
        "colors",
        data.colors
            .map(|values| PyArray1::from_vec_bound(py, values).into_py(py))
            .unwrap_or_else(|| py.None()),
    )?;
    d.set_item(
        "intensities",
        data.intensities
            .map(|values| PyArray1::from_vec_bound(py, values).into_py(py))
            .unwrap_or_else(|| py.None()),
    )?;
    d.set_item(
        "classifications",
        data.classifications
            .map(|values| PyArray1::from_vec_bound(py, values).into_py(py))
            .unwrap_or_else(|| py.None()),
    )?;
    Ok(d.into())
}

/// Return whether the `copc_laz` Cargo feature is enabled.
#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(name = "copc_laz_enabled")]
pub(crate) fn copc_laz_enabled_py() -> bool {
    cfg!(feature = "copc_laz")
}
