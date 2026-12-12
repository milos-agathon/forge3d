use super::super::*;

struct LasSample {
    point_count: u64,
    coords: Vec<f64>,
    has_rgb: bool,
    intensities: Vec<u16>,
    classifications: Vec<u8>,
}

fn sample_las(path: &str, count: usize, attributes: bool) -> PyResult<LasSample> {
    use las::{Read as LasRead, Reader};

    let mut reader =
        Reader::from_path(path).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
    let attribute_count = if attributes { count } else { 0 };
    let mut sample = LasSample {
        point_count: reader.header().number_of_points(),
        coords: Vec::with_capacity(count.saturating_mul(3)),
        has_rgb: false,
        intensities: Vec::with_capacity(attribute_count),
        classifications: Vec::with_capacity(attribute_count),
    };
    for result in reader.points().take(count) {
        let point = result.map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        sample.coords.extend([point.x, point.y, point.z]);
        if attributes {
            sample.intensities.push(point.intensity);
            sample.classifications.push(u8::from(point.classification));
        }
        sample.has_rgb |= point.color.is_some();
    }
    Ok(sample)
}

/// Read a LAZ/LAS file and return (point_count, first_3_coords, has_rgb).
///
/// `first_3_coords` contains up to 3 XYZ triples from the first points.
/// Uses the `las` crate's built-in LAZ decompression.
#[pyfunction]
#[pyo3(name = "read_laz_points_info")]
pub(crate) fn read_laz_points_info_py(path: &str) -> PyResult<(u64, Vec<f64>, bool)> {
    let sample = sample_las(path, 3, false)?;
    Ok((sample.point_count, sample.coords, sample.has_rgb))
}

/// Read a LAZ/LAS file and return sample point attributes.
///
/// This keeps the legacy `read_laz_points_info` tuple stable while exposing
/// classification/intensity samples for point cloud pipelines that need them.
#[pyfunction]
#[pyo3(name = "read_laz_point_attributes")]
#[pyo3(signature = (path, sample_count = 3))]
pub(crate) fn read_laz_point_attributes_py(
    py: Python<'_>,
    path: &str,
    sample_count: usize,
) -> PyResult<Py<PyDict>> {
    let sample = sample_las(path, sample_count, true)?;
    let d = PyDict::new_bound(py);
    set_dict_fields!(d, sample; point_count, coords, has_rgb, intensities, classifications);
    Ok(d.into())
}

/// Read points for one COPC octree node using the native Rust decoder.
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
            apply_if! {
                let Some(colors) = data.colors.as_mut() => colors.truncate(limit * 3),
                let Some(intensities) = data.intensities.as_mut() => intensities.truncate(limit),
            }
            apply_if!(let Some(classifications) = data.classifications.as_mut() =>
                classifications.truncate(limit));
        }
    }

    let d = PyDict::new_bound(py);
    set_dict_fields!(d; items
        "positions" => PyArray1::from_vec_bound(py, data.positions),
        "colors" => data.colors
            .map(|values| PyArray1::from_vec_bound(py, values)),
        "intensities" => data.intensities
            .map(|values| PyArray1::from_vec_bound(py, values)),
        "classifications" => data.classifications
            .map(|values| PyArray1::from_vec_bound(py, values)),
    );
    Ok(d.into())
}

/// Return whether the `copc_laz` Cargo feature is enabled.
#[pyfunction]
#[pyo3(name = "copc_laz_enabled")]
pub(crate) fn copc_laz_enabled_py() -> bool {
    cfg!(feature = "copc_laz")
}
