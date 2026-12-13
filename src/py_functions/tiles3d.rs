use super::super::*;

#[pyfunction]
#[pyo3(name = "decode_b3dm_py")]
pub(crate) fn decode_b3dm_py(py: Python<'_>, data: &[u8]) -> PyResult<PyObject> {
    let payload = crate::tiles3d::decode_b3dm(data).map_err(crate::core::error::value_error)?;
    let d = PyDict::new_bound(py);

    set_dict_fields!(d, payload.header; version, byte_length);
    write_tile_tables(&d, &payload.feature_table, payload.batch_table.as_ref())?;
    set_dict_fields!(d; items
        "vertex_count" => payload.vertex_count(),
        "triangle_count" => payload.triangle_count(),
        "positions" => PyArray1::from_vec_bound(py, payload.positions),
        "normals" => payload
            .normals
            .map(|values| PyArray1::from_vec_bound(py, values).into_py(py))
            .unwrap_or_else(|| py.None()),
        "colors" => payload
            .colors
            .map(|values| PyArray1::from_vec_bound(py, values).into_py(py))
            .unwrap_or_else(|| py.None()),
        "indices" => PyArray1::from_vec_bound(py, payload.indices),
        "batch_ids" => payload
            .batch_ids
            .map(|values| PyArray1::from_vec_bound(py, values).into_py(py))
            .unwrap_or_else(|| py.None()),
    );

    Ok(d.into())
}

#[pyfunction]
#[pyo3(name = "tiles3d_traverse_py")]
#[pyo3(signature = (path, camera_position, sse_threshold = 16.0, max_depth = 32))]
pub(crate) fn tiles3d_traverse_py(
    py: Python<'_>,
    path: &str,
    camera_position: (f64, f64, f64),
    sse_threshold: f32,
    max_depth: usize,
) -> PyResult<Vec<PyObject>> {
    let tileset = crate::tiles3d::Tileset::load(path).map_err(crate::core::error::value_error)?;
    let traverser = crate::tiles3d::TilesetTraverser::new(sse_threshold).with_max_depth(max_depth);
    let camera = glam::DVec3::new(camera_position.0, camera_position.1, camera_position.2);

    let mut out = Vec::new();
    for tile in traverser.visible_tiles(&tileset, camera, None) {
        let_or!(Some(uri) = tile.tile.content_uri() => continue);
        let d = PyDict::new_bound(py);
        set_dict_fields!(d; items
            "uri" => uri,
            "resolved_path" => tileset.resolve_uri(uri).to_string_lossy().to_string(),
        );
        set_dict_fields!(d, tile; sse, depth);
        set_dict_fields!(d; items
            "world_transform" => tile.world_transform.to_cols_array().to_vec(),
            "world_bounds_center" => tile.world_bounds.center().to_array(),
        );
        d.set_item("world_bounds_radius", tile.world_bounds.radius())?;
        out.push(d.into());
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(name = "decode_pnts_py")]
pub(crate) fn decode_pnts_py(py: Python<'_>, data: &[u8]) -> PyResult<PyObject> {
    let payload = crate::tiles3d::decode_pnts(data).map_err(crate::core::error::value_error)?;
    let d = PyDict::new_bound(py);

    set_dict_fields!(d, payload.header; version, byte_length);
    d.set_item("point_count", payload.point_count())?;
    write_tile_tables(&d, &payload.feature_table, payload.batch_table.as_ref())?;
    let relative_positions = payload.positions.clone();
    let world_positions = payload.world_positions();
    set_dict_fields!(d; items
        "positions" => PyArray1::from_vec_bound(py, world_positions),
        "relative_positions" => PyArray1::from_vec_bound(py, relative_positions),
    );
    set_dict_fields!(d, payload; rtc_center, quantized_volume_offset, quantized_volume_scale);
    set_dict_fields!(d; items
        "colors" => payload
            .colors
            .map(|values| PyArray1::from_vec_bound(py, values).into_py(py))
            .unwrap_or_else(|| py.None()),
        "colors_rgba" => payload
            .colors_rgba
            .map(|values| PyArray1::from_vec_bound(py, values).into_py(py))
            .unwrap_or_else(|| py.None()),
        "normals" => payload
            .normals
            .map(|values| PyArray1::from_vec_bound(py, values).into_py(py))
            .unwrap_or_else(|| py.None()),
        "batch_ids" => payload
            .batch_ids
            .map(|values| PyArray1::from_vec_bound(py, values).into_py(py))
            .unwrap_or_else(|| py.None()),
    );
    Ok(d.into())
}

fn write_tile_tables(
    d: &Bound<'_, PyDict>,
    feature_table: &serde_json::Value,
    batch_table: Option<&serde_json::Value>,
) -> PyResult<()> {
    set_dict_fields!(d; items
        "feature_table" => serde_json::to_string(feature_table).unwrap_or_default(),
        "batch_table" => batch_table
            .map(serde_json::to_string)
            .transpose()
            .unwrap_or_default(),
    );
    Ok(())
}
