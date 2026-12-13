use super::*;

pub(super) fn register_tiles3d_py_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_functions!(m; decode_b3dm_py, tiles3d_traverse_py, decode_pnts_py);
    Ok(())
}
