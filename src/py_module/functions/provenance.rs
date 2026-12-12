use super::*;

pub(super) fn register_provenance_py_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_functions!(m; seal_provenance, verify_provenance);
    Ok(())
}
