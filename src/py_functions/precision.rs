use super::super::*;

#[pyfunction]
/// Run the selected backend's double-float exactness canary.
pub(crate) fn dd_selftest(py: Python<'_>) -> PyResult<PyObject> {
    let report = py
        .allow_threads(crate::core::dd::selftest)
        .map_err(PyErr::from)?;
    let dict = PyDict::new_bound(py);
    set_dict_fields!(dict, report; passed, backend, adapter);
    dict.set_item("two_prod_variant", report.two_prod_variant.as_str())?;
    set_dict_fields!(dict, report; shader_label, shader_hash, canary_count, mismatch_count);
    set_dict_fields!(dict; items
        "rejected_variants" => report
            .rejected_variants
            .iter()
            .map(|variant| variant.as_str())
            .collect::<Vec<_>>(),
        "failure_details" => report.failure_details,
    );
    Ok(dict.into_py(py))
}

#[pyfunction(signature = (operation, n=100_000_000))]
/// Prove one double-float operation over generated and adversarial vectors.
pub(crate) fn dd_harness(py: Python<'_>, operation: &str, n: u64) -> PyResult<PyObject> {
    let report = py
        .allow_threads(|| crate::core::dd::harness(operation, n))
        .map_err(PyErr::from)?;
    let dict = PyDict::new_bound(py);
    dict.set_item("operation", report.operation.as_str())?;
    set_dict_fields!(dict, report; backend, adapter);
    dict.set_item("two_prod_variant", report.two_prod_variant.as_str())?;
    set_dict_fields!(dict, report;
        shader_label, shader_hash, generated_count, adversarial_count, mismatch_count, max_err_u2,
        cited_bound_u2, certificate_json
    );
    Ok(dict.into_py(py))
}

#[pyfunction(signature = (frames=1_000))]
/// Run the Everest ECEF absolute-coordinate jitter demonstration.
pub(crate) fn dd_jitter_demo(py: Python<'_>, frames: u32) -> PyResult<PyObject> {
    let report = py
        .allow_threads(|| crate::core::dd::jitter_demo(frames))
        .map_err(PyErr::from)?;
    let dict = PyDict::new_bound(py);
    set_dict_fields!(dict, report;
        dd_errors_px, f32_errors_px, dd_max_error_px, f32_max_error_px, raw_over_one_px, dd_hash_a,
        dd_hash_b, backend, shader_label, certificate_json
    );
    Ok(dict.into_py(py))
}
