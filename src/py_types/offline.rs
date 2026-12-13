use super::super::*;

/// These results can only be constructed by the renderer. The same field list
/// defines their Rust constructors, Python getters and dictionary order.
macro_rules! offline_result {
    ($name:ident { $($field:ident: $ty:ty,)+ } $repr:literal) => {
        crate::py_types::mapped_result! {
            #[pyclass(get_all, module = "forge3d._forge3d")]
            pub struct $name { $($field: $ty,)+ }
            unknown_key = |key: &str| PyValueError::new_err(
                format!("Unknown {} key: {key}", stringify!($name))
            );
        }

        impl $name {
            pub(crate) fn new($($field: $ty),+) -> Self {
                Self { $($field,)+ }
            }
        }

        #[pymethods]
        impl $name {
            #[new]
            fn py_new() -> PyResult<Self> {
                Err(PyRuntimeError::new_err(concat!(
                    stringify!($name), " objects are constructed internally by forge3d"
                )))
            }

            fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<PyObject> {
                self.value_for_key(py, key)
            }

            fn as_dict(&self, py: Python<'_>) -> PyResult<PyObject> {
                self.as_dict_impl(py)
            }

            fn __repr__(&self) -> String {
                format!($repr, $(self.$field),+)
            }
        }
    };
}

offline_result! {
    OfflineBatchResult {
        total_samples: u32,
        batch_time_ms: f64,
    }
    "OfflineBatchResult(total_samples={}, batch_time_ms={:.3})"
}

offline_result! {
    OfflineMetrics {
        total_samples: u32,
        mean_delta: f32,
        p95_delta: f32,
        max_tile_delta: f32,
        converged_tile_ratio: f32,
    }
    "OfflineMetrics(total_samples={}, mean_delta={:.6}, p95_delta={:.6}, max_tile_delta={:.6}, converged_tile_ratio={:.3})"
}
