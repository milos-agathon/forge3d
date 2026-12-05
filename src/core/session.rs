// src/session.rs
// PyO3 session wrapper managing shared GPU context
// Exists to expose a simple GPU session object to Python callers
// RELEVANT FILES: src/gpu.rs, python/forge3d/__init__.py, tests/test_session.py, python/forge3d/terrain_params.py
#[cfg(feature = "extension-module")]
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError};
#[cfg(feature = "extension-module")]
use pyo3::prelude::*;
#[cfg(feature = "extension-module")]
use std::sync::Arc;

/// GPU session managing device lifecycle.
#[cfg(feature = "extension-module")]
#[pyclass(module = "forge3d._forge3d", name = "Session")]
pub struct Session {
    pub(crate) context: Arc<super::gpu::GpuGeneration>,
    window: bool,
}

#[cfg(feature = "extension-module")]
#[pymethods]
impl Session {
    /// Create a new GPU session.
    ///
    /// Args:
    ///     window: If True, create a windowed session (not implemented yet)
    ///     backend: Optional backend selection ("vulkan", "metal", "dx12", "gl")
    #[new]
    #[pyo3(signature = (window=false, backend=None))]
    pub fn new(window: bool, backend: Option<&str>) -> PyResult<Self> {
        if window {
            return Err(PyNotImplementedError::new_err(
                "Windowed sessions not yet supported. Use window=False for offscreen rendering.",
            ));
        }

        // An explicit request can establish the backend at initialization or
        // redirect recovery when the caller opts in after a loss.
        if let Some(name) = backend {
            let requested = name.to_ascii_lowercase();
            match super::gpu::current_generation() {
                Some(context) => {
                    let active = format!("{:?}", context.adapter.get_info().backend).to_lowercase();
                    if active != requested {
                        if context.loss().is_none() {
                            return Err(PyRuntimeError::new_err(format!(
                                "Session(backend='{name}') conflicts with the already-initialized \
                                 '{active}' GPU context. Set WGPU_BACKENDS before first use instead."
                            )));
                        }
                        if !super::gpu::allow_recovery_adapter_change() {
                            return Err(super::error::RenderError::device_coded(
                                "device_recovery_adapter_changed",
                                format!("lost generation {} used {active}; requested {requested}", context.number),
                            ).into());
                        }
                        std::env::set_var("WGPU_BACKENDS", &requested);
                    }
                }
                None => std::env::set_var("WGPU_BACKENDS", &requested),
            }
        }

        let context = super::gpu::try_ctx_generation()?;

        Ok(Self { context, window })
    }

    /// Get session information string.
    pub fn info(&self) -> PyResult<String> {
        let adapter_info = self.context.adapter.get_info();
        Ok(format!(
            "Session(backend={:?}, device='{}', type={:?}, window={})",
            adapter_info.backend, adapter_info.name, adapter_info.device_type, self.window
        ))
    }

    /// Get adapter name.
    #[getter]
    pub fn adapter_name(&self) -> PyResult<String> {
        Ok(self.context.adapter.get_info().name)
    }

    /// Get backend name.
    #[getter]
    pub fn backend(&self) -> PyResult<String> {
        Ok(format!("{:?}", self.context.adapter.get_info().backend))
    }

    /// Get device type.
    #[getter]
    pub fn device_type(&self) -> PyResult<String> {
        Ok(format!("{:?}", self.context.adapter.get_info().device_type))
    }

    /// Python repr for debugging.
    fn __repr__(&self) -> PyResult<String> {
        self.info()
    }
}
