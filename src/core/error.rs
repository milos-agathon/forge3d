//! Central error handling for forge3d renderer
//!
//! Provides a unified RenderError enum with consistent categorization
//! and conversion to Python exceptions via PyO3.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

/// Centralized error type for all renderer operations
#[derive(thiserror::Error, Debug)]
pub enum RenderError {
    #[error("Device error: {0}")]
    Device(String),

    #[error("Upload error: {0}")]
    Upload(String),

    #[error("Render error: {0}")]
    Render(String),

    #[error("Readback error: {0}")]
    Readback(String),

    #[error("Memory budget exceeded: {0}")]
    Budget(String),

    #[error("Degraded capability: {0}")]
    DegradedCapability(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

#[cfg(feature = "extension-module")]
pyo3::create_exception!(
    _forge3d,
    MemoryBudgetExceeded,
    pyo3::exceptions::PyRuntimeError
);
#[cfg(feature = "extension-module")]
pyo3::create_exception!(
    _forge3d,
    DegradedCapability,
    pyo3::exceptions::PyRuntimeError
);

impl RenderError {
    /// Convert RenderError to PyErr with categorized prefixes
    pub fn to_py_err(self) -> PyErr {
        apply_if!(let Some(code) = self.device_code() => return Self::coded_py_err(code, &self));
        // Typed exception mappings for the memory-budget and degraded-capability
        // paths so Python callers can catch them precisely.
        #[cfg(feature = "extension-module")]
        match &self {
            RenderError::Budget(msg) => return MemoryBudgetExceeded::new_err(msg.clone()),
            RenderError::DegradedCapability(msg) => {
                return DegradedCapability::new_err(msg.clone())
            }
            _ => {}
        }

        let category = match &self {
            RenderError::Device(_) => "Device",
            RenderError::Upload(_) => "Upload",
            RenderError::Render(_) => "Render",
            RenderError::Readback(_) => "Readback",
            RenderError::Budget(_) => "Budget",
            RenderError::DegradedCapability(_) => "DegradedCapability",
            RenderError::Io(_) => "IO",
        };

        PyRuntimeError::new_err(format!("[{}] {}", category, self))
    }

    /// Convenience constructors for common error types
    pub fn device<T: ToString>(msg: T) -> Self {
        RenderError::Device(msg.to_string())
    }

    pub(crate) fn device_coded(code: &str, message: impl std::fmt::Display) -> Self {
        Self::device(format!("{code}: {message}"))
    }

    pub(crate) fn device_code(&self) -> Option<&str> {
        let_or!(Self::Device(message) = self => return None);
        let (code, _) = message.split_once(": ")?;
        matches!(
            code,
            "device_lost" | "stale_device_generation" | "device_recovery_adapter_changed"
        )
        .then_some(code)
    }

    pub(crate) fn coded_py_err(code: &str, render_error: &Self) -> PyErr {
        let error = PyRuntimeError::new_err(render_error.to_string());
        Python::with_gil(|py| error.value_bound(py).setattr("code", code))
            .expect("RuntimeError supports attributes");
        error
    }

    pub fn upload<T: ToString>(msg: T) -> Self {
        RenderError::Upload(msg.to_string())
    }

    pub fn render<T: ToString>(msg: T) -> Self {
        RenderError::Render(msg.to_string())
    }

    pub fn readback<T: ToString>(msg: T) -> Self {
        RenderError::Readback(msg.to_string())
    }

    pub fn budget<T: ToString>(msg: T) -> Self {
        RenderError::Budget(msg.to_string())
    }

    pub fn degraded_capability<T: ToString>(msg: T) -> Self {
        RenderError::DegradedCapability(msg.to_string())
    }

    pub fn io<T: ToString>(msg: T) -> Self {
        RenderError::Io(std::io::Error::new(
            std::io::ErrorKind::Other,
            msg.to_string(),
        ))
    }
}

impl From<RenderError> for PyErr {
    fn from(err: RenderError) -> Self {
        err.to_py_err()
    }
}

/// Result type alias for renderer operations
pub type RenderResult<T> = Result<T, RenderError>;

/// Convert a missing value or an explicitly discarded error to the same diagnostic.
/// Only failed operations allocate strings or construct Python exceptions.
pub(crate) trait OrError<T>: Sized {
    fn or_error<E>(self, failure: impl FnOnce() -> E) -> Result<T, E>;

    fn or_message<E>(self, make: impl FnOnce(String) -> E, message: &str) -> Result<T, E> {
        self.or_error(|| make(message.to_owned()))
    }

    fn or_render_error(self, message: &str) -> RenderResult<T> {
        self.or_error(|| RenderError::render(message))
    }

    fn or_budget_error(self, message: &str) -> RenderResult<T> {
        self.or_error(|| RenderError::budget(message))
    }

    fn or_failure(self, message: &'static str) -> anyhow::Result<T> {
        self.or_error(|| anyhow::anyhow!(message))
    }

    fn or_string_error(self, message: &str) -> Result<T, String> {
        self.or_error(|| message.to_owned())
    }

    fn or_runtime_error(self, message: &'static str) -> PyResult<T> {
        self.or_error(|| PyRuntimeError::new_err(message))
    }

    #[cfg(feature = "extension-module")]
    fn or_value_error(self, message: &'static str) -> PyResult<T> {
        self.or_error(|| pyo3::exceptions::PyValueError::new_err(message))
    }
}

impl<T> OrError<T> for Option<T> {
    fn or_error<E>(self, failure: impl FnOnce() -> E) -> Result<T, E> {
        self.ok_or_else(failure)
    }
}

impl<T, F> OrError<T> for Result<T, F> {
    fn or_error<E>(self, failure: impl FnOnce() -> E) -> Result<T, E> {
        self.map_err(|_| failure())
    }
}

/// Preserve the underlying error text when crossing an API boundary.
pub(crate) fn error_string(error: impl ToString) -> String {
    error.to_string()
}

pub(crate) fn string_context<E: std::fmt::Display>(
    context: &'static str,
) -> impl FnOnce(E) -> String {
    move |error| format!("{context}: {error}")
}

pub(crate) fn runtime_error(error: impl ToString) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

#[cfg(feature = "extension-module")]
pub(crate) fn value_error(error: impl ToString) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(error.to_string())
}

/// Include the entire error chain at the Python boundary.
#[cfg(feature = "extension-module")]
pub(crate) fn detailed_error(error: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(format!("{error:#}"))
}

#[cfg(feature = "extension-module")]
pub(crate) fn detailed_context<E: std::fmt::Display>(
    context: &'static str,
) -> impl FnOnce(E) -> PyErr {
    move |error| PyRuntimeError::new_err(format!("{context}: {error:#}"))
}

pub(crate) fn runtime_context<E: std::fmt::Display>(
    context: &'static str,
) -> impl FnOnce(E) -> PyErr {
    move |error| PyRuntimeError::new_err(format!("{context}: {error}"))
}
