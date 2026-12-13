//! Error types for Point Cloud module

pub type PointCloudResult<T> = Result<T, PointCloudError>;

#[derive(Debug, thiserror::Error)]
pub enum PointCloudError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Invalid COPC: {0}")]
    InvalidCopc(String),
    #[error("Invalid EPT: {0}")]
    InvalidEpt(String),
    #[error("Invalid LAZ: {0}")]
    InvalidLaz(String),
    #[error("Unsupported: {0}")]
    Unsupported(String),
    #[error("HTTP error: {0}")]
    Http(String),
}
