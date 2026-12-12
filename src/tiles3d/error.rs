//! Error types for 3D Tiles module

/// Result type for 3D Tiles operations
pub type Tiles3dResult<T> = Result<T, Tiles3dError>;

/// Errors that can occur during 3D Tiles operations
#[derive(Debug, thiserror::Error)]
pub enum Tiles3dError {
    /// IO error reading tileset or tile files
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parsing error
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Invalid tileset structure
    #[error("Invalid tileset: {0}")]
    InvalidTileset(String),
    /// Invalid b3dm payload
    #[error("Invalid b3dm: {0}")]
    InvalidB3dm(String),
    /// Invalid pnts payload
    #[error("Invalid pnts: {0}")]
    InvalidPnts(String),
    /// Invalid glTF data
    #[error("Invalid glTF: {0}")]
    InvalidGltf(String),
    /// Unsupported feature
    #[error("Unsupported: {0}")]
    Unsupported(String),
    /// HTTP error for remote tilesets
    #[error("HTTP error: {0}")]
    Http(String),
    /// Decoded content exceeds the configured resident cache budget.
    #[error("Cache budget exceeded: tile needs {needed} bytes, budget is {budget} bytes")]
    CacheBudget { needed: usize, budget: usize },
}
