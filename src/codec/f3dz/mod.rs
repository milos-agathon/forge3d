//! F3DZ v1: deterministic, error-bounded DEM compression.

pub mod decode;
pub mod encode;
pub mod format;
pub mod gpu;
pub mod predict;
pub mod rans;

pub use decode::{decode_dem, DecodedDem};
pub use encode::{base_only_stream, encode_dem, EncodeOptions};

/// Structured F3DZ failures. Decode paths fail closed: corrupt or
/// contract-incompatible data never produces a stale or interpolated height.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum F3dzError {
    #[error("invalid_argument: {0}")]
    InvalidArgument(String),
    #[error("invalid_header: {0}")]
    InvalidHeader(String),
    #[error("corrupt_page: page={page} reason={reason}")]
    CorruptPage { page: usize, reason: String },
    #[error(
        "epsilon_mismatch: requested_bits=0x{requested_bits:08x} stream_bits=0x{stream_bits:08x}"
    )]
    EpsilonMismatch {
        requested_bits: u32,
        stream_bits: u32,
    },
    #[error("unsupported_version: f3dz/{0}")]
    UnsupportedVersion(u16),
    #[error("truncated_stream: needed={needed} available={available}")]
    Truncated { needed: usize, available: usize },
    #[error("gpu_unavailable: {0}")]
    GpuUnavailable(String),
}

impl F3dzError {
    message_constructors! {
        argument => InvalidArgument,
        header => InvalidHeader,
        gpu => GpuUnavailable,
    }
}

pub type F3dzResult<T> = Result<T, F3dzError>;
