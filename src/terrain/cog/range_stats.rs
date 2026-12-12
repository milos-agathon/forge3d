//! Aggregate request/cache statistics for [`super::range_reader::RangeReader`].

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Statistics for range reader operations.
#[derive(Debug, Default)]
pub struct RangeReaderStats {
    pub requests: AtomicU64,
    pub bytes_fetched: AtomicU64,
    pub cache_hits: AtomicU64,
    pub(crate) cached_bytes: AtomicU64,
    pub(crate) disk_cached_bytes: AtomicU64,
    pub total_latency_ms: AtomicU64,
}

impl RangeReaderStats {
    pub fn requests(&self) -> u64 {
        self.requests.load(Relaxed)
    }

    pub fn bytes_fetched(&self) -> u64 {
        self.bytes_fetched.load(Relaxed)
    }

    pub fn cache_hits(&self) -> u64 {
        self.cache_hits.load(Relaxed)
    }

    pub fn cached_bytes(&self) -> u64 {
        self.cached_bytes.load(Relaxed)
    }

    pub fn disk_cached_bytes(&self) -> u64 {
        self.disk_cached_bytes.load(Relaxed)
    }

    pub fn avg_latency_ms(&self) -> f64 {
        let reqs = self.requests();
        select_value!(reqs == 0 =>
            0.0; otherwise self.total_latency_ms.load(Relaxed) as f64 / reqs as f64)
    }
}
