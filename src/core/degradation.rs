//! Global degradation sink: every fallback/placeholder/absent-capability path
//! records a structured entry here; the RenderCertificate drains it.
use serde::Serialize;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Degradation {
    pub kind: String,
    pub name: String,
    pub consequence: String,
}

static SINK: Mutex<Vec<Degradation>> = Mutex::new(Vec::new());
// The historical sink deduplicates entries. A render attempt needs to
// distinguish a repeated failure from a diagnostic left by an earlier job.
static GPU_ERROR_EPOCH: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "extension-module")]
pub(crate) fn gpu_error_epoch() -> u64 {
    GPU_ERROR_EPOCH.load(Ordering::Acquire)
}

thread_local! {
    static CAPTURE: RefCell<Option<Vec<Degradation>>> = const { RefCell::new(None) };
}

/// Record a degradation. Deduplicated on (kind, name) so per-frame fallbacks
/// do not flood the certificate.
pub fn record_degradation(kind: &str, name: &str, consequence: &str) {
    let entry = Degradation {
        kind: kind.to_string(),
        name: name.to_string(),
        consequence: consequence.to_string(),
    };
    record_global(&entry);
    CAPTURE.with(|capture| {
        if let Some(captured) = capture.borrow_mut().as_mut() {
            if !captured.iter().any(|d| d.kind == kind && d.name == name) {
                captured.push(entry);
            }
        }
    });
}

/// Device-loss callbacks can run outside the render that owned the device.
/// Attribute their records to a certificate when recovery is observed there.
pub(crate) fn record_process_degradation(kind: &str, name: &str, consequence: &str) {
    record_global(&Degradation {
        kind: kind.to_owned(),
        name: name.to_owned(),
        consequence: consequence.to_owned(),
    });
}

fn record_global(entry: &Degradation) {
    let mut sink = SINK.lock().unwrap_or_else(|p| p.into_inner());
    if !sink
        .iter()
        .any(|d| d.kind == entry.kind && d.name == entry.name)
    {
        sink.push(entry.clone());
    }
    if matches!(entry.kind.as_str(), "uncaptured_gpu_error" | "validation_error" | "device_lost") {
        GPU_ERROR_EPOCH.fetch_add(1, Ordering::Release);
    }
}

pub fn degradations_snapshot() -> Vec<Degradation> {
    SINK.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

pub fn begin_degradation_capture() {
    CAPTURE.with(|capture| *capture.borrow_mut() = Some(Vec::new()));
}

pub(crate) fn active_capture_is_clean() -> bool {
    CAPTURE.with(|capture| capture.borrow().as_ref().is_some_and(Vec::is_empty))
}

pub fn finish_degradation_capture() -> Vec<Degradation> {
    CAPTURE.with(|capture| capture.borrow_mut().take().unwrap_or_default())
}

#[cfg(feature = "extension-module")]
pub(crate) fn swap_degradation_capture(
    value: Option<Vec<Degradation>>,
) -> Option<Vec<Degradation>> {
    CAPTURE.with(|capture| capture.replace(value))
}

pub fn abort_degradation_capture() {
    CAPTURE.with(|capture| {
        capture.borrow_mut().take();
    });
}

/// Reset the sink. Exposed to Python so tests can isolate renders.
pub fn clear_degradations() {
    SINK.lock().unwrap_or_else(|p| p.into_inner()).clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dedup_on_kind_and_name() {
        clear_degradations();
        record_degradation("capability_absent", "timestamp_query", "a");
        record_degradation("capability_absent", "timestamp_query", "b");
        record_degradation("cpu_fallback", "timestamp_query", "c");
        assert_eq!(degradations_snapshot().len(), 2);
        clear_degradations();
    }

    #[test]
    fn degradation_capture_is_render_local() {
        clear_degradations();
        record_degradation("pre_render", "excluded", "before");
        record_degradation("repeated", "included", "before");

        begin_degradation_capture();
        record_degradation("repeated", "included", "during");
        record_degradation("in_render", "included", "during");
        let captured = finish_degradation_capture();

        assert!(!captured.iter().any(|d| d.name == "excluded"));
        assert!(captured
            .iter()
            .any(|d| d.kind == "repeated" && d.name == "included"));
        assert!(captured.iter().any(|d| d.kind == "in_render"));
        clear_degradations();
    }
}
