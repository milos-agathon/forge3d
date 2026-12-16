//! Terrain render pipelines shared by every terrain scene on one device.
//!
//! A single `MapScene` render builds a fresh terrain scene, and each scene used
//! to compile its own forward and AOV pipelines from the ~7,000-line terrain
//! shader. Besides that CPU cost, a paravirtual Metal device (hosted macOS
//! runners) finishes compiling a pipeline on the GPU timeline the first time
//! it draws: 5 to 9 s for the terrain AOV pipeline, against the macOS GPU
//! watchdog's 10 s limit (P0.5c). Sharing compiles each variant once per
//! device instead of once per render.
//!
//! Every terrain bind group layout is built from the device alone, and
//! wgpu-core pools explicit bind group layouts with identical entries, so a
//! pipeline built by one scene accepts every other scene's bind groups on the
//! same device. A key holds everything else that selects a pipeline.

use super::aov::AovPipelineKey;
use super::pipeline_cache::ForwardGeometry;
use anyhow::Result;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SharedPipelineKey {
    Forward {
        geometry: ForwardGeometry,
        color_format: wgpu::TextureFormat,
        sample_count: u32,
    },
    Aov(AovPipelineKey),
}

struct Entry {
    device: Weak<wgpu::Device>,
    key: SharedPipelineKey,
    pipeline: Arc<wgpu::RenderPipeline>,
}

static PIPELINES: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

fn pipelines() -> MutexGuard<'static, Vec<Entry>> {
    PIPELINES.lock().unwrap_or_else(|poison| poison.into_inner())
}

fn find(
    entries: &[Entry],
    device: &Arc<wgpu::Device>,
    key: SharedPipelineKey,
) -> Option<Arc<wgpu::RenderPipeline>> {
    entries
        .iter()
        .find(|entry| {
            entry.key == key
                && entry.device.upgrade().is_some_and(|owner| Arc::ptr_eq(&owner, device))
        })
        .map(|entry| Arc::clone(&entry.pipeline))
}

/// The pipeline for `key` on `device`, built by `create` the first time.
/// A failed build is not cached, so the next request tries again.
pub(super) fn shared_render_pipeline(
    device: &Arc<wgpu::Device>,
    key: SharedPipelineKey,
    create: impl FnOnce() -> Result<wgpu::RenderPipeline>,
) -> Result<Arc<wgpu::RenderPipeline>> {
    {
        let mut entries = pipelines();
        entries.retain(|entry| entry.device.strong_count() > 0);
        if let Some(pipeline) = find(&entries, device, key) {
            return Ok(pipeline);
        }
    }
    // Compile outside the lock: it takes seconds, and other keys must not wait.
    let pipeline = Arc::new(create()?);
    let mut entries = pipelines();
    if let Some(existing) = find(&entries, device, key) {
        return Ok(existing);
    }
    entries.push(Entry {
        device: Arc::downgrade(device),
        key,
        pipeline: Arc::clone(&pipeline),
    });
    Ok(pipeline)
}
