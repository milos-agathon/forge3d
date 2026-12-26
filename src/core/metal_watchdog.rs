//! Detect Metal refusing a queue's GPU work.
//!
//! When the macOS GPU watchdog kills command buffers that run too long
//! ("command timeout detected", then "GPU hang ... HardwareDiagnosisReport"),
//! Metal aborts every later command buffer on that queue with
//! `kIOGPUCommandBufferCallbackErrorSubmissionsIgnored`. wgpu-hal 0.19 never
//! reads a command buffer's status, so wgpu reports that work as complete and
//! every readback returns whatever its buffer held before: blank frames and
//! zero counts, with no error. Hosted macOS runners hit this on their
//! paravirtual GPU (P0.5c). The refusal belongs to the queue: a new device's
//! queue executes normally, so marking the generation lost lets the next
//! lease recover.
//!
//! The sentinel copies a fresh nonce through the device's own queue and reads
//! it back. Metal executed the queue's work only if the nonce arrives.

use crate::core::resource_tracker::{
    tracked_create_unmapped_buffer, tracked_readback_buffer, TrackedBuffer,
};
use std::sync::{mpsc, Arc, Mutex, Weak};

const WORD: u64 = std::mem::size_of::<u32>() as u64;

struct Sentinel {
    device: Weak<wgpu::Device>,
    queue: Weak<wgpu::Queue>,
    state: Arc<Mutex<SentinelState>>,
}

struct SentinelState {
    source: TrackedBuffer,
    readback: TrackedBuffer,
    nonce: u32,
}

static SENTINELS: Mutex<Vec<Sentinel>> = Mutex::new(Vec::new());

fn sentinels() -> std::sync::MutexGuard<'static, Vec<Sentinel>> {
    SENTINELS.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// Check this Metal device's queue from now on.
pub(crate) fn watch(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>) {
    let buffers = tracked_create_unmapped_buffer(
        device,
        "forge3d.metal_watchdog.source",
        WORD,
        wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    )
    .and_then(|source| {
        tracked_readback_buffer(device, "forge3d.metal_watchdog.readback", WORD)
            .map(|readback| (source, readback))
    });
    let (source, readback) = match buffers {
        Ok(buffers) => buffers,
        Err(error) => {
            crate::core::degradation::record_degradation(
                "metal_watchdog_unavailable",
                "forge3d.metal_watchdog",
                &format!("the sentinel buffers could not be allocated: {error}"),
            );
            return;
        }
    };
    let mut all = sentinels();
    prune(&mut all);
    all.push(Sentinel {
        device: Arc::downgrade(device),
        queue: Arc::downgrade(queue),
        state: Arc::new(Mutex::new(SentinelState { source, readback, nonce: 0 })),
    });
}

/// Drop the sentinels of dropped devices; their buffers keep the device's
/// GPU memory alive.
fn prune(all: &mut Vec<Sentinel>) {
    all.retain(|sentinel| sentinel.device.strong_count() > 0);
}

/// Describe why the queue of `device` did not execute a sentinel copy, or
/// `None` when it did. Devices that are not watched, and a check already
/// running on this sentinel (including re-entry from a mapping callback),
/// report `None`.
pub(crate) fn ignored_work(device: &wgpu::Device) -> Option<String> {
    let (queue, state) = {
        let mut all = sentinels();
        prune(&mut all);
        let sentinel = all.iter().find(|sentinel| {
            sentinel.device.upgrade().is_some_and(|watched| std::ptr::eq(&*watched, device))
        })?;
        (sentinel.queue.upgrade()?, Arc::clone(&sentinel.state))
    };
    let mut state = state.try_lock().ok()?;
    state.nonce = state.nonce.wrapping_add(1).max(1);
    let nonce = state.nonce;
    queue.write_buffer(&state.source, 0, &nonce.to_ne_bytes());
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("forge3d.metal_watchdog.copy"),
    });
    encoder.copy_buffer_to_buffer(&state.source, 0, &state.readback, 0, WORD);
    queue.submit(Some(encoder.finish()));
    let (sender, receiver) = mpsc::channel();
    state.readback.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    let mapped = loop {
        // wgpu reports Metal-ignored work as complete, so this returns.
        device.poll(wgpu::Maintain::Poll);
        match receiver.try_recv() {
            Ok(result) => break result,
            Err(mpsc::TryRecvError::Empty) => std::thread::yield_now(),
            Err(mpsc::TryRecvError::Disconnected) => {
                return Some("the sentinel mapping callback was lost".to_owned());
            }
        }
    };
    if let Err(error) = mapped {
        return Some(format!("the sentinel mapping failed: {error:?}"));
    }
    let value = {
        let bytes = state.readback.slice(..).get_mapped_range();
        u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    };
    state.readback.unmap();
    (value != nonce).then(|| {
        format!("a sentinel copy of {nonce:#010x} through the queue read back {value:#010x}")
    })
}
