//! Detect Metal refusing this process's GPU work.
//!
//! When the macOS GPU watchdog kills a command buffer that ran too long
//! ("command timeout detected", then "GPU hang ... HardwareDiagnosisReport"),
//! Metal aborts every later command buffer of the process with
//! `kIOGPUCommandBufferCallbackErrorSubmissionsIgnored`. wgpu-hal 0.19 never
//! reads a command buffer's status, so wgpu reports those submissions as
//! complete and every readback returns whatever the buffer held before:
//! blank frames and zero counts, without an error. Hosted macOS runners hit
//! this on their paravirtual GPU (P0.5c).
//!
//! After each completed wait the engine commits one blit that fills a
//! four-byte shared buffer on the same `MTLDevice`, through a queue of its own,
//! and checks that it completed and wrote the value. Nothing else touches the
//! sentinel queue or buffer, so it never interferes with wgpu's resources.

use std::sync::Mutex;

const FILL: u8 = 0xA5;

struct Sentinel {
    device: usize,
    queue: metal::CommandQueue,
    word: metal::Buffer,
}

static SENTINEL: Mutex<Option<Sentinel>> = Mutex::new(None);

/// Describe why Metal did not execute a sentinel blit on `device`'s
/// `MTLDevice`, or `None` when it did (or `device` is not a Metal device).
pub(crate) fn ignored_work(device: &wgpu::Device) -> Option<String> {
    // SAFETY: the HAL borrow is used only inside the callback, which reads the
    // raw MTLDevice to create the sentinel's own queue and buffer. No wgpu
    // object is created, retained or destroyed through it.
    unsafe {
        device.as_hal::<wgpu::hal::api::Metal, _, _>(|hal| {
            let hal = hal?;
            let raw = hal.raw_device().lock();
            probe(&raw)
        })
    }
    .flatten()
}

fn probe(raw: &metal::Device) -> Option<String> {
    metal::objc::rc::autoreleasepool(|| {
        let key = &**raw as *const metal::DeviceRef as usize;
        let mut slot = SENTINEL.lock().unwrap_or_else(|poison| poison.into_inner());
        if slot.as_ref().map(|sentinel| sentinel.device) != Some(key) {
            *slot = Some(Sentinel {
                device: key,
                queue: raw.new_command_queue(),
                word: raw.new_buffer(4, metal::MTLResourceOptions::StorageModeShared),
            });
        }
        let sentinel = slot.as_ref().expect("the sentinel was created above");
        let word = sentinel.word.contents().cast::<u32>();
        // SAFETY: a four-byte shared-storage buffer owned by the sentinel. The
        // lock serializes its use, and no GPU work on it is in flight here.
        unsafe { word.write_volatile(0) };
        let command = sentinel.queue.new_command_buffer();
        let blit = command.new_blit_command_encoder();
        blit.fill_buffer(&sentinel.word, metal::NSRange::new(0, 4), FILL);
        blit.end_encoding();
        command.commit();
        command.wait_until_completed();
        let status = command.status();
        // SAFETY: as above; the blit has completed or failed.
        let value = unsafe { word.read_volatile() };
        (status != metal::MTLCommandBufferStatus::Completed
            || value != u32::from_ne_bytes([FILL; 4]))
        .then(|| format!("a sentinel blit ended {status:?} and left {value:#010x}"))
    })
}
