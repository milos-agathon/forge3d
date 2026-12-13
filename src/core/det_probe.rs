//! TERRA-DETERMINATA arithmetic canary.
//!
//! `run_det_probe` dispatches `src/shaders/det_probe.wgsl` (assembled with the
//! determinism include) on the active adapter and reads back a fixed 256-byte
//! result buffer. The host hashes those bytes as `probe_sha256`. Because the
//! identical WGSL also runs in browser WebGPU
//! (`tools/determinism_browser/det_probe.js`), the probe hash is a real,
//! executed cross-implementation arithmetic-identity leg — much cheaper to run
//! in a browser than a full terrain frame, and it localizes which helper
//! diverged when two backends disagree.

use crate::core::gpu_types::{DeviceSetup as _, RenderPassExt as _, EncoderCopies as _};
use crate::core::{gpu::read_mapped_vec, gpu_types::{labeled_encoder, dispatch_single_group}};
use crate::core::provenance::sha256_hex;

use crate::core::error::{RenderError, RenderResult};
use wgpu::{Device, Queue};

/// Number of f32 lanes the probe writes (`array<vec4<f32>, 16>`).
pub const DET_PROBE_OUTPUT_BYTES: u64 = 16 * 16;

/// Assembled probe shader source (determinism include + canary). Public so the
/// browser harness can be kept byte-identical with the native leg.
pub fn det_probe_shader_source() -> String {
    crate::shader_sources::assemble_parts(&crate::shader_sources::det_probe_parts())
}

/// Assembled raster-canary shader source (determinism include + raster pass).
pub fn det_raster_shader_source() -> String {
    crate::shader_sources::assemble_parts(&crate::shader_sources::det_raster_parts())
}

/// Raster canary output extent (square).
pub const DET_RASTER_SIZE: u32 = 64;
/// Bytes per row: 64 px * 16 B (rgba32float). Aligned to
/// `COPY_BYTES_PER_ROW_ALIGNMENT` (256). Raw f32 lanes — an 8-bit unorm
/// target would quantize away the one-ULP divergences this canary exists to
/// catch.
pub const DET_RASTER_ROW_BYTES: u64 = DET_RASTER_SIZE as u64 * 16;
/// Total readback size: 64 rows of 1024 bytes.
pub const DET_RASTER_READBACK_BYTES: u64 = DET_RASTER_ROW_BYTES * DET_RASTER_SIZE as u64;

/// The committed arithmetic-canary golden: every deterministic-mode context
/// must reproduce this `probe_sha256` or refuse to run. Measured on real
/// hardware (NVIDIA RTX 3070, Vulkan, driver 595.95 — see
/// `tools/determinism_browser/` for the browser leg running the identical
/// WGSL); update only deliberately, with the adapter evidence.
pub const EXPECTED_DET_PROBE_SHA256: &str =
    "f94de1bffbf3383447e63c8db2fa6f9c891af406303303ec0cc9c2fc9d729aeb";

pub const EXPECTED_DET_RASTER_SHA256: &str =
    "298a84780b271bfa0633e50507bc1209ed17fbed4a68c1afb5a7d38f0b23875a";

/// Run the canary on the active GPU context. Returns `(raw_bytes, sha256_hex)`.
///
/// Callers are expected to run under deterministic mode with the backend pinned.
pub fn run_det_probe() -> RenderResult<(Vec<u8>, String)> {
    let ctx = crate::core::gpu::try_ctx_generation()?;
    ctx.run_on_live_device(|| run_det_probe_on(&ctx.device, &ctx.queue))
}

/// `run_det_probe` on an explicit device/queue, so the deterministic-mode
/// context gate can run the canary before `GpuContext` is committed.
pub(crate) fn run_det_probe_on(device: &Device, queue: &Queue) -> RenderResult<(Vec<u8>, String)> {
    use crate::core::gpu_types::{descriptor, layout};
    let shader = device.registered_shader("det_probe.shader", &det_probe_shader_source());

    let bind_group_layout = device.bind_group_layout(
        "det_probe.bind_group_layout", &[layout::compute::storage(0, false)],
    );
    let pipeline_layout = device.pipeline_layout("det_probe.pipeline_layout", &[&bind_group_layout]);
    let pipeline = crate::core::shader_registry::try_create_compute_pipeline_scoped(
        device,
        &descriptor::compute_main("det_probe.pipeline", Some(&pipeline_layout), &shader),
    )
    .map_err(format_error!(block error => RenderError::render;
        "det_probe compute pipeline creation failed: {error}"
    ))?;

    let output_buffer = crate::core::resource_tracker::StorageBufferUsage::COPY_SRC
        .allocate(device, "det_probe.output", DET_PROBE_OUTPUT_BYTES)?;
    let readback_buffer = device.tracked_readback("det_probe.readback", DET_PROBE_OUTPUT_BYTES)?;

    let bind_group =
        device.bind_buffers("det_probe.bind_group", &bind_group_layout, [(0, &output_buffer)]);

    let mut encoder = labeled_encoder(device, "det_probe.encoder");
    {
        let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass("det_probe.pass"));
        dispatch_single_group(&mut pass, &pipeline, &bind_group, [4, 4, 1]);
    }
    encoder.copy_buffer_prefix(&output_buffer, &readback_buffer, DET_PROBE_OUTPUT_BYTES);
    queue.submit(std::iter::once(encoder.finish()));

    let slice = readback_buffer.slice(..);
    let receiver = crate::core::gpu::map_read_channel(&slice);
    crate::core::gpu::wait_for_device_idle(&device);
    receiver
        .recv()
        .map_err(|e| RenderError::readback(format!("det_probe map channel: {e}")))?
        .map_err(|e| RenderError::readback(format!("det_probe map: {e:?}")))?;

    let bytes = read_mapped_vec(&readback_buffer, &slice);

    let hex = sha256_hex(&bytes);
    Ok((bytes, hex))
}

/// Run the raster canary: a real fullscreen-triangle render pass into a
/// 64x64 rgba32float target, then readback. Returns `(raw_bytes, sha256_hex)`.
/// The bytes are raw f32 lanes (1024-byte rows, no row padding needed since
/// 1024 is already a multiple of 256), so the hash is comparable across
/// implementations and sensitive to single-ULP differences.
pub fn run_det_raster() -> RenderResult<(Vec<u8>, String)> {
    let ctx = crate::core::gpu::try_ctx_generation()?;
    ctx.run_on_live_device(|| run_det_raster_on(&ctx.device, &ctx.queue))
}

/// `run_det_raster` on an explicit device/queue (see [`run_det_probe_on`]).
pub(crate) fn run_det_raster_on(device: &Device, queue: &Queue) -> RenderResult<(Vec<u8>, String)> {
    use crate::core::gpu_types::{descriptor, color_attachment, extent_2d};
    let shader = device.registered_shader("det_raster.shader", &det_raster_shader_source());

    let size = DET_RASTER_SIZE;
    let target = device.tracked_readback_target(
        "det_raster.target", [size, size], wgpu::TextureFormat::Rgba32Float,
    )?;
    let target_view = target.default_view();

    let pipeline_layout = device.pipeline_layout("det_raster.pipeline_layout", &[]);
    let pipeline = descriptor::fullscreen_main(
        device, "det_raster.pipeline",
        &pipeline_layout, &shader,
        wgpu::TextureFormat::Rgba32Float,
    );

    let readback_buffer = device.tracked_readback("det_raster.readback", DET_RASTER_READBACK_BYTES)?;

    let mut encoder = labeled_encoder(device, "det_raster.encoder");
    {
        let mut pass = encoder.color_pass("det_raster.pass", &[Some(color_attachment(
            &target_view,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
        ))]);
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        descriptor::image_copy_buffer(&readback_buffer, DET_RASTER_ROW_BYTES as u32, size),
        extent_2d(size, size),
    );
    queue.submit(std::iter::once(encoder.finish()));

    let slice = readback_buffer.slice(..);
    let receiver = crate::core::gpu::map_read_channel(&slice);
    crate::core::gpu::wait_for_device_idle(&device);
    receiver
        .recv()
        .map_err(|e| RenderError::readback(format!("det_raster map channel: {e}")))?
        .map_err(|e| RenderError::readback(format!("det_raster map: {e:?}")))?;

    let bytes = read_mapped_vec(&readback_buffer, &slice);

    let hex = sha256_hex(&bytes);
    Ok((bytes, hex))
}

#[cfg(test)]
mod tests {
    use super::{EXPECTED_DET_PROBE_SHA256, EXPECTED_DET_RASTER_SHA256};

    #[test]
    fn verify_runtime_canary_hashes_match_committed_sidecars() {
        assert_eq!(
            EXPECTED_DET_PROBE_SHA256,
            include_str!("../../tests/goldens/determinism/terra_determinata_v1.probe.sha256")
                .trim()
        );
        assert_eq!(
            EXPECTED_DET_RASTER_SHA256,
            include_str!("../../tests/goldens/determinism/terra_determinata_v1.raster.sha256")
                .trim()
        );
    }
}
