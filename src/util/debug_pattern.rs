// src/util/debug_pattern.rs
// Minimal GPU debug pattern renderer for validating readback correctness
// Exists to isolate row-padding bugs without touching terrain shaders
// RELEVANT FILES: src/renderer/readback.rs, src/util/image_write.rs, tests/readback_depad.rs

use crate::core::gpu_types::{DeviceSetup as _, RenderPassExt as _, labeled_encoder};
use crate::core::resource_tracker::TrackedTexture;
use anyhow::{ensure, Result};

const DEBUG_PATTERN_WGSL: &str = r#"
struct VertexOutput {
    @builtin(position) clip: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(-1.0, 3.0),
        vec2<f32>(3.0, -1.0)
    );
    var out: VertexOutput;
    let pos = positions[vid];
    out.clip = vec4<f32>(pos, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let x = u32(frag_pos.x);
    let y = u32(frag_pos.y);
    let r = f32(x & 255u) / 255.0;
    let g = f32(y & 255u) / 255.0;
    let b = 64.0 / 255.0;
    return vec4<f32>(r, g, b, 1.0);
}
"#;

/// Render a deterministic pattern to a single-sample Rgba8UnormSrgb texture.
/// Pattern: RGB = (x % 256, y % 256, 64), A = 255.
pub fn render_debug_pattern(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
) -> Result<TrackedTexture> {
    use crate::core::gpu_types::{descriptor, color_attachment};
    ensure!(width > 0 && height > 0, "pattern size must be positive");

    let shader = device.registered_shader("forge3d.debug-pattern.shader", DEBUG_PATTERN_WGSL);

    let pipeline_layout = device.pipeline_layout("forge3d.debug-pattern.pipeline-layout", &[]);

    let pipeline = descriptor::fullscreen_main(
        device, "forge3d.debug-pattern.pipeline",
        &pipeline_layout, &shader,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );

    let texture = device.tracked_sampled_readback_target(
        "forge3d.debug-pattern.texture", [width, height], wgpu::TextureFormat::Rgba8UnormSrgb,
    )?;

    let texture_view = texture.default_view();

    let mut encoder = labeled_encoder(device, "forge3d.debug-pattern.encoder");

    // CENSOR F-04: live per-pass timing for the certificate; falls back to a
    // 0.0 pass record when TIMESTAMP_QUERY is not granted.
    let mut timing = crate::core::gpu_timing::OneShotTiming::for_current_device();
    let scope = timing.begin(&mut encoder, "debug_pattern");

    {
        crate::core::shader_registry::record_shader_use("forge3d.debug-pattern.shader");
        let mut pass = encoder.color_pass("forge3d.debug-pattern.pass", &[Some(color_attachment(
            &texture_view,
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
        ))]);
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }

    timing.end(&mut encoder, scope, 1);

    timing.submit(&queue, encoder);
    crate::core::gpu::wait_for_device_idle(&device);

    apply_if!(!timing.record_into_certificate() =>
        crate::core::certificate::record_pass("debug_pattern", 0.0, 1));

    Ok(texture)
}
