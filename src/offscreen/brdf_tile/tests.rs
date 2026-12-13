use super::*;

fn brdf_test_device(
    instance: &wgpu::Instance,
) -> Option<(wgpu::Adapter, wgpu::Device, wgpu::Queue)> {
    pollster::block_on(crate::core::gpu::request_test_device(
        instance,
        &wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        },
        &wgpu::DeviceDescriptor {
            label: Some("test_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
        },
        Some("No GPU adapter available, skipping test"),
        Some("Failed to create device, skipping test"),
    ))
}

fn brdf_test_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    })
}

fn render_test_tile(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    model: u32,
    width: u32,
    height: u32,
    wi3_debug_roughness: f32,
) -> anyhow::Result<Vec<u8>> {
    render_brdf_tile_offscreen(
        device,
        queue,
        model,
        0.5, // roughness
        width,
        height,
        false,           // ndf_only
        false,           // g_only
        false,           // dfg_only
        false,           // spec_only
        false,           // roughness_visualize
        1.0,             // exposure
        0.8,             // light_intensity
        [0.5, 0.5, 0.5], // base_color
        0.0,             // clearcoat
        0.0,             // clearcoat_roughness
        0.0,             // sheen
        0.0,             // sheen_tint
        0.0,             // specular_tint
        false,           // debug_dot_products
        // M2 defaults
        false, // debug_lambert_only
        false, // debug_diffuse_only
        false, // debug_d
        false, // debug_spec_no_nl
        false, // debug_energy
        false, // debug_angle_sweep
        2,     // debug_angle_component
        false, // debug_no_srgb
        1,     // output_mode (srgb)
        0.0,   // metallic_override
        0,     // wi3_debug_mode
        wi3_debug_roughness,
        64, // sphere_sectors
        32, // sphere_stacks
    )
}

#[test]
fn test_brdf_tile_scaffold_returns_tight_buffer() {
    // Skip if no GPU
    let instance = brdf_test_instance();
    let Some((_adapter, device, queue)) = brdf_test_device(&instance) else {
        return;
    };

    // Test GGX at roughness 0.5
    let result = render_test_tile(&device, &queue, 4, 256, 256, 0.5);

    assert!(
        result.is_ok(),
        "render_brdf_tile_offscreen failed: {:?}",
        result.err()
    );
    let buffer = result.unwrap();

    // Verify tight buffer shape: (H, W, 4)
    assert_eq!(buffer.len(), 256 * 256 * 4, "buffer size mismatch");

    // Scaffold encodes model/roughness in clear color; verify it's non-zero
    assert!(buffer.iter().any(|&b| b > 0), "buffer is all zeros");
}

#[test]
fn test_brdf_tile_validates_inputs() {
    let instance = brdf_test_instance();
    let Some((_adapter, device, queue)) = crate::core::gpu::default_test_device(
        &instance,
        None,
        Some("Failed to create device, skipping test"),
    ) else {
        return;
    };

    // Invalid BRDF model
    let result = render_test_tile(&device, &queue, 99, 256, 256, 0.5);
    assert!(result.is_err(), "should reject invalid BRDF model");

    // Zero dimensions
    let result = render_test_tile(&device, &queue, 4, 0, 256, 0.5);
    assert!(result.is_err(), "should reject zero width");
}

/// P7-04: CPU readback validation
/// This test demonstrates that the returned buffer is suitable for PNG export
#[test]
fn test_brdf_tile_readback_png_compatible() {
    let instance = brdf_test_instance();
    let Some((_adapter, device, queue)) = brdf_test_device(&instance) else {
        return;
    };

    let width = 256u32;
    let height = 256u32;

    let result = render_test_tile(&device, &queue, 4, width, height, 0.3);

    assert!(
        result.is_ok(),
        "render_brdf_tile_offscreen failed: {:?}",
        result.err()
    );
    let buffer = result.unwrap();

    // P7-04 Exit Criteria: Verify buffer is PNG-compatible
    // 1. Tight layout: H × W × 4 bytes (no padding)
    assert_eq!(
        buffer.len(),
        (height * width * 4) as usize,
        "buffer must be tight row-major RGBA8"
    );

    // 2. Non-trivial content: should have some variation (not all black or all white)
    let unique_pixels = buffer
        .chunks_exact(4)
        .map(|rgba| (rgba[0], rgba[1], rgba[2], rgba[3]))
        .collect::<std::collections::HashSet<_>>();
    assert!(
        unique_pixels.len() > 10,
        "rendered output should have variation, got {} unique pixels",
        unique_pixels.len()
    );

    // 3. Valid RGBA range: all bytes in [0, 255] (automatically true for u8)
    // 4. Alpha channel: should be 255 (opaque)
    let all_opaque = buffer.chunks_exact(4).all(|rgba| rgba[3] == 255);
    assert!(all_opaque, "all pixels should be opaque (alpha=255)");

    // 5. Some pixels should be non-black (sphere should be lit)
    let has_lighting = buffer
        .chunks_exact(4)
        .any(|rgba| rgba[0] > 10 || rgba[1] > 10 || rgba[2] > 10);
    assert!(has_lighting, "rendered sphere should have visible lighting");

    // Buffer is now suitable for PNG export via python/forge3d/__init__.py:numpy_to_png()
    // In Python: numpy_to_png("output.png", buffer.reshape(height, width, 4))
}
