// src/path_tracing/adjudication.rs
// AEQUITAS path-traced ground truth: drives the existing WavefrontScheduler
// over the analytic ReferenceSceneDesc at high accumulated spp. This is a
// genuine multi-bounce wavefront path trace (NEE at every hit, BSDF-sampled
// continuation rays up to the scheduler depth cap, Russian roulette from
// depth 4) — every frame must execute at least two wavefront iterations
// (primary wave + a bounce wave) or rendering fails.
// ReSTIR spatial reuse runs on current-frame primary geometry with real sun
// samples. Temporal reuse stays disabled, and each frame must dispatch the
// scene-bound spatial pass before shading from its resolved reservoir.
// RELEVANT FILES: src/path_tracing/wavefront/render.rs, src/path_tracing/reference_scene.rs

use crate::core::{gpu_types::DeviceSetup as _, error::{RenderError, RenderResult}};
use crate::core::{gpu::read_mapped_vec, resource_tracker::{StorageBufferUsage, TrackedBuffer}};
use crate::path_tracing::compute::readback::{map_idle_readback, stage_readback};
use crate::path_tracing::{reference_scene::ReferenceSceneDesc, wavefront::WavefrontScheduler};
use super::{splitmix32, WavefrontUniforms};
use std::sync::Arc;
use wgpu::{Device, Queue};

fn storage_buffer(device: &Device, label: &str, contents: &[u8]) -> RenderResult<TrackedBuffer> {
    StorageBufferUsage::COPY_DST.initialize(device, label, contents)
}

/// Render the linear-HDR path-traced reference: mean radiance over
/// `spp_frames` accumulated frames of the full wavefront path tracer
/// (multi-bounce: NEE at every hit, BSDF-sampled continuation rays up to the
/// scheduler's depth cap, Russian roulette from depth 4). One camera sample
/// per pixel per frame; the per-pixel mean over `spp_frames` converges to the
/// full light-transport integral of the reference scene, not a direct-lighting
/// proxy. Each frame must execute at least two wavefront iterations
/// (primary wave + at least one bounce wave) or rendering fails.
/// Returns RGBA f32, row-major, `width * height * 4` values, alpha = 1.
///
/// `timing` (CENSOR F-04): when supplied, the first frame's primary wavefront
/// wave is timed under the "adjudication.path_trace" certificate label (see
/// `render_frame_simple` — a whole frame cannot be bracketed on one encoder).
/// The `OneShotTiming` MUST live on the same wgpu device as `device`; pass
/// `None` when driving a standalone device (tests).
pub fn render_pt_reference(
    device: &Arc<Device>,
    queue: &Arc<Queue>,
    desc: &ReferenceSceneDesc,
    width: u32,
    height: u32,
    spp_frames: u32,
    mut timing: Option<&mut crate::core::gpu_timing::OneShotTiming>,
) -> Result<Vec<f32>, RenderError> {
    reject_if!(width == 0 || height == 0 || spp_frames == 0 =>
        RenderError::render("adjudication PT reference requires non-zero width/height/spp"));

    let mut scheduler = WavefrontScheduler::new(device.clone(), queue.clone(), width, height)
        .map_err(|e| RenderError::Render(format!("wavefront scheduler init: {e}")))?;
    // Spatial reuse uses current-frame geometry, without temporal history.
    scheduler.set_restir_enabled(true);
    scheduler.set_restir_spatial_enabled(true);
    scheduler.set_restir_temporal_enabled(false);
    scheduler.set_environment_params(&desc.environment_raw());

    // --- Scene buffers from the single ReferenceSceneDesc ---
    let spheres = desc.wavefront_spheres();
    let spheres_buffer = storage_buffer(
        device,
        "adjudication-spheres",
        bytemuck::cast_slice(&spheres),
    )?;
    let area_lights = desc.area_lights();
    let area_lights_buffer = storage_buffer(
        device,
        "adjudication-area-lights",
        bytemuck::cast_slice(&area_lights),
    )?;
    let dir_lights = desc.directional_lights();
    let dir_lights_buffer = storage_buffer(
        device,
        "adjudication-dir-lights",
        bytemuck::cast_slice(&dir_lights),
    )?;
    let (light_samples, alias_entries, light_probs) =
        crate::path_tracing::restir::build_light_samples_and_alias(device, &[], &dir_lights)?;
    scheduler.set_restir_light_data(light_samples, alias_entries);
    scheduler.set_restir_light_probs(light_probs);
    let importance = desc.object_importance();
    let importance_buffer = storage_buffer(
        device,
        "adjudication-importance",
        bytemuck::cast_slice(&importance),
    )?;

    // Ground plane as a real mesh BLAS so pt_intersect/pt_shadow see the exact
    // same two triangles the raster twin draws.
    let plane = desc.plane_mesh();
    let bvh = crate::accel::cpu_bvh::build_bvh_cpu(&plane, &Default::default())
        .map_err(|e| RenderError::Render(format!("plane BVH build: {e}")))?;
    let atlas_items = [(plane, bvh)];
    let atlas = crate::path_tracing::mesh::build_mesh_atlas(device, &atlas_items)
        .map_err(|e| RenderError::Render(format!("plane mesh atlas: {e}")))?;

    let ident: [f32; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let plane_instance = crate::accel::instancing::InstanceData {
        transform: ident,
        inv_transform: ident,
        blas_index: 0,
        material_id: 3, // plane material slot in the spheres array
        _padding: [0; 2],
    };
    scheduler.set_instances_buffer(storage_buffer(
        device,
        "adjudication-instances",
        bytemuck::cast_slice(&[plane_instance]),
    )?);
    scheduler.set_blas_descs_buffer(atlas.descs_buffer);

    // Fully bind the ReSTIR scene-spatial group and confirm it is Some, per
    // the adjudication contract (spatial resampling must never early-return
    // for a missing scene binding).
    scheduler
        .init_restir_scene_spatial_bind_group(&area_lights_buffer, &dir_lights_buffer)
        .map_err(|e| RenderError::Render(format!("restir scene-spatial bind group: {e}")))?;
    debug_assert!(scheduler.restir_scene_bound());
    reject_if!(!scheduler.restir_scene_bound() =>
        RenderError::render("restir scene-spatial bind group not bound"));

    let scene_bind_group = scheduler
        .create_scene_bind_group(
            &spheres_buffer,
            &atlas.vertex_buffer,
            &atlas.index_buffer,
            &atlas.bvh_buffer,
            &area_lights_buffer,
            &dir_lights_buffer,
            &importance_buffer,
        )
        .map_err(|e| RenderError::Render(format!("scene bind group: {e}")))?;

    // --- Accumulation target (vec4<f32> per pixel, zero-initialized) ---
    let px_count = (width as usize) * (height as usize);
    let accum_bytes = (px_count * std::mem::size_of::<[f32; 4]>()) as u64;
    let accum_buffer = StorageBufferUsage::COPY_SRC_DST
        .allocate(device, "adjudication-accum-hdr", accum_bytes)?;
    let accum_bind_group = scheduler.create_accum_bind_group(&accum_buffer);

    // --- Camera uniforms exactly as pt_raygen.wgsl consumes them ---
    let (origin, forward, right, up) = desc.camera_basis();
    let mut uniforms = WavefrontUniforms {
        width,
        height,
        frame_index: 0,
        spp: 1,
        cam_origin: origin.into(),
        cam_fov_y: desc.fov_y_rad(),
        cam_right: right.into(),
        cam_aspect: width as f32 / height as f32,
        cam_up: up.into(),
        cam_exposure: desc.exposure,
        cam_forward: forward.into(),
        seed_hi: desc.seed_hi,
        seed_lo: desc.seed_lo,
        camera_model: 0,
        full_width: width,
        full_height: height,
        pixel_offset_x: 0,
        pixel_offset_y: 0,
        ortho_half_height: 1.0,
        camera_flags: 0,
        sensor_rect: [0.0, 0.0, 1.0, 1.0],
    };
    let uniforms_buffer = device.tracked_updatable_uniform("adjudication-uniforms", &uniforms)?;

    // --- Accumulate frames ---
    // Per-frame seed decorrelation. pt_raygen derives
    // rng_hi = seed_hi ^ (pixel * 9781) ^ (frame * 6271) and pt_shade
    // re-hashes with distinct odd constants (26699/30977), so samples
    // decorrelate per pixel AND per frame. Hashing fresh per-frame seeds here
    // (splitmix32-style) additionally decorrelates the raygen jitter and
    // Russian-roulette streams across frames, so the accumulated per-pixel
    // mean converges to the scene's full light-transport integral.
    for frame in 0..spp_frames {
        uniforms.frame_index = frame;
        uniforms.seed_hi = splitmix32(desc.seed_hi ^ frame);
        uniforms.seed_lo = splitmix32(desc.seed_lo ^ frame.wrapping_mul(0x0000_9E3D));
        queue.write_buffer(&uniforms_buffer, 0, bytemuck::bytes_of(&uniforms));
        // Only frame 0 carries the timing scope so the certificate records the
        // "adjudication.path_trace" pass exactly once.
        let frame_timing = if frame == 0 {
            timing
                .as_mut()
                .map(|t| (&mut **t, "adjudication.path_trace", spp_frames))
        } else {
            None
        };
        let iterations = scheduler
            .render_frame_simple(
                &uniforms_buffer,
                &scene_bind_group,
                &accum_bind_group,
                frame_timing,
            )
            .map_err(|e| RenderError::Render(format!("wavefront frame {frame}: {e}")))?;
        // Multi-bounce contract: a path-traced reference frame of this scene
        // always consumes the primary wave AND at least one bounce wave. One
        // iteration means the tracer degenerated into a primary-only
        // (direct-lighting) shortcut.
        if iterations < 2 {
            return Err(RenderError::Render(format!(
                "adjudication PT frame {frame} executed {iterations} wavefront iteration(s); \
                 a multi-bounce path-traced reference requires >= 2"
            )));
        }
        apply_if!(frame % 64 == 63 => crate::core::gpu::wait_for_device_idle(&device))
    }

    reject_if!(scheduler.restir_spatial_dispatches() != spp_frames =>
        RenderError::render("adjudication requires one spatial dispatch per frame"));

    // --- Readback through a tracked host-visible staging buffer ---
    // `tracked_create_buffer` records the host-visible allocation in the global
    // ledger and releases it when `staging` is dropped below.
    let (staging, _) = stage_readback(
        device,
        queue,
        ("adjudication-accum-readback", "adjudication-accum-copy"),
        accum_bytes,
        |encoder, staging| {
            encoder.copy_buffer_to_buffer(&accum_buffer, 0, staging, 0, accum_bytes);
        },
    )?;

    let slice = map_idle_readback(device, &staging);
    let hdr_sum: Vec<f32> = read_mapped_vec(&staging, &slice);
    drop(staging);

    // Mean over frames; force alpha to 1 (the accum alpha channel is a ReSTIR
    // diagnostic, not coverage).
    let inv = 1.0 / spp_frames as f32;
    let mut hdr = hdr_sum;
    for px in hdr.chunks_exact_mut(4) {
        px[0] *= inv;
        px[1] *= inv;
        px[2] *= inv;
        px[3] = 1.0;
    }
    Ok(hdr)
}

#[cfg(test)]
use crate::core::resource_tracker::tracked_create_buffer;
#[cfg(test)]
mod tests {
    #[test]
    fn adjudication_driver_uses_wavefront_active_count_loop_not_zero_stub() {
        let (driver, _) = include_str!("adjudication.rs")
            .split_once("#[cfg(test)]")
            .expect("test code must follow the production driver");
        let render = include_str!("wavefront/render.rs");
        let queues = include_str!("wavefront/queues/types.rs");

        assert!(driver.contains(".render_frame_simple("));
        assert!(render.contains("get_active_ray_count"));
        assert!(!queues.contains("Ok(0)"));
        // Gap 2: the one-iteration escape hatch must stay dead.
        assert!(
            !render.contains("did_any"),
            "render_frame_simple must not reintroduce the did_any one-iteration fallback"
        );
        // Gap 1: the driver must enforce the multi-bounce contract per frame.
        assert!(
            driver.contains("iterations < 2"),
            "render_pt_reference must reject frames that ran fewer than two wavefront iterations"
        );
    }

    #[test]
    fn adjudication_requires_spatial_reuse_without_temporal_history() {
        let driver = include_str!("adjudication.rs")
            .split("#[cfg(test)]")
            .next()
            .unwrap();
        assert!(driver.contains("scheduler.set_restir_enabled(true)"));
        assert!(driver.contains("scheduler.set_restir_spatial_enabled(true)"));
        assert!(driver.contains("scheduler.set_restir_temporal_enabled(false)"));
    }

    fn assert_shadow_accumulation(device: &wgpu::Device, queue: &wgpu::Queue) {
        use crate::core::resource_tracker::tracked_create_buffer;
        let source = include_str!("../shaders/pt_shadow.wgsl").to_owned()
            + r#"
@compute @workgroup_size(256)
fn stress_accumulation() {
    accumulate_shadow(0u, vec3<f32>(1.0, 2.0, 3.0));
}
"#;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow-accumulation-stress"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = crate::core::shader_registry::create_compute_pipeline_scoped(
            device,
            &wgpu::ComputePipelineDescriptor {
                label: Some("shadow-accumulation-stress"),
                layout: None,
                module: &shader,
                entry_point: "stress_accumulation",
            },
        );
        repeat_calls! { bind [function tracked_create_buffer; before (device) then (.unwrap())];
            result => (
                &crate::core::gpu_types::unmapped_buffer_descriptor("shadow-stress-result", 16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC),
            ),
            readback => (
                &crate::core::gpu_types::unmapped_buffer_descriptor("shadow-stress-readback", 16, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            ),
        };
        let groups: Vec<_> = (0..4)
            .map(|group| {
                let entries = [wgpu::BindGroupEntry {
                    binding: 0,
                    resource: result.as_entire_binding(),
                }];
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(group),
                    entries: if group == 3 { &entries } else { &[] },
                })
            })
            .collect();
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            for (index, group) in groups.iter().enumerate() {
                pass.set_bind_group(index as u32, group, &[]);
            }
            pass.dispatch_workgroups(2, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&result, 0, &readback, 0, 16);
        queue.submit(Some(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
        crate::core::gpu::wait_for_device_idle(&device);
        rx.recv().unwrap().unwrap();
        let data = readback.slice(..).get_mapped_range();
        assert_eq!(
            bytemuck::cast_slice::<u8, f32>(&data),
            &[512.0, 1024.0, 1536.0, 0.0]
        );
        drop(data);
        readback.unmap();
    }

    fn assert_transport_response(device: &wgpu::Device, queue: &wgpu::Queue) {
        let shade = include_str!("../shaders/pt_shade.wgsl").to_owned()
            + r#"
@compute @workgroup_size(1)
fn transport_probe() {
    let n = vec3<f32>(0.0, 1.0, 0.0);
    let brdf = bsdf_eval_pdf(n, n, n, vec3<f32>(0.0), 0.0, 1.0, 1.0, 1.0);
    accum_hdr[0] = vec4<f32>(sampled_brdf_weight(brdf, 1.0), 1.0);
}
"#;
        let scatter = include_str!("../shaders/pt_scatter.wgsl").to_owned()
            + r#"
@compute @workgroup_size(1)
fn transport_probe() {
    accum_hdr[0] = vec4<f32>(environment_escape_weight(0u, 1.0),
        environment_escape_weight(1u, 0.5), environment_escape_weight(1u, 0.0), 1.0);
}
"#;
        for (source, expected) in [
            (shade, [0.01, 0.01, 0.01, 1.0]),
            (scatter, [1.0, 0.0, 1.0, 1.0]),
        ] {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("adjudication-transport-probe"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let pipeline = crate::core::shader_registry::create_compute_pipeline_scoped(
                device,
                &wgpu::ComputePipelineDescriptor {
                    label: Some("adjudication-transport-probe"),
                    layout: None,
                    module: &shader,
                    entry_point: "transport_probe",
                },
            );
            repeat_calls! {
                bind [function super::tracked_create_buffer; before (device) then (.unwrap())];
                output => (
                    &crate::core::gpu_types::unmapped_buffer_descriptor("transport-probe-output", 16, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC),
                ),
                readback => (
                    &crate::core::gpu_types::unmapped_buffer_descriptor("transport-probe-readback", 16, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
                ),
            };
            let groups: Vec<_> = (0..4)
                .map(|index| {
                    let entries = [wgpu::BindGroupEntry {
                        binding: 0,
                        resource: output.as_entire_binding(),
                    }];
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &pipeline.get_bind_group_layout(index),
                        entries: if index == 3 { &entries } else { &[] },
                    })
                })
                .collect();
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                for (index, group) in groups.iter().enumerate() {
                    pass.set_bind_group(index as u32, group, &[]);
                }
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 16);
            queue.submit(Some(encoder.finish()));
            let (tx, rx) = std::sync::mpsc::channel();
            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
            crate::core::gpu::wait_for_device_idle(&device);
            rx.recv().unwrap().unwrap();
            let data = readback.slice(..).get_mapped_range();
            for (got, expected) in bytemuck::cast_slice::<u8, f32>(&data).iter().zip(expected) {
                assert!(
                    (got - expected).abs() <= f32::EPSILON,
                    "{got} != {expected}"
                );
            }
            drop(data);
            readback.unmap();
        }
    }

    fn assert_constant_environment_plane(
        device: &std::sync::Arc<wgpu::Device>,
        queue: &std::sync::Arc<wgpu::Queue>,
    ) {
        let mut desc = crate::path_tracing::reference_scene::adjudication_scene();
        desc.cam_origin = [0.0, 1.0, 0.0];
        desc.cam_look_at = [0.0, 0.0, 0.0];
        desc.cam_up = [0.0, 0.0, -1.0];
        assign_fields!(desc; value 0.0 => fov_y_deg, sun_intensity);
        desc.ambient_color = [1.0; 3];
        desc.sky_color = [0.0; 3];
        for sphere in desc.spheres.iter_mut().take(3) {
            sphere.radius = 0.0;
        }
        desc.spheres[3].albedo = [0.25, 0.5, 0.75];
        desc.spheres[3].roughness = 1.0;
        let a = 1.0f64 / 2.0f64.sqrt();
        let mut diffuse_fresnel_integral = 0.0;
        let mut specular_fresnel_integral = 0.0;
        for (power, coefficient) in [1.0, -5.0, 10.0, -10.0, 5.0, -1.0].into_iter().enumerate() {
            let k = power as i32;
            diffuse_fresnel_integral += coefficient
                * (8.0 * (1.0 - a.powi(k + 4)) / f64::from(k + 4)
                    - 4.0 * (1.0 - a.powi(k + 2)) / f64::from(k + 2));
            let inverse_term = if k == 0 {
                -2.0 * a.ln()
            } else {
                2.0 * (1.0 - a.powi(k)) / f64::from(k)
            };
            specular_fresnel_integral +=
                coefficient * (4.0 * (1.0 - a.powi(k + 2)) / f64::from(k + 2) - inverse_term);
        }
        let diffuse = 0.96 - 1.92 * diffuse_fresnel_integral;
        let specular = 0.04 * (1.0 - 2.0f64.ln()) + 0.96 * specular_fresnel_integral;
        let mut expected_hdr = [0.0f32; 4];
        for (channel, albedo) in desc.spheres[3].albedo.iter().enumerate() {
            expected_hdr[channel] = (f64::from(*albedo) * diffuse + specular) as f32;
        }
        expected_hdr[3] = 1.0;
        let hdr = super::render_pt_reference(device, queue, &desc, 32, 32, 4096, None).unwrap();
        let actual = crate::core::tonemap::resolve_reference_hdr_to_rgba8(&hdr, 1.0);
        let expected = crate::core::tonemap::resolve_reference_hdr_to_rgba8(&expected_hdr, 1.0);
        let mean_absolute_error = actual
            .chunks_exact(4)
            .map(|pixel| {
                (0..3)
                    .map(|channel| (f64::from(pixel[channel]) - f64::from(expected[channel])).abs())
                    .sum::<f64>()
            })
            .sum::<f64>()
            / (32.0 * 32.0 * 3.0);
        assert!(mean_absolute_error <= 2.0, "constant-environment plane disagrees with analytic Lambert/GGX integral: {mean_absolute_error}");
    }

    #[test]
    fn pt_reference_renders_multibounce_frames() {
        // Fails if the adjudication PT path is ever rewired as a
        // one-iteration/direct-lighting shortcut: render_pt_reference errors
        // when any frame executes fewer than two wavefront iterations.
        let instance = wgpu::Instance::default();
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return; // no GPU on this host: same silent-skip convention as queues/types.rs
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("adjudication-multibounce-test"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
            },
            None,
        )) else {
            return;
        };
        let (device, queue) = (std::sync::Arc::new(device), std::sync::Arc::new(queue));
        let desc = crate::path_tracing::reference_scene::adjudication_scene();
        // timing = None: this test drives a standalone device, and a timing
        // manager from the global context would live on a different device.
        let hdr = super::render_pt_reference(&device, &queue, &desc, 32, 32, 2, None)
            .expect("multi-bounce PT reference render");
        assert_eq!(hdr.len(), 32 * 32 * 4);
        assert!(hdr.iter().any(|&v| v > 0.0), "PT reference is all black");
        assert_shadow_accumulation(&device, &queue);
        assert_transport_response(&device, &queue);
        assert_constant_environment_plane(&device, &queue);
    }
}
