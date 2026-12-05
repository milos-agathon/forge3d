#![cfg(feature = "resurgam-test-hooks")]

use std::sync::Arc;

use forge3d::accel::types::{BuildOptions, Triangle};
use forge3d::accel::{build_bvh, GpuContext};
use forge3d::core::context::{engine_info, try_ctx, GpuContextLease};
use forge3d::core::error::RenderError;
use forge3d::core::gpu::wait_for_device_idle;
use forge3d::path_tracing::hybrid_compute::{AetherSpectralReferenceDesc, HybridPathTracer};
use forge3d::sdf::hybrid_types::Vertex;
use forge3d::sdf::{HybridScene, SdfSceneBuilder};

fn is_stale<T>(result: Result<T, RenderError>) -> bool {
    matches!(result, Err(RenderError::Device(message))
        if message.starts_with("stale_device_generation: "))
}

fn bind_missing_geometry(device: &wgpu::Device, entries: &[wgpu::BindGroupEntry<'_>], count: u32) {
    let layout_entries: Vec<_> = (0..count)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("RESURGAM missing geometry"),
        entries: &layout_entries,
    });
    let _group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("RESURGAM missing geometry"),
        layout: &layout,
        entries,
    });
    let error = pollster::block_on(device.pop_error_scope());
    assert!(
        error.is_none(),
        "dummy bind group failed validation: {error:?}"
    );
}

#[test]
fn hybrid_scene_rejects_lost_bindings_and_reuploads_from_cpu() {
    let original: GpuContextLease = try_ctx().expect("RESURGAM requires a GPU");
    let initial_generation = original.generation();
    assert!(Arc::ptr_eq(&original.device, &try_ctx().unwrap().device));
    let old_device = Arc::downgrade(&original.device);
    let adapter = original.adapter.get_info();
    assert!(
        matches!(
            adapter.device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        ) && !original.software_fallback
    );
    println!("RESURGAM hybrid buffers on {adapter:?}");

    let mut empty = HybridScene::new();
    empty.prepare_gpu_resources().unwrap();
    bind_missing_geometry(&original.device, &empty.get_mesh_bind_entries().unwrap(), 3);
    bind_missing_geometry(&original.device, &empty.get_sdf_bind_entries().unwrap(), 2);
    let lazy_empty = HybridScene::new();
    bind_missing_geometry(
        &original.device,
        &lazy_empty.get_mesh_bind_entries().unwrap(),
        3,
    );
    let (builder, _) = SdfSceneBuilder::new().add_sphere(glam::Vec3::ZERO, 1.0, 1);
    let mut sdf = HybridScene::sdf_only(builder.build());
    let [a, b, c] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let bvh = build_bvh(
        &[Triangle::new(a, b, c)],
        &BuildOptions::default(),
        GpuContext::NotAvailable,
    )
    .unwrap();
    let mut mesh = HybridScene::mesh_only(
        [a, b, c]
            .map(|position| Vertex {
                position,
                _pad: 0.0,
            })
            .to_vec(),
        vec![0, 1, 2],
        bvh,
    );
    sdf.prepare_gpu_resources().unwrap();
    mesh.prepare_gpu_resources().unwrap();
    assert_eq!(sdf.get_sdf_bind_entries().unwrap().len(), 2);
    assert_eq!(mesh.get_mesh_bind_entries().unwrap().len(), 3);
    bind_missing_geometry(&original.device, &sdf.get_mesh_bind_entries().unwrap(), 3);
    bind_missing_geometry(&original.device, &mesh.get_sdf_bind_entries().unwrap(), 2);

    let tracer = HybridPathTracer::new().unwrap();
    let spectral_scene = AetherSpectralReferenceDesc {
        heights: vec![0.0; 64],
        dem_width: 8,
        dem_height: 8,
        spacing: (1000.0, 1000.0),
        exaggeration: 1.0,
        cam_origin: [0.0, 2.0, 0.0],
        cam_look_at: [1.0, 2.0, 0.0],
        cam_up: [0.0, 1.0, 0.0],
        fov_y_deg: 8.0,
        sun_azimuth_deg: 60.0,
        sun_elevation_deg: 10.0,
        sun_intensity: 20.0,
        turbidity: 2.0,
        ozone_du: 300.0,
        mie_g: 0.8,
        ground_albedo: 0.3,
        width: 1,
        height: 1,
        seed: 17,
        spp: 8,
        enabled: true,
        variance_threshold: 1.0e-3,
        collect_timing: false,
    };
    let rgb = tracer
        .render_aether_spectral_reference(&spectral_scene)
        .unwrap()
        .linear_rgb;
    assert!(rgb.iter().any(|value| *value > 0.0));

    original.device.destroy();
    wait_for_device_idle(&original.device);
    assert!(
        is_stale(original.check_live()),
        "loss callback did not arrive"
    );
    let sdf_stale = is_stale(sdf.get_sdf_bind_entries());
    let mesh_stale = is_stale(mesh.get_mesh_bind_entries());
    assert!(is_stale(empty.get_mesh_bind_entries()));
    assert!(is_stale(empty.get_sdf_bind_entries()));
    assert!(is_stale(lazy_empty.get_mesh_bind_entries()));
    assert!(is_stale(sdf.get_mesh_bind_entries()));
    assert!(is_stale(mesh.get_sdf_bind_entries()));
    assert!(
        sdf_stale && mesh_stale,
        "SDF stale: {sdf_stale}, mesh stale: {mesh_stale}"
    );

    let replacement = forge3d::core::gpu::try_ctx().expect("public try_ctx replaces the lost GPU");
    assert_eq!(replacement.generation(), initial_generation + 1);
    assert_eq!(replacement.adapter.get_info(), adapter);
    assert!(!Arc::ptr_eq(&replacement.device, &original.device));
    assert!(Arc::ptr_eq(&replacement.device, &try_ctx().unwrap().device));
    replacement.check_live().unwrap();
    assert!(is_stale(original.check_live()));
    println!(
        "Public try_ctx recovered generation {initial_generation} to {}",
        replacement.generation()
    );
    assert_eq!(engine_info().unwrap().adapter_name, adapter.name);
    assert!(is_stale(
        tracer.render_aether_spectral_reference(&spectral_scene)
    ));
    let recovered = HybridPathTracer::new()
        .unwrap()
        .render_aether_spectral_reference(&spectral_scene)
        .unwrap();
    assert_eq!(recovered.linear_rgb, rgb);
    let mut fresh = HybridScene::sdf_only(sdf.sdf_scene.clone());
    let mut fresh_empty = HybridScene::new();
    fresh_empty.prepare_gpu_resources().unwrap();
    empty.prepare_gpu_resources().unwrap();
    let fresh_lazy = HybridScene::new();
    for scene in [&empty, &fresh_empty, &fresh_lazy] {
        bind_missing_geometry(
            &replacement.device,
            &scene.get_mesh_bind_entries().unwrap(),
            3,
        );
        bind_missing_geometry(
            &replacement.device,
            &scene.get_sdf_bind_entries().unwrap(),
            2,
        );
    }
    fresh.prepare_gpu_resources().unwrap();
    bind_missing_geometry(
        &replacement.device,
        &fresh.get_mesh_bind_entries().unwrap(),
        3,
    );
    sdf.prepare_gpu_resources().unwrap();
    mesh.prepare_gpu_resources().unwrap();
    assert_eq!(sdf.get_sdf_bind_entries().unwrap().len(), 2);
    assert_eq!(mesh.get_mesh_bind_entries().unwrap().len(), 3);
    bind_missing_geometry(
        &replacement.device,
        &sdf.get_mesh_bind_entries().unwrap(),
        3,
    );
    bind_missing_geometry(
        &replacement.device,
        &mesh.get_sdf_bind_entries().unwrap(),
        2,
    );
    drop(tracer);
    drop(original);
    assert!(
        old_device.upgrade().is_none(),
        "lost device remained pinned"
    );
}
