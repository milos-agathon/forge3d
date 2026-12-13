// src/viewer/init/viewer_new.rs
// Orchestrates Viewer::new() using init/ factory functions
// Extracted from mod.rs as part of the viewer refactoring

use crate::core::gpu_types::{DeviceSetup as _, layout as gpu_layout};
use std::{collections::VecDeque, sync::Arc};

use winit::window::Window;

use crate::core::{error::RenderResult, shadows::{CsmConfig, CsmShadowMap}};
use crate::core::gpu_timing::{
    create_default_config as create_gpu_timing_config, GpuTimingManager,
};
use crate::core::resource_tracker::{tracked_empty_uniform_buffer, TrackedBuffer};
use crate::render::params::SsrParams;

use super::super::{camera_controller::CameraController, viewer_config::{FpsCounter, ViewerConfig}};
use super::super::{viewer_enums::{FogMode, VizMode}, viewer_types::{PackedVertex, SkyUniforms}};
use super::super::Viewer;
use super::{
    create_device_and_surface, create_fallback_pipeline, create_fog_resources,
    create_gbuffer_resources, create_gi_baseline_resources, create_lit_resources,
    create_sky_resources,
};
use crate::cli::args::GiVizMode;
use crate::picking::UnifiedPickingSystem;

impl Viewer {
    /// Create a new Viewer instance using the init/ factory functions
    pub async fn new(
        window: Arc<Window>,
        config: ViewerConfig,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // Device and surface initialization
        let dev_res = create_device_and_surface(Arc::clone(&window), config.vsync).await?;
        bind_fields!(dev_res; surface, device, queue, adapter);
        let surface_config = dev_res.config;
        let adapter_info = dev_res.adapter_info;
        let adapter_name = adapter_info.name.clone();
        let adapter_vendor = adapter_info.vendor;
        let adapter_device = adapter_info.device;
        let adapter_backend = format!("{:?}", adapter_info.backend);
        let adapter_device_type = format!("{:?}", adapter_info.device_type);
        let adapter_driver = adapter_info.driver.clone();
        let adapter_driver_info = adapter_info.driver_info.clone();

        bind_fields!(surface_config; width, height);

        // Optional GPU timing manager for GI profiling
        let gi_timing = match GpuTimingManager::new(
            device.clone(),
            queue.clone(),
            create_gpu_timing_config(&device),
        ) {
            Ok(mgr) if mgr.is_supported() => Some(mgr),
            Ok(_) => None,
            Err(e) => {
                eprintln!("[viewer] GPU timing manager unavailable: {e}");
                None
            }
        };

        // Initialize P5 Screen-space effects manager (optional)
        let gi = match crate::core::screen_space_effects::ScreenSpaceEffectsManager::new(
            &device, width, height,
        ) {
            Ok(m) => Some(m),
            Err(e) => {
                eprintln!("Failed to create ScreenSpaceEffectsManager: {}", e);
                None
            }
        };

        // GBuffer resources (depends on GI manager)
        let gbuf =
            create_gbuffer_resources(&device, gi.as_ref(), width, height, surface_config.format)?;

        // CSM depth pipeline resources
        let (csm_depth_pipeline, csm_depth_camera) = select_value!(gi.is_some() =>
            create_csm_depth_resources(&device)?; otherwise (None, None));

        // Lit resources
        let (lit, (dummy_env_view, dummy_env_sampler)) = create_lit_resources(&device, width, height)?;

        // GI baseline resources
        let gi_base = create_gi_baseline_resources(&device, width, height)?;

        // Sky resources
        let sky = create_sky_resources(&device, &queue, width, height, surface_config.format)?;

        // Fog resources
        let fog = create_fog_resources(&device, width, height)?;

        // Fallback pipeline
        let fb_pipeline = create_fallback_pipeline(&device, surface_config.format);

        // HUD overlay renderer
        let mut hud =
            crate::core::text_overlay::TextOverlayRenderer::new(&device, surface_config.format)?;
        hud.set_enabled(true);
        hud.set_resolution(width, height);

        // Configure CSM
        let mut csm_config = CsmConfig::default();
        csm_config.camera_near = config.znear;
        csm_config.camera_far = config.zfar;
        let csm = Some(CsmShadowMap::new(device.as_ref(), csm_config.clone())?);
        let csm_depth_bind_group = match (&csm_depth_pipeline, &csm_depth_camera) {
            (Some(pipeline), Some(camera)) => Some(device.bind_buffers(
                "viewer.csm.depth.bg", &pipeline.get_bind_group_layout(0),
                [(0, &camera)],
            )),
            _ => None,
        };

        // Read sky params from environment
        let sky_params_init = read_sky_env_params();

        // Write initial sky params
        queue.write_buffer(&sky.sky_params, 0, bytemuck::bytes_of(&sky_params_init));

        let mut viewer = record_fields! { Self;
            (fields
                window,
                surface,
                device: device.clone(),
                queue: queue.clone(),
                adapter,
                config: surface_config,
                failed_window_resize: None,
                camera: CameraController::new(),
                camera_anchor: crate::camera::Anchor::new(),
                frame_camera: None,
            )
            (value 0; camera_rebase_count, history_invalidation_count)
            (value [0.0; 3]; last_vector_source_delta, last_vector_packed_delta)
            (fields
                view_config: config,
            )
            (value 0; frame_count, applied_command_revision, rendered_frame_revision)
            (fields
                fps_counter: FpsCounter::new(),
                #[cfg(feature = "extension-module")]
                terrain_scene: None,
                terrain_viewer: None,
                keys_pressed: std::collections::HashSet::new(),
                shift_pressed: false,
                gi,
                gi_pass: None,
                ssr_params: SsrParams::default(),
                gi_seed: None,
                gi_timing,
            )
            (value 0.0;
                gi_gpu_hzb_ms, gi_gpu_ssao_ms, gi_gpu_ssgi_ms, gi_gpu_ssr_ms, gi_gpu_composite_ms,
            )
            (value None; snapshot_request, pending_snapshot_tex)
            (fields
                pending_captures: VecDeque::new(),
                // GBuffer resources
            )
            (fields
                geometry: gbuf,
                geom_vb: None,
                geom_ib: None,
                geom_index_count: 36,
            )
            (value Vec::new(); object_source_positions, object_source_indices)
            (fields
                ssr_env_texture: None,
            )
            (fields
                comp_uniform: None,
                comp_bind_group_cache: std::cell::RefCell::new(std::collections::HashMap::new()),
                // Lit resources
            )
            (fields
                lit,
                lit_bind_group_cache: std::cell::RefCell::new(None),
                // GI baseline resources
                gi_targets: gi_base,
            )
            (value 1.0; gi_ao_weight, gi_ssgi_weight, gi_ssr_weight)
            (fields
                // Lit params
                sky_lighting: super::super::sky_lighting::SkyLightingState::default(),
                lit_ibl_intensity: 0.6,
                lit_use_ibl: true,
                lit_ibl_rotation_deg: 0.0,
                lit_brdf: 4,
                lit_roughness: 0.5,
                lit_debug_mode: 0,
                fallback_pipeline: fb_pipeline,
                viz_mode: VizMode::Material,
                gi_viz_mode: GiVizMode::None,
                use_ssao_composite: true,
                ssao_composite_mul: 1.0,
                ssao_blur_enabled: true,
                ibl_renderer: None,
                ibl_env_view: Some(dummy_env_view),
                ibl_sampler: Some(dummy_env_sampler),
            )
            (value None; ibl_hdr_path, ibl_cache_dir, ibl_base_resolution, viz_depth_max_override)
            (fields
                auto_snapshot_path: std::env::var("FORGE3D_AUTO_SNAPSHOT_PATH").ok(),
            )
            (value false; auto_snapshot_done, dump_p5_requested)
            (fields
                adapter_name,
                adapter_vendor,
                adapter_device,
                adapter_backend,
                adapter_device_type,
                adapter_driver,
                adapter_driver_info,
                debug_logged_render_gate: false,
                // Sky resources
            )
            (fields
                sky_resources: sky,
                sky_bg0_cache: std::cell::RefCell::new(None),
                sky_bg1_cache: std::cell::RefCell::new(None),
                sky_present_bg_cache: std::cell::RefCell::new(None),
                sky_snapshot_cache: None,
                sky_enabled: true,
                // Fog resources
                fog_enabled: false,
            )
            (fields
                fog_resources: fog,
                fog_bg0_cache: std::cell::RefCell::new(None),
                fog_bg1_cache: std::cell::RefCell::new(None),
                fog_bg2_cache: std::cell::RefCell::new(None),
                fog_bg2_half_cache: std::cell::RefCell::new(None),
                fog_upsample_bg_cache: std::cell::RefCell::new(None),
                fog_bg3_cache: std::cell::RefCell::new(None),
            )
            (fields
                fog_frame_index: 0,
                fog_history_state: crate::core::temporal_history::TemporalHistoryState::invalid(),
            )
            (fields
                fog_half_res_enabled: false,
            )
            (fields
                fog_bilateral: true,
                fog_upsigma: 0.02,
            )
            (fields
                fog_density: 0.02,
                fog_g: 0.0,
                fog_steps: 64,
                fog_temporal_alpha: 0.2,
                fog_use_shadows: false,
                fog_mode: FogMode::Raymarch,
                csm,
                _csm_config: csm_config,
                csm_depth_pipeline,
                csm_depth_camera,
                csm_depth_bind_group,
                // Sky controls
                sky_model_id: sky_params_init.model_pad[0],
                sky_turbidity: sky_params_init.sun_direction_turbidity[3],
                sky_ground_albedo: sky_params_init.ground_albedo_sun_size_sun_intensity_exposure[0],
                sky_exposure: sky_params_init.ground_albedo_sun_size_sun_intensity_exposure[3],
                sky_sun_intensity: sky_params_init.ground_albedo_sun_size_sun_intensity_exposure[2],
                // HUD
                hud_enabled: true,
                hud,
                // Label manager
                label_manager: crate::labels::LabelManager::new(width, height),
                // Unified picking system
                unified_picking: UnifiedPickingSystem::new(Arc::clone(&device), Arc::clone(&queue)),
                selected_feature_id: 0,
                selected_layer_name: String::new(),
                ssr_scene_loaded: false,
                ssr_scene_preset: None,
                // Object transform
                object_translation: glam::DVec3::ZERO,
                object_rotation: glam::Quat::IDENTITY,
                object_scale: glam::Vec3::ONE,
                transform_version: 0,
                // P0.1/M1: OIT (Order-Independent Transparency) - disabled by default
                oit_enabled: false,
                oit_mode: "auto".to_string(),
                // P1.1: Previous frame view-projection matrix for motion vectors
                prev_view_proj: glam::Mat4::IDENTITY,
                // P1.2: TAA jitter state (disabled by default, enable via IPC or config)
                taa_jitter: crate::core::jitter::JitterState::new(),
                // P1.3: TAA renderer (initialized lazily when enabled)
                taa_renderer: None,
                // P5: Point cloud state (initialized lazily when loaded)
                point_cloud: None,
                // Scene bundle save/load requests (handled by Python-side)
                pending_bundle_save: None,
                pending_bundle_load: None,
                scene_review_registry: crate::viewer::scene_review::ViewerSceneReviewRegistry::default(
                ),
                command_error: None,
            )
        };

        viewer.sync_ssr_params_to_gi();

        Ok(viewer)
    }
}

/// Read sky parameters from environment variables
fn read_sky_env_params() -> SkyUniforms {
    let sun_direction = [0.3, 0.8, 0.5];
    let mut model = 1;
    let mut turbidity = 2.5;
    let mut ground_albedo = 0.2;
    let mut exposure = 1.0;
    let mut sun_intensity = 20.0;

    if let Ok(model_str) = std::env::var("FORGE3D_SKY_MODEL") {
        let key = model_str
            .trim()
            .to_ascii_lowercase()
            .replace(['-', '_', ' '], "");
        model = match key.as_str() {
            "preetham" => 0,
            "hosekwilkie" => 1,
            _ => 1,
        };
    }
    if let Ok(v) = std::env::var("FORGE3D_SKY_TURBIDITY") {
        apply_if!(let Ok(f) = v.parse::<f32>() => turbidity = f)
    }
    if let Ok(v) = std::env::var("FORGE3D_SKY_GROUND") {
        apply_if!(let Ok(f) = v.parse::<f32>() => ground_albedo = f)
    }
    if let Ok(v) = std::env::var("FORGE3D_SKY_EXPOSURE") {
        apply_if!(let Ok(f) = v.parse::<f32>() => exposure = f)
    }
    if let Ok(v) = std::env::var("FORGE3D_SKY_INTENSITY") {
        apply_if!(let Ok(f) = v.parse::<f32>() => sun_intensity = f)
    }

    SkyUniforms::new(
        sun_direction,
        turbidity,
        ground_albedo,
        1.0,
        sun_intensity,
        exposure,
        model,
    )
}

/// Create CSM depth pipeline resources
fn create_csm_depth_resources(
    device: &Arc<wgpu::Device>,
) -> RenderResult<(Option<wgpu::RenderPipeline>, Option<TrackedBuffer>)> {
    let csm_depth_shader = device.registered_shader("viewer.csm.depth.shader", CSM_DEPTH_SHADER);

    let csm_depth_bgl = device.bind_group_layout(
        "viewer.csm.depth.bgl",
        &[gpu_layout::uniform_with_size(0, wgpu::ShaderStages::VERTEX, wgpu::BufferSize::new(128))],
    );

    let csm_depth_pl = device.pipeline_layout("viewer.csm.depth.pl", &[&csm_depth_bgl]);

    let pipeline =
        crate::core::shader_registry::with_error_scope(device, "viewer.csm.depth.pipeline", || {
            crate::core::shader_registry::create_render_pipeline_scoped(
                device,
                &wgpu::RenderPipelineDescriptor {
                    label: Some("viewer.csm.depth.pipeline"),
                    layout: Some(&csm_depth_pl),
                    vertex: crate::core::gpu_types::descriptor::vertex_stage(
                        &csm_depth_shader, "vs_main", &[PackedVertex::LAYOUT],
                    ),
                    fragment: None,
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: Some(crate::core::gpu_types::descriptor::depth_test(
                        wgpu::TextureFormat::Depth32Float, true, wgpu::CompareFunction::LessEqual,
                    )),
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                },
            )
        });

    let camera = tracked_empty_uniform_buffer::<crate::viewer::viewer_types::ViewerShadowUniforms>(
        device,
        "viewer.csm.depth.camera",
    )?;

    Ok((Some(pipeline), Some(camera)))
}

const CSM_DEPTH_SHADER: &str = r#"
// Viewer-specific 128-byte ABI: two consecutive mat4x4<f32> values.
struct ViewerShadowUniforms {
    light_view_proj : mat4x4<f32>,
    object_model : mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> uShadow : ViewerShadowUniforms;

struct VSIn {
    @location(0) pos : vec3<f32>,
    @location(1) nrm : vec3<f32>,
    @location(2) uv  : vec2<f32>,
    @location(3) rough_metal : vec2<f32>,
};

@vertex
fn vs_main(inp: VSIn) -> @builtin(position) vec4<f32> {
    let pos_ws = uShadow.object_model * vec4<f32>(inp.pos, 1.0);
    return uShadow.light_view_proj * pos_ws;
}

@fragment
fn fs_main() { }
"#;
