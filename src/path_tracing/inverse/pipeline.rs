// src/path_tracing/inverse/pipeline.rs
// DIFFERENTIA: bind-group layouts and compute pipelines for the inverse pass.
//
// The inverse re-dispatches the REAL forward entry points — `main_terrain`,
// `main_terrain_publish`, `main_terrain_gbuffer` and the standalone
// pt_restir_{temporal,spatial} passes — so the layouts must be supersets of
// what the forward kernels bind:
//
//   group 0: base Uniforms + LightingUniforms + InvParams (inverse-only)
//   group 1: scene storage (spheres dummy, hybrid uniforms, mesh dummies)
//   group 2: the forward accum/terrain/reservoir bindings (0..7, 10, 16)
//            plus the consolidated inverse buffers (11 = vec4 adjoint/weight
//            history, 12 = atomic<u32> scalars/loss/albedo-gradient)
//   group 3: the forward output + AOV storage textures (0..7) plus the
//            sampled observation target (8); certified edge replay uses a
//            separate group-2 layout with event records at binding 13 and a
//            target-only group-3 layout.
//
// main_terrain_gbuffer uses the forward's G-buffer group-2 variant
// (bindings 1,2,3 + 8,9,10) — the same arrangement as the forward driver.
// RELEVANT FILES: src/shaders/pt_inverse_*.wgsl, src/shader_sources.rs,
//                 src/path_tracing/hybrid_compute/layouts.rs

use crate::core::{gpu_types::DeviceSetup as _, error::RenderError};
use crate::core::gpu_types::layout::compute::{
    storage as storage_entry,
    unfilterable_texture_2d as sampled_texture_entry,
    uniform as uniform_entry,
    write_only_texture_2d as storage_texture_entry,
};
use crate::path_tracing::hybrid_compute::layouts::{
    create_layout, RESTIR_SPATIAL_REUSE, RESTIR_SPATIAL_SCENE, RESTIR_TEMPORAL, TERRAIN_GBUFFER,
};

/// All pipelines + layouts for one inverse solve. The terrain/publish/gbuffer
/// and ReSTIR pipelines are the forward entry points re-dispatched under
/// inverse-superset layouts; the four inverse kernels are appended to the
/// same WGSL module so every forward declaration is shared verbatim.
pub struct InversePipelines {
    // ---- layouts ----
    pub inv_g0: wgpu::BindGroupLayout,
    pub inv_g1: wgpu::BindGroupLayout,
    pub inv_g2: wgpu::BindGroupLayout,
    pub inv_g2_edge: wgpu::BindGroupLayout,
    pub inv_g3: wgpu::BindGroupLayout,
    /// Observed target sampled by certified boundary replay.
    pub inv_g3_edge: wgpu::BindGroupLayout,
    /// Forward G-buffer group-2 variant (terrain tex/uniforms + nr/pos).
    pub inv_g2_gbuffer: wgpu::BindGroupLayout,
    /// Score-only layout adds the primal G-buffer validity record.
    pub inv_g2_score_spatial: wgpu::BindGroupLayout,
    pub restir_g0: wgpu::BindGroupLayout,
    pub restir_empty: wgpu::BindGroupLayout,
    pub restir_temporal_g2: wgpu::BindGroupLayout,
    pub restir_spatial_g1: wgpu::BindGroupLayout,
    pub restir_spatial_g2: wgpu::BindGroupLayout,
    // ---- forward entries (the real primal path) ----
    pub terrain: wgpu::ComputePipeline,
    pub terrain_publish: wgpu::ComputePipeline,
    pub terrain_gbuffer: wgpu::ComputePipeline,
    pub restir_temporal: wgpu::ComputePipeline,
    pub restir_spatial: wgpu::ComputePipeline,
    // ---- inverse entries ----
    pub clear: wgpu::ComputePipeline,
    /// Gradient-region clear — once per multi-replicate eval.
    pub clear_grad: wgpu::ComputePipeline,
    /// Replicate-mean image accumulation (1/R-weighted linear radiance).
    pub accum_mean: wgpu::ComputePipeline,
    /// Reservoir-only clear for the checkpointed adjoint replay.
    pub replay_clear: wgpu::ComputePipeline,
    pub wsnap: wgpu::ComputePipeline,
    pub loss: wgpu::ComputePipeline,
    pub shade: wgpu::ComputePipeline,
    /// Whole-loss likelihood scores for fresh and spatial spectral draws.
    pub score_candidate: wgpu::ComputePipeline,
    pub score_spatial: wgpu::ComputePipeline,
    pub edge: wgpu::ComputePipeline,
}

impl InversePipelines {
    pub fn new(device: &wgpu::Device) -> Result<Self, RenderError> {
        use crate::core::gpu_types::descriptor;
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            create_layout(device, label, entries)
        };
        let inv_g0 = layout(
            "inv-bgl0",
            &[
                uniform_entry(0), // Uniforms (the forward's own struct)
                uniform_entry(1), // LightingUniforms
                uniform_entry(2), // InvParams
            ],
        );
        // Identical to the forward scene layout (spheres, hybrid uniforms,
        // mesh vertices/indices/bvh).
        let inv_g1 = layout(
            "inv-bgl1-scene",
            &[
                storage_entry(0, true),
                uniform_entry(1),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
            ],
        );
        // Forward accum layout (0..7, earth curvature at 10, albedo at 16)
        // plus the consolidated inverse buffers at 11 (vec4) and 12
        // (atomic<u32>).
        let inv_g2 = layout(
            "inv-bgl2-state",
            &[
                storage_entry(0, false),   // accum_hdr
                sampled_texture_entry(1),  // terrain_height_tex
                sampled_texture_entry(2),  // terrain_minmax_tex
                uniform_entry(3),          // terrain uniforms
                storage_entry(4, false),   // terrain_welford
                storage_entry(5, false),   // terrain_reservoirs_curr
                sampled_texture_entry(6),  // terrain_env_tex
                storage_entry(7, false),   // terrain_reservoirs_prev
                uniform_entry(10),         // earth_curvature
                storage_entry(11, false),  // inv_v4 (adjoint + w history)
                storage_entry(12, false),  // inv_u32 (scalars/loss/d albedo)
                sampled_texture_entry(16), // terrain_albedo_tex
            ],
        );
        // Forward output layout (out_tex + 7 AOV storage textures) plus the
        // sampled observation target at 8.
        let inv_g3 = layout(
            "inv-bgl3-out",
            &[
                storage_texture_entry(0, wgpu::TextureFormat::Rgba16Float), // out
                storage_texture_entry(1, wgpu::TextureFormat::Rgba16Float), // albedo
                storage_texture_entry(2, wgpu::TextureFormat::Rgba16Float), // normal
                storage_texture_entry(3, wgpu::TextureFormat::R32Float),    // depth
                storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float), // direct
                storage_texture_entry(5, wgpu::TextureFormat::Rgba16Float), // indirect
                storage_texture_entry(6, wgpu::TextureFormat::Rgba16Float), // emission
                storage_texture_entry(7, wgpu::TextureFormat::Rgba8Unorm),  // visibility
                sampled_texture_entry(8),                                   // target
            ],
        );
        // The edge pass samples only the observed target.
        let inv_g3_edge = layout("inv-bgl3-edge-target", &[sampled_texture_entry(8)]);
        // Forward terrain-G-buffer group 2 (bindings 1,2,3 + 8,9,10) — the same
        // arrangement the forward driver binds for main_terrain_gbuffer.
        let inv_g2_gbuffer = layout("inv-bgl2-gbuffer", &TERRAIN_GBUFFER);
        let inv_g2_edge = layout(
            "inv-bgl2-certified-edge",
            &[
                sampled_texture_entry(1),
                sampled_texture_entry(2),
                uniform_entry(3),
                sampled_texture_entry(6),
                uniform_entry(10),
                storage_entry(11, false),
                storage_entry(12, false),
                storage_entry(13, true),
                // Per-event, actual-WGSL replay witness. The host reads this
                // after dispatch and rejects an event whose camera/IBL branch
                // or numerical replay cannot be certified from those inputs.
                storage_entry(14, false),
                // Edge-only f32 CAS sums, kept separate from the full
                // gradient so the host can bound the actual atomic error.
                storage_entry(15, false),
                sampled_texture_entry(16),
            ],
        );
        let inv_g2_score_spatial = layout(
            "inv-bgl2-score-spatial",
            &[
                uniform_entry(3),         // terrain spectral-mode parameters
                storage_entry(5, false),  // temporal output, rebound as curr
                storage_entry(7, false),  // spatial output reservoir
                storage_entry(9, false),  // G-buffer position and hit flag
                storage_entry(12, false), // inverse scalar accumulators
            ],
        );

        // One module carries the forward kernel + the inverse files (see
        // shader_sources::inverse_kernel); each entry point gets a pipeline.
        let shader = device.registered_shader("inverse-pt", &crate::shader_sources::inverse_kernel());
        let main_layout = device.pipeline_layout(
            "inverse-pt-main-layout", &[&inv_g0, &inv_g1, &inv_g2, &inv_g3],
        );
        let gbuffer_layout = device.pipeline_layout(
            "inverse-pt-gbuffer-layout", &[&inv_g0, &inv_g1, &inv_g2_gbuffer],
        );
        let edge_layout = device.pipeline_layout(
            "inverse-pt-edge-layout", &[&inv_g0, &inv_g1, &inv_g2_edge, &inv_g3_edge],
        );
        let score_spatial_layout = device.pipeline_layout(
            "inverse-pt-score-spatial-layout", &[&inv_g0, &inv_g1, &inv_g2_score_spatial, &inv_g3],
        );
        let mk = |label: &'static str, layout: &wgpu::PipelineLayout, entry: &'static str| {
            crate::core::shader_registry::try_create_compute_pipeline_scoped(
                device,
                &descriptor::compute_pipeline(label, Some(layout), &shader, entry),
            )
            .map_err(|e| RenderError::Render(format!("{label}: {e}")))
        };
        repeat_calls! { bind [function mk; then (?)];
            terrain => ("inverse-pt-terrain", &main_layout, "main_terrain"),
            terrain_publish => ("inverse-pt-terrain-publish", &main_layout, "main_terrain_publish"),
            terrain_gbuffer => (
                "inverse-pt-terrain-gbuffer",
                &gbuffer_layout,
                "main_terrain_gbuffer",
            ),
            clear => ("inverse-pt-clear", &main_layout, "main_inverse_clear"),
            clear_grad => ("inverse-pt-clear-grad", &main_layout, "main_inv_clear_grad"),
            accum_mean => ("inverse-pt-accum-mean", &main_layout, "main_inv_accum_mean"),
            replay_clear => ("inverse-pt-replay-clear", &main_layout, "main_inv_replay_clear"),
            wsnap => ("inverse-pt-wsnap", &main_layout, "main_inv_wsnap"),
            loss => ("inverse-pt-loss", &main_layout, "main_inverse_loss"),
            shade => ("inverse-pt-shade", &main_layout, "main_inverse_shade"),
            score_candidate => (
                "inverse-pt-score-candidate",
                &score_spatial_layout,
                "main_inverse_score_candidate",
            ),
            score_spatial => (
                "inverse-pt-score-spatial",
                &score_spatial_layout,
                "main_inverse_score_spatial",
            ),
            edge => ("inverse-pt-certified-edge", &edge_layout, "main_inverse_edge_certified"),
        };

        // Standalone ReSTIR passes — same modules and layout shapes the
        // forward driver uses (group 0 is the shared base-uniform buffer;
        // the standalone modules only read fields at identical offsets).
        let restir_g0 = layout("inv-restir-bgl0", &[uniform_entry(0)]);
        let restir_empty = layout("inv-restir-bgl-empty", &[]);
        let restir_temporal_g2 = layout("inv-restir-bgl2-temporal", &RESTIR_TEMPORAL);
        let restir_spatial_g1 = layout("inv-restir-bgl1-spatial-scene", &RESTIR_SPATIAL_SCENE);
        let restir_spatial_g2 = layout("inv-restir-bgl2-spatial", &RESTIR_SPATIAL_REUSE);

        let temporal_shader = device.registered_shader(
            "inv-restir-temporal", include_str!("../../shaders/pt_restir_temporal.wgsl"),
        );
        let temporal_layout = device.pipeline_layout(
            "inv-restir-temporal-layout", &[&restir_g0, &restir_empty, &restir_temporal_g2],
        );
        let restir_temporal = crate::core::shader_registry::try_create_compute_pipeline_for_entry(
            device,
            "inv-restir-temporal-compute",
            Some(&temporal_layout),
            &temporal_shader,
            "main",
        )
        .map_err(|e| RenderError::Render(format!("inv-restir-temporal: {e}")))?;

        let spatial_shader = device.registered_shader(
            "inv-restir-spatial", include_str!("../../shaders/pt_restir_spatial.wgsl"),
        );
        let spatial_layout = device.pipeline_layout(
            "inv-restir-spatial-layout", &[&restir_g0, &restir_spatial_g1, &restir_spatial_g2],
        );
        let restir_spatial = crate::core::shader_registry::try_create_compute_pipeline_for_entry(
            device,
            "inv-restir-spatial-compute",
            Some(&spatial_layout),
            &spatial_shader,
            "main",
        )
        .map_err(|e| RenderError::Render(format!("inv-restir-spatial: {e}")))?;

        Ok(Self {
            inv_g0,
            inv_g1,
            inv_g2,
            inv_g2_edge,
            inv_g3,
            inv_g3_edge,
            inv_g2_gbuffer,
            inv_g2_score_spatial,
            restir_g0,
            restir_empty,
            restir_temporal_g2,
            restir_spatial_g1,
            restir_spatial_g2,
            terrain,
            terrain_publish,
            terrain_gbuffer,
            restir_temporal,
            restir_spatial,
            clear,
            clear_grad,
            accum_mean,
            replay_clear,
            wsnap,
            loss,
            shade,
            score_candidate,
            score_spatial,
            edge,
        })
    }
}
