use crate::core::{gpu_types::DeviceSetup as _, gpu_timing::OneShotTiming};
use super::layouts::{
    create_layout, RESTIR_SPATIAL_REUSE, RESTIR_SPATIAL_SCENE, RESTIR_TEMPORAL, TERRAIN_GBUFFER,
};
use super::*;

impl HybridPathTracer {
    pub fn new() -> Result<Self, RenderError> {
        Self::new_on(try_ctx_generation()?)
    }

    pub(crate) fn new_on(context: Arc<GpuGeneration>) -> Result<Self, RenderError> {
        Self::new_with_source(crate::shader_sources::hybrid_kernel(), context)
    }

    /// Build all pipelines from a caller-supplied assembled kernel. Used by
    /// render_terrain_reference when a validated SdfScene is specialized into
    /// the shared shader's constant declarations before module creation.
    pub(super) fn new_with_source(
        shader_src: String,
        context: Arc<GpuGeneration>,
    ) -> Result<Self, RenderError> {
        context.check_live()?;
        let layout = Self::create_scene_layout(&context.device);
        Self::new_with_source_and_scene(shader_src, layout, false, context)
    }

    /// Build all pipelines from an assembled kernel and an explicit group-1
    /// (scene) layout. The fused path passes the scene layout that carries
    /// the extra splat/LiDAR/BVH bindings its specialized kernel declares.
    pub(super) fn new_with_source_and_scene(
        shader_src: String,
        scene_layout: wgpu::BindGroupLayout,
        fused: bool,
        context: Arc<GpuGeneration>,
    ) -> Result<Self, RenderError> {
        use crate::core::gpu_types::descriptor;
        let device = &context.device;
        let shader = device.registered_shader("hybrid-pt-kernel", &shader_src);

        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            create_layout(device, label, entries)
        };
        let layouts = HybridBindGroupLayouts {
            uniforms: Self::create_uniforms_layout(device),
            scene: scene_layout,
            accum: Self::create_accum_layout(device),
            output: Self::create_output_layout(device),
            terrain_gbuffer: layout("hybrid-pt-bgl2-terrain-gbuffer", &TERRAIN_GBUFFER),
            restir_temporal: layout("hybrid-pt-bgl-restir-temporal", &RESTIR_TEMPORAL),
            restir_spatial_scene: layout(
                "hybrid-pt-bgl-restir-spatial-scene",
                &RESTIR_SPATIAL_SCENE,
            ),
            restir_spatial_reuse: layout(
                "hybrid-pt-bgl-restir-spatial-reuse",
                &RESTIR_SPATIAL_REUSE,
            ),
            empty: layout("hybrid-pt-bgl-empty", &[]),
        };

        // Four bind groups — the whole pipeline stays runnable on adapters
        // capped at max_bind_groups = 4 (lighting lives in group 0).
        let pipeline_layout = device.pipeline_layout("hybrid-pt-pipeline-layout", &[
            &layouts.uniforms,
            &layouts.scene,
            &layouts.accum,
            &layouts.output,
        ]);
        let pipeline = crate::core::shader_registry::create_compute_pipeline_scoped(
            device,
            &descriptor::compute_main("hybrid-pt-compute", Some(&pipeline_layout), &shader),
        );
        let pipeline_terrain = device.compute_entry(
            "hybrid-pt-terrain-compute",
            &pipeline_layout,
            &shader,
            "main_terrain",
        );
        let aether_reference_layout =
            device.create_pipeline_layout(&descriptor::pipeline_layout(
                "hybrid-pt-aether-spectral-reference-layout",
                &[&layouts.uniforms, &layouts.scene, &layouts.accum],
            ));
        let pipeline_aether_reference =
            device.compute_entry(
                "hybrid-pt-aether-spectral-reference-compute",
                &aether_reference_layout,
                &shader,
                "main_aether_spectral_reference",
            );

        // ReSTIR G-buffer entry: its group-2 variant carries the G-buffer
        // storage bindings so the main kernels stay within 8 storage buffers
        // per compute stage.
        let gbuffer_layout = device.create_pipeline_layout(&descriptor::pipeline_layout(
            "hybrid-pt-terrain-gbuffer-layout",
            &[&layouts.uniforms, &layouts.scene, &layouts.terrain_gbuffer],
        ));
        let pipeline_terrain_gbuffer = device.compute_entry(
            "hybrid-pt-terrain-gbuffer-compute",
            &gbuffer_layout,
            &shader,
            "main_terrain_gbuffer",
        );

        // Canonical ReSTIR reuse passes, compiled from the same WGSL the
        // wavefront scheduler uses so the reservoir layout stays one contract.
        let temporal_shader = device.registered_shader(
            "hybrid-pt-restir-temporal", include_str!("../../shaders/pt_restir_temporal.wgsl"),
        );
        let temporal_layout = device.create_pipeline_layout(&descriptor::pipeline_layout(
            "hybrid-pt-restir-temporal-layout",
            &[&layouts.uniforms, &layouts.empty, &layouts.restir_temporal],
        ));
        let pipeline_restir_temporal = device.compute_entry(
            "hybrid-pt-restir-temporal-compute",
            &temporal_layout,
            &temporal_shader,
            "main",
        );

        let spatial_shader = device.registered_shader(
            "hybrid-pt-restir-spatial", include_str!("../../shaders/pt_restir_spatial.wgsl"),
        );
        let spatial_layout = device.pipeline_layout("hybrid-pt-restir-spatial-layout", &[
            &layouts.uniforms,
            &layouts.restir_spatial_scene,
            &layouts.restir_spatial_reuse,
        ]);
        let pipeline_restir_spatial = device.compute_entry(
            "hybrid-pt-restir-spatial-compute",
            &spatial_layout,
            &spatial_shader,
            "main",
        );

        let pipeline_terrain_publish = device.compute_entry(
            "hybrid-pt-terrain-publish-compute",
            &pipeline_layout,
            &shader,
            "main_terrain_publish",
        );

        context.check_live()?;
        Ok(Self {
            context,
            pipeline_terrain_publish,
            layouts,
            pipeline,
            pipeline_terrain,
            pipeline_aether_reference,
            pipeline_terrain_gbuffer,
            pipeline_restir_temporal,
            pipeline_restir_spatial,
            fused,
        })
    }
}

pub(super) const HYBRID_AOVS: [AovKind; 7] = [
    AovKind::Albedo,
    AovKind::Normal,
    AovKind::Depth,
    AovKind::Direct,
    AovKind::Indirect,
    AovKind::Emission,
    AovKind::Visibility,
];

pub(super) fn aov_views(frames: &AovFrames) -> [wgpu::TextureView; HYBRID_AOVS.len()] {
    HYBRID_AOVS.map(|kind| {
        frames
            .get_texture(kind)
            .unwrap()
            .create_view(&Default::default())
    })
}

pub(super) fn output_entries<'a>(
    beauty: &'a wgpu::TextureView,
    aovs: &'a [wgpu::TextureView],
) -> Vec<wgpu::BindGroupEntry<'a>> {
    use crate::core::gpu_types::binding;
    crate::util::map_collect(
        std::iter::once(beauty).chain(aovs).enumerate(),
        |(slot, view)| binding::texture(slot as u32, view),
    )
}

macro_rules! restir_bind_groups {
    (
        $device:expr, $layouts:expr, $mode:literal,
        views = $views:expr, uniforms = $uniforms:expr, gbuffer = $gbuffer:expr,
        lights = $lights:expr, reservoirs = $reservoirs:expr $(,)?
    ) => {{
        use crate::core::gpu_types::binding;
        let [height, minmax] = $views;
        let [terrain, curvature] = $uniforms;
        let [normal, position] = $gbuffer;
        let [area, directional] = $lights;
        let [prev, curr, out] = $reservoirs;
        let layouts = $layouts;
        let group = |label, layout, entries: &[wgpu::BindGroupEntry<'_>]| {
            $device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries,
            })
        };
        (
            group(
                concat!("hybrid-pt-", $mode, "-bg-gbuffer"),
                &layouts.terrain_gbuffer,
                &[
                    binding::texture(1, height),
                    binding::texture(2, minmax),
                    binding::resource(3, terrain.as_entire_binding()),
                    binding::resource(8, normal.as_entire_binding()),
                    binding::resource(9, position.as_entire_binding()),
                    binding::resource(10, curvature.as_entire_binding()),
                ],
            ),
            group(
                concat!("hybrid-pt-", $mode, "-bg-empty"),
                &layouts.empty,
                &[],
            ),
            group(
                concat!("hybrid-pt-", $mode, "-bg-restir-temporal"),
                &layouts.restir_temporal,
                &[
                    binding::resource(0, prev.as_entire_binding()),
                    binding::resource(1, curr.as_entire_binding()),
                    binding::resource(2, out.as_entire_binding()),
                ],
            ),
            group(
                concat!("hybrid-pt-", $mode, "-bg-restir-spatial-scene"),
                &layouts.restir_spatial_scene,
                &[
                    binding::resource(4, area.as_entire_binding()),
                    binding::resource(5, directional.as_entire_binding()),
                    binding::resource(10, normal.as_entire_binding()),
                    binding::resource(11, position.as_entire_binding()),
                ],
            ),
            group(
                concat!("hybrid-pt-", $mode, "-bg-restir-spatial-reuse"),
                &layouts.restir_spatial_reuse,
                &[
                    binding::resource(0, out.as_entire_binding()),
                    binding::resource(1, prev.as_entire_binding()),
                ],
            ),
        )
    }};
}

pub(super) fn encode_restir_dispatch(
    encoder: &mut wgpu::CommandEncoder,
    mut timing: Option<&mut OneShotTiming>,
    (label, clock, shader): (&str, &str, &str),
    pipeline: &wgpu::ComputePipeline,
    groups: &[&wgpu::BindGroup],
    grid: [u32; 2],
) {
    use crate::core::gpu_types::descriptor;

    let scope = timing
        .as_mut()
        .and_then(|timer| timer.begin(encoder, clock));
    {
        let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass(label));
        crate::core::shader_registry::record_shader_use(shader);
        pass.set_pipeline(pipeline);
        for (binding, &group) in groups.iter().enumerate() {
            pass.set_bind_group(binding as u32, group, &[]);
        }
        pass.dispatch_workgroups(grid[0], grid[1], 1);
    }
    apply_if!(let Some(timer) = timing => timer.end(encoder, scope, 1))
}

macro_rules! encode_restir_frame {
    (
        $tracer:expr, $encoder:expr, $timing:expr, $mode:literal, $reuse_prefix:literal,
        trace = $trace:expr, base = $base:expr, reuse = $reuse:expr,
        accumulation = $accumulation:expr, grids = $grids:expr $(,)?
    ) => {{
        let mut timing = $timing;
        let [uniforms, scene] = $base;
        let [input, output] = $accumulation;
        let (pipeline, trace_input, trace_output, shader) = $trace;
        let [empty, temporal, spatial_scene, spatial_reuse] = $reuse;
        let [image_grid, pixel_grid] = $grids;
        let mut dispatch = |names, pipeline, groups: &[&wgpu::BindGroup], grid| {
            $crate::path_tracing::hybrid_compute::setup::encode_restir_dispatch(
                $encoder,
                timing.as_deref_mut(),
                names,
                pipeline,
                groups,
                grid,
            );
        };
        dispatch(
            (
                concat!("hybrid-pt-", $mode, "-cpass"),
                concat!("hybrid_pt.", $mode),
                shader,
            ),
            pipeline,
            &[uniforms, scene, trace_input, trace_output],
            image_grid,
        );
        dispatch(
            (
                concat!("hybrid-pt-", $reuse_prefix, "restir-temporal-cpass"),
                "hybrid_pt.restir_temporal",
                "hybrid-pt-restir-temporal",
            ),
            &$tracer.pipeline_restir_temporal,
            &[uniforms, empty, temporal],
            pixel_grid,
        );
        dispatch(
            (
                concat!("hybrid-pt-", $reuse_prefix, "restir-spatial-cpass"),
                "hybrid_pt.restir_spatial",
                "hybrid-pt-restir-spatial",
            ),
            &$tracer.pipeline_restir_spatial,
            &[uniforms, spatial_scene, spatial_reuse],
            pixel_grid,
        );
        dispatch(
            (
                concat!("hybrid-pt-", $mode, "-publish-cpass"),
                concat!("hybrid_pt.", $mode, "_publish"),
                "hybrid-pt-kernel",
            ),
            &$tracer.pipeline_terrain_publish,
            &[uniforms, scene, input, output],
            image_grid,
        );
    }};
}

pub(super) use {encode_restir_frame, restir_bind_groups};
