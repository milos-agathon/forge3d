use crate::core::gpu_types::{DeviceSetup as _, layout::compute::{storage, uniform}};
use crate::core::shader_registry::{create_compute_pipeline_for_entry, create_labeled_shader_module};
use wgpu::{BindGroupLayout, BindGroupLayoutEntry, ComputePipeline, Device, ShaderModule};

/// Writable queue slots shared by pipeline layouts and their bound buffers.
/// Ray generation and shadow use the first pair, the other queue stages use all six.
pub(super) const QUEUE_BINDINGS: [BindGroupLayoutEntry; 6] = [
    storage(0, false),
    storage(1, false),
    storage(2, false),
    storage(3, false),
    storage(4, false),
    storage(5, false),
];

/// All compute pipelines for wavefront path tracing stages
pub struct WavefrontPipelines {
    pub raygen: ComputePipeline,
    pub intersect: ComputePipeline,
    pub shade: ComputePipeline,
    pub scatter: ComputePipeline,
    pub shadow: ComputePipeline,
    pub restir_init: ComputePipeline,
    pub restir_temporal: ComputePipeline,
    pub restir_spatial: ComputePipeline,
    pub ao_compute: ComputePipeline,
    pub uniforms_bind_group_layout: BindGroupLayout,
    pub scene_bind_group_layout: BindGroupLayout,
    pub accum_bind_group_layout: BindGroupLayout,
    pub restir_bind_group_layout: BindGroupLayout,
    pub restir_temporal_bind_group_layout: BindGroupLayout,
    pub restir_spatial_bind_group_layout: BindGroupLayout,
    pub restir_scene_spatial_bind_group_layout: BindGroupLayout,
    pub ao_bind_group_layout: BindGroupLayout,
}

impl WavefrontPipelines {
    pub fn new(device: &Device) -> Result<Self, Box<dyn std::error::Error>> {
        let shader =
            |label: &str, source: &str| create_labeled_shader_module(device, label, source);
        repeat_calls! { bind [function shader];
            raygen_shader => ("pt-raygen-shader", include_str!("../../shaders/pt_raygen.wgsl")),
            intersect_shader => (
                "pt-intersect-shader",
                include_str!("../../shaders/pt_intersect.wgsl"),
            ),
            shade_shader => ("pt-shade-shader", include_str!("../../shaders/pt_shade.wgsl")),
            scatter_shader => ("pt-scatter-shader", include_str!("../../shaders/pt_scatter.wgsl")),
            shadow_shader => ("pt-shadow-shader", include_str!("../../shaders/pt_shadow.wgsl")),
            restir_init_shader => (
                "pt-restir-init-shader",
                include_str!("../../shaders/pt_restir_init.wgsl"),
            ),
            restir_temporal_shader => (
                "pt-restir-temporal-shader",
                include_str!("../../shaders/pt_restir_temporal.wgsl"),
            ),
            restir_spatial_shader => (
                "pt-restir-spatial-shader",
                include_str!("../../shaders/pt_restir_spatial.wgsl"),
            ),
            ao_shader => ("ao-from-aovs-shader", include_str!("../../shaders/ao_from_aovs.wgsl")),
        };

        let group_layout = |label: &str, entries: &[BindGroupLayoutEntry]| {
            device.bind_group_layout(label, entries)
        };
        repeat_calls! { bind [function group_layout];
            uniforms_layout => ("uniforms-layout", &[uniform(0)]),
            scene_layout => (
                "scene-layout",
                &[
                    storage(0, true),
                    storage(1, true),
                    storage(2, true),
                    storage(3, true),
                    storage(4, true),
                    storage(5, true),
                    storage(6, true),
                    storage(7, true),
                    storage(8, true),
                    storage(9, true),
                    storage(10, false),
                    storage(11, false),
                    uniform(12),
                    storage(13, false),
                    storage(14, true),
                    storage(15, true),
                    storage(16, false),
                    storage(17, false),
                    storage(18, false),
                    uniform(19),
                    storage(20, true),
                    uniform(21),
                ],
            ),
            accum_layout => ("accum-layout", &[storage(0, false)]),
            restir_layout => (
                "restir-layout",
                &[
                    storage(0, false),
                    storage(1, true),
                    storage(2, true),
                    storage(3, true),
                ],
            ),
            temporal_layout => (
                "restir-temporal-layout",
                &[storage(0, true), storage(1, true), storage(2, false)],
            ),
            spatial_layout => ("restir-spatial-layout", &[storage(0, true), storage(1, false)]),
        };
        let spatial_scene_layout = group_layout(
            "restir-scene-spatial-layout",
            &[
                storage(4, true),
                storage(5, true),
                storage(10, true),
                storage(11, true),
            ],
        );
        let ao_layout = group_layout(
            "ao-bind-group-layout",
            &[
                storage(0, true),
                storage(1, true),
                storage(2, false),
                uniform(3),
            ],
        );

        let pipeline = |label: &str,
                        layout_label: &str,
                        shader: &ShaderModule,
                        groups: &[&BindGroupLayout]| {
            let layout = device.pipeline_layout(layout_label, groups);
            create_compute_pipeline_for_entry(device, label, Some(&layout), shader, "main")
        };

        let raygen = pipeline(
            "raygen-pipeline",
            "raygen-pipeline-layout",
            &raygen_shader,
            &[
                &uniforms_layout,
                &scene_layout,
                &group_layout("raygen-queue-layout", &QUEUE_BINDINGS[..2]),
                &accum_layout,
            ],
        );
        let intersect = pipeline(
            "intersect-pipeline",
            "intersect-pipeline-layout",
            &intersect_shader,
            &[
                &uniforms_layout,
                &scene_layout,
                &group_layout("intersect-queue-layout", &QUEUE_BINDINGS),
            ],
        );
        let shade = pipeline(
            "shade-pipeline",
            "shade-pipeline-layout",
            &shade_shader,
            &[
                &uniforms_layout,
                &scene_layout,
                &group_layout("shade-queue-layout", &QUEUE_BINDINGS),
                &accum_layout,
            ],
        );
        let scatter = pipeline(
            "scatter-pipeline",
            "scatter-pipeline-layout",
            &scatter_shader,
            &[
                &uniforms_layout,
                &scene_layout,
                &group_layout("scatter-queue-layout", &QUEUE_BINDINGS),
                &accum_layout,
            ],
        );
        let shadow = pipeline(
            "shadow-pipeline",
            "shadow-pipeline-layout",
            &shadow_shader,
            &[
                &uniforms_layout,
                &scene_layout,
                &group_layout("shadow-queue-layout", &QUEUE_BINDINGS[..2]),
                &accum_layout,
            ],
        );
        let restir_init = pipeline(
            "restir-init-pipeline",
            "restir-init-pipeline-layout",
            &restir_init_shader,
            &[&uniforms_layout, &scene_layout, &restir_layout],
        );
        let restir_temporal = pipeline(
            "restir-temporal-pipeline",
            "restir-temporal-pipeline-layout",
            &restir_temporal_shader,
            &[&uniforms_layout, &scene_layout, &temporal_layout],
        );
        let restir_spatial = pipeline(
            "restir-spatial-pipeline",
            "restir-spatial-pipeline-layout",
            &restir_spatial_shader,
            &[&uniforms_layout, &spatial_scene_layout, &spatial_layout],
        );
        let ao_compute = pipeline(
            "ao-from-aovs-pipeline",
            "ao-pipeline-layout",
            &ao_shader,
            &[&ao_layout],
        );

        Ok(Self {
            raygen,
            intersect,
            shade,
            scatter,
            shadow,
            restir_init,
            restir_temporal,
            restir_spatial,
            ao_compute,
            uniforms_bind_group_layout: uniforms_layout,
            scene_bind_group_layout: scene_layout,
            accum_bind_group_layout: accum_layout,
            restir_bind_group_layout: restir_layout,
            restir_temporal_bind_group_layout: temporal_layout,
            restir_spatial_bind_group_layout: spatial_layout,
            restir_scene_spatial_bind_group_layout: spatial_scene_layout,
            ao_bind_group_layout: ao_layout,
        })
    }
}
