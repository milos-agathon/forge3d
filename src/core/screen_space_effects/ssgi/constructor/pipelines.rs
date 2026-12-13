use super::*;
use crate::core::shader_registry::create_labeled_shader_module;

pub(super) fn create_pipelines(
    device: &Device,
    layouts: &ConstructorLayouts,
) -> ConstructorPipelines {
    repeat_calls! { bind [function create_labeled_shader_module; before (device)];
        trace_shader => ("p5.ssgi.trace", include_str!("../../../../shaders/ssgi/trace.wgsl")),
        shade_shader => ("p5.ssgi.shade", include_str!("../../../../shaders/ssgi/shade.wgsl")),
        temporal_shader => (
            "p5.ssgi.temporal",
            include_str!("../../../../shaders/ssgi/resolve_temporal.wgsl"),
        ),
        upsample_shader => (
            "p5.ssgi.upsample",
            include_str!("../../../../shaders/filters/edge_aware_upsample.wgsl"),
        ),
        composite_shader => (
            "p5.ssgi.composite",
            include_str!("../../../../shaders/ssgi/composite.wgsl"),
        ),
    };

    let pipeline = |label, entry, module, group| {
        create_effect_pipeline(device, label, label, entry, module, group)
    };
    ConstructorPipelines {
        trace_pipeline: pipeline(
            "ssgi_trace_pipeline",
            "cs_trace",
            &trace_shader,
            &layouts.trace_bind_group_layout,
        ),
        shade_pipeline: pipeline(
            "ssgi_shade_pipeline",
            "cs_shade",
            &shade_shader,
            &layouts.shade_bind_group_layout,
        ),
        temporal_pipeline: pipeline(
            "ssgi_temporal_pipeline",
            "cs_resolve_temporal",
            &temporal_shader,
            &layouts.temporal_bind_group_layout,
        ),
        upsample_pipeline: pipeline(
            "ssgi_upsample_pipeline",
            "cs_edge_aware_upsample",
            &upsample_shader,
            &layouts.upsample_bind_group_layout,
        ),
        composite_pipeline: pipeline(
            "ssgi_composite_pipeline",
            "cs_ssgi_composite",
            &composite_shader,
            &layouts.composite_bind_group_layout,
        ),
    }
}
