use super::*;
use crate::core::shader_registry::create_labeled_shader_module;

pub(super) fn create_pipelines(
    device: &Device,
    layouts: &ConstructorLayouts,
) -> ConstructorPipelines {
    repeat_calls! { bind [function create_labeled_shader_module; before (device)];
        trace_shader => ("p5.ssr.trace", include_str!("../../../../shaders/ssr/trace.wgsl")),
        shade_shader => ("p5.ssr.shade", include_str!("../../../../shaders/ssr/shade.wgsl")),
        fallback_shader => (
            "p5.ssr.fallback",
            include_str!("../../../../shaders/ssr/fallback_env.wgsl"),
        ),
        temporal_shader => (
            "p5.ssr.temporal",
            include_str!("../../../../shaders/ssr/temporal.wgsl"),
        ),
        composite_shader => (
            "p5.ssr.composite",
            include_str!("../../../../shaders/ssr/composite.wgsl"),
        ),
    };

    ConstructorPipelines {
        trace_pipeline: create_effect_pipeline(
            device,
            concat!("p5.ssr.trace", ".pipeline"),
            "p5.ssr.trace",
            "cs_trace",
            &trace_shader,
            &layouts.trace_bind_group_layout,
        ),
        shade_pipeline: create_effect_pipeline(
            device,
            concat!("p5.ssr.shade", ".pipeline"),
            "p5.ssr.shade",
            "cs_shade",
            &shade_shader,
            &layouts.shade_bind_group_layout,
        ),
        fallback_pipeline: create_effect_pipeline(
            device,
            concat!("p5.ssr.fallback", ".pipeline"),
            "p5.ssr.fallback",
            "cs_fallback",
            &fallback_shader,
            &layouts.fallback_bind_group_layout,
        ),
        temporal_pipeline: create_effect_pipeline(
            device,
            concat!("p5.ssr.temporal", ".pipeline"),
            "p5.ssr.temporal",
            "cs_temporal",
            &temporal_shader,
            &layouts.temporal_bind_group_layout,
        ),
        composite_pipeline: create_effect_pipeline(
            device,
            concat!("p5.ssr.composite", ".pipeline"),
            "p5.ssr.composite",
            "cs_ssr_composite",
            &composite_shader,
            &layouts.composite_bind_group_layout,
        ),
    }
}
