use super::*;
use crate::core::temporal_history::TemporalHistoryState;

mod accessors;
mod constructor;
mod resize;
mod runtime;
mod stats;

pub struct SsrRenderer {
    settings: SsrSettings,
    buffers: constructor::ConstructorBuffers,
    concordia_projection: bool,
    pipelines: constructor::ConstructorPipelines,
    layouts: constructor::ConstructorLayouts,

    // ssr_spec_texture   : Rgba16Float raw SSR specular from cs_shade
    //                      (rgb = spec radiance, a = reflection weight in [0,1]).
    specular: EffectTexture,
    // ssr_final_texture  : Rgba16Float SSR after environment fallback
    //                      (rgb = spec radiance, a > 0 for surface hits, a = 0 for
    //                      env-only misses; see fallback_env.wgsl).
    _ssr_final_texture: TrackedTexture,
    ssr_final_view: TextureView,
    // ssr_history_texture: Rgba16Float previous-frame SSR used for temporal filtering.
    history: EffectTexture,
    // ssr_filtered_texture: Rgba16Float temporally filtered SSR (input to composite).
    filtered: EffectTexture,
    // ssr_hit_texture    : Rgba16Float hit buffer from cs_trace (xy = hit UV in [0,1],
    //                      z = normalized step count, w = hit mask in {0,1}).
    hit: EffectTexture,
    // ssr_composited_texture: Rgba8Unorm view of base lighting + SSR specular after
    //                         tone mapping; used by the viewer for SSR previews.
    composited: EffectTexture,
    scene_color_override: Option<TextureView>,

    _env_texture: TrackedTexture,
    env_view: TextureView,
    env_sampler: Sampler,
    linear_sampler: Sampler,
    width: u32,
    height: u32,

    history_state: TemporalHistoryState,

    last_trace_ms: f32,
    last_shade_ms: f32,
    last_fallback_ms: f32,
    stats_readback_pending: bool,
}

pub(crate) use resize::PreparedSsrTargets;

impl SsrRenderer {
    pub(crate) fn configure_concordia_projection(&mut self, device: &Device) -> RenderResult<()> {
        let build = |source, name, layout, entry| {
            let source = super::concordia_reconstruction(source, "camera", "reconstruct_view_position")?
                .replace("normalize(-origin_vs)", "select(normalize(-origin_vs), vec3<f32>(0.0,0.0,1.0), camera.proj_matrix[3][3] != 0.0)")
                .replace("normalize(-view_pos)", "select(normalize(-view_pos), vec3<f32>(0.0,0.0,1.0), camera.proj_matrix[3][3] != 0.0)");
            super::concordia_effect_pipeline(device, name, layout, &source, entry)
        };
        self.pipelines.trace_pipeline = build(
            include_str!("../../shaders/ssr/trace.wgsl"),
            "concordia.ssr.trace",
            &self.layouts.trace_bind_group_layout,
            "cs_trace",
        )?;
        self.pipelines.shade_pipeline = build(
            include_str!("../../shaders/ssr/shade.wgsl"),
            "concordia.ssr.shade",
            &self.layouts.shade_bind_group_layout,
            "cs_shade",
        )?;
        self.pipelines.fallback_pipeline = build(
            include_str!("../../shaders/ssr/fallback_env.wgsl"),
            "concordia.ssr.fallback",
            &self.layouts.fallback_bind_group_layout,
            "cs_fallback",
        )?;
        self.concordia_projection = true;
        Ok(())
    }
}
