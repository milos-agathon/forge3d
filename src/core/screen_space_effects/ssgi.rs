use super::*;
use crate::core::resource_tracker::TrackedTexture;

mod accessors;
mod constructor;
mod controls;
mod resize;
mod runtime;

fn trace_size(width: u32, height: u32, half_res: bool) -> (u32, u32) {
    select_value!(half_res => ((width / 2).max(1), (height / 2).max(1)); otherwise (width, height))
}

enum TraceTarget {
    Hit,
    Radiance,
    History,
    Filtered,
}

impl TraceTarget {
    fn allocate(
        self,
        device: &Device,
        (width, height): (u32, u32),
    ) -> RenderResult<EffectTexture> {
        let sampled = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC;
        let storage = sampled | TextureUsages::STORAGE_BINDING;
        let (label, usage) = match self {
            Self::Hit => ("ssgi_hit", storage),
            Self::Radiance => ("ssgi_texture", storage),
            Self::History => ("ssgi_history", sampled | TextureUsages::COPY_DST),
            Self::Filtered => ("ssgi_filtered", storage | TextureUsages::COPY_DST),
        };
        allocate_effect_texture(
            device,
            label,
            width,
            height,
            TextureFormat::Rgba16Float,
            usage,
        ).map(EffectTexture::from)
    }
}

/// SSGI renderer
pub struct SsgiRenderer {
    settings: SsgiSettings,
    buffers: constructor::ConstructorBuffers,
    frame_index: u32,

    // Pipelines
    concordia_projection: bool,
    pipelines: constructor::ConstructorPipelines,
    layouts: constructor::ConstructorLayouts,

    targets: constructor::ViewportTextures,
    history_valid: bool,
    scene_history_index: usize,
    scene_history_ready: bool,
    scene_color_override: Option<TextureView>,
    linear_sampler: Sampler,

    // Env
    _env_texture: TrackedTexture,
    env_view: TextureView,
    env_sampler: Sampler,

    width: u32,
    height: u32,
    half_res: bool,

    // Timings (ms)
    last_trace_ms: f32,
    last_shade_ms: f32,
    last_temporal_ms: f32,
    last_upsample_ms: f32,
}

pub(crate) use resize::PreparedSsgiTargets;

impl SsgiRenderer {
    pub(crate) fn configure_concordia_projection(&mut self, device: &Device) -> RenderResult<()> {
        let source = super::concordia_reconstruction(
            include_str!("../../shaders/ssgi/trace.wgsl"),
            "uCam",
            "reconstruct_view_position",
        )?;
        self.pipelines.trace_pipeline = super::concordia_effect_pipeline(
            device,
            "concordia.ssgi.trace",
            &self.layouts.trace_bind_group_layout,
            &source,
            "cs_trace",
        )?;
        self.concordia_projection = true;
        Ok(())
    }
}
