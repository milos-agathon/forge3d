use super::*;
use crate::core::resource_tracker::{TrackedBuffer, TrackedTexture};

mod layouts;
mod pipelines;
pub(super) mod resources;

pub(super) struct ConstructorLayouts {
    pub(super) trace_bind_group_layout: BindGroupLayout,
    pub(super) shade_bind_group_layout: BindGroupLayout,
    pub(super) fallback_bind_group_layout: BindGroupLayout,
    pub(super) temporal_bind_group_layout: BindGroupLayout,
    pub(super) composite_bind_group_layout: BindGroupLayout,
}

pub(super) struct ConstructorPipelines {
    pub(super) trace_pipeline: ComputePipeline,
    pub(super) shade_pipeline: ComputePipeline,
    pub(super) fallback_pipeline: ComputePipeline,
    pub(super) temporal_pipeline: ComputePipeline,
    pub(super) composite_pipeline: ComputePipeline,
}

pub(super) struct ConstructorBuffers {
    pub(super) settings_buffer: TrackedBuffer,
    pub(super) camera_buffer: TrackedBuffer,
    pub(super) counters_buffer: TrackedBuffer,
    pub(super) counters_readback: TrackedBuffer,
    pub(super) composite_params: TrackedBuffer,
    pub(super) temporal_params: TrackedBuffer,
}

pub(super) struct ViewportTextures {
    pub(super) specular: EffectTexture,
    pub(super) ssr_final_texture: TrackedTexture,
    pub(super) ssr_final_view: TextureView,
    pub(super) history: EffectTexture,
    pub(super) filtered: EffectTexture,
    pub(super) hit: EffectTexture,
    pub(super) composited: EffectTexture,
}

pub(super) struct ConstructorResources {
    pub(super) viewport: ViewportTextures,
    pub(super) env_texture: TrackedTexture,
    pub(super) env_view: TextureView,
    pub(super) env_sampler: Sampler,
    pub(super) linear_sampler: Sampler,
}

impl SsrRenderer {
    pub fn new(device: &Device, width: u32, height: u32) -> RenderResult<Self> {
        let mut settings = SsrSettings::default();
        settings.inv_resolution = [1.0 / width as f32, 1.0 / height as f32];

        let buffers = resources::create_buffers(device)?;
        let layouts = layouts::create_layouts(device);
        let pipelines = pipelines::create_pipelines(device, &layouts);
        let textures = resources::create_textures(device, width, height)?;

        Ok(Self {
            concordia_projection: false,
            settings,
            buffers,
            pipelines,
            layouts,
            specular: textures.viewport.specular,
            _ssr_final_texture: textures.viewport.ssr_final_texture,
            ssr_final_view: textures.viewport.ssr_final_view,
            history: textures.viewport.history,
            filtered: textures.viewport.filtered,
            hit: textures.viewport.hit,
            composited: textures.viewport.composited,
            scene_color_override: None,
            _env_texture: textures.env_texture,
            env_view: textures.env_view,
            env_sampler: textures.env_sampler,
            linear_sampler: textures.linear_sampler,
            width,
            height,
            history_state: crate::core::temporal_history::TemporalHistoryState::invalid(),
            last_trace_ms: 0.0,
            last_shade_ms: 0.0,
            last_fallback_ms: 0.0,
            stats_readback_pending: false,
        })
    }
}
