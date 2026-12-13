use super::*;
use crate::core::resource_tracker::{TrackedBuffer, TrackedTexture};

mod layouts;
mod pipelines;
pub(super) mod resources;

pub(super) struct ConstructorLayouts {
    pub(super) trace_bind_group_layout: BindGroupLayout,
    pub(super) shade_bind_group_layout: BindGroupLayout,
    pub(super) temporal_bind_group_layout: BindGroupLayout,
    pub(super) upsample_bind_group_layout: BindGroupLayout,
    pub(super) composite_bind_group_layout: BindGroupLayout,
}

pub(super) struct ConstructorPipelines {
    pub(super) trace_pipeline: ComputePipeline,
    pub(super) shade_pipeline: ComputePipeline,
    pub(super) temporal_pipeline: ComputePipeline,
    pub(super) upsample_pipeline: ComputePipeline,
    pub(super) composite_pipeline: ComputePipeline,
}

pub(super) struct ConstructorBuffers {
    pub(super) settings_buffer: TrackedBuffer,
    pub(super) camera_buffer: TrackedBuffer,
    pub(super) composite_uniform: TrackedBuffer,
}

pub(super) struct ViewportTextures {
    // Output and temporal textures
    // ssgi_hit       : Rgba16Float half-res hit buffer (xy = hit UV in [0,1], z = travelled
    //                   distance in view units, w = hit mask in {0,1}).
    pub(super) hit: EffectTexture,
    // ssgi_texture   : Rgba16Float half-res GI radiance (rgb = diffuse bounce light in
    //                   linear HDR units, a unused/1.0).
    pub(super) radiance: EffectTexture,
    // ssgi_history   : Rgba16Float previous-frame GI radiance used for temporal resolve.
    pub(super) history: EffectTexture,
    // ssgi_filtered  : Rgba16Float temporally filtered GI radiance (same layout as
    //                   ssgi_texture).
    pub(super) filtered: EffectTexture,
    // Full-resolution upscaled output for half-res mode
    // ssgi_upscaled  : Rgba16Float full-res GI radiance after edge-aware upsample.
    pub(super) upscaled: EffectTexture,
    // Composited material (material + SSGI)
    // ssgi_composited: Rgba8Unorm material buffer + SSGI diffuse contribution, used for
    //                   P5 visualization and metrics (not the main HDR lighting buffer).
    pub(super) composited: EffectTexture,
    pub(super) scene_history: [EffectTexture; 2],
}

pub(super) struct ConstructorResources {
    pub(super) viewport: ViewportTextures,
    pub(super) env_texture: TrackedTexture,
    pub(super) env_view: TextureView,
    pub(super) env_sampler: Sampler,
    pub(super) linear_sampler: Sampler,
}

impl SsgiRenderer {
    pub fn new(
        device: &Device,
        width: u32,
        height: u32,
        material_format: TextureFormat,
    ) -> RenderResult<Self> {
        let mut settings = SsgiSettings::default();
        settings.inv_resolution = [1.0 / width as f32, 1.0 / height as f32];

        let buffers = resources::create_buffers(device)?;
        let layouts = layouts::create_layouts(device);
        let pipelines = pipelines::create_pipelines(device, &layouts);
        let textures = resources::create_textures(device, width, height, material_format, false)?;

        Ok(record_fields! { Self;
            (fields
                concordia_projection: false,
                settings,
                buffers,
                frame_index: 0,
                pipelines,
                layouts,
                targets: textures.viewport,
                history_valid: false,
                scene_history_index: 0,
                scene_history_ready: false,
                scene_color_override: None,
                linear_sampler: textures.linear_sampler,
                _env_texture: textures.env_texture,
                env_view: textures.env_view,
                env_sampler: textures.env_sampler,
                width,
                height,
                half_res: false,
            )
            (value 0.0; last_trace_ms, last_shade_ms, last_temporal_ms, last_upsample_ms)
        })
    }
}
