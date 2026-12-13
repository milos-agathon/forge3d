use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::core::resource_tracker::{
    tracked_updatable_uniform_buffer, TrackedBuffer,
};

pub(in crate::core::screen_space_effects) struct SsaoSharedBuffers {
    pub settings_buffer: TrackedBuffer,
    pub camera_buffer: TrackedBuffer,
    pub blur_settings: TrackedBuffer,
    pub temporal_params_buffer: TrackedBuffer,
    pub comp_uniform: TrackedBuffer,
}

pub(crate) struct SsaoViewportTextures {
    pub raw: EffectTexture,
    pub blurred: EffectTexture,
    pub history: EffectTexture,
    pub resolved: EffectTexture,
    pub temporary: EffectTexture,
    pub composited: EffectTexture,
}

pub(super) struct SsaoTextures {
    pub viewport: SsaoViewportTextures,
    pub noise: EffectTexture,
    pub noise_sampler: Sampler,
}

pub(super) fn create_shared_buffers(
    device: &Device,
    settings: &SsaoSettings,
) -> RenderResult<SsaoSharedBuffers> {
    let settings_buffer = uniform_buffer::<SsaoSettings>(device, "ssao_settings")?;
    let camera_buffer = uniform_buffer::<CameraParams>(device, "ssao_camera")?;

    let blur_params = BlurSettingsStd140 {
        blur_radius: 6,
        depth_sigma: 0.1,
        normal_sigma: 0.6,
        _pad: 0,
    };
    let blur_settings = device.tracked_updatable_uniform("ssao.blur.settings", &blur_params)?;

    let temporal_params = SsaoTemporalParamsUniform {
        temporal_alpha: 0.2,
        _pad: [0.0; 7],
    };
    repeat_calls! { bind [function tracked_updatable_uniform_buffer; before (device) then (?)];
        temporal_params_buffer => ("ssao.temporal.params", bytemuck::bytes_of(&temporal_params)),
        _ssr_composite_params => (
            "p5.ssr.composite.params",
            bytemuck::cast_slice(&[1.0, 0.0, 0.0, 0.0]),
        ),
        _ssao_composite_params => (
            "ssao.comp.uniform",
            bytemuck::cast_slice(&[1.0, 0.0, 0.0, 0.0]),
        ),
    };

    let comp_params: [f32; 4] = [1.0, 1.0, 0.0, 0.0];
    let comp_uniform = device.tracked_updatable_uniform("ssao.comp.uniform", &comp_params)?;

    let _ = settings;

    Ok(SsaoSharedBuffers {
        settings_buffer,
        camera_buffer,
        blur_settings,
        temporal_params_buffer,
        comp_uniform,
    })
}

pub(super) fn create_textures(
    device: &Device,
    width: u32,
    height: u32,
) -> RenderResult<SsaoTextures> {
    let (noise, noise_sampler) = create_noise_resources(device)?;
    Ok(SsaoTextures {
        viewport: create_viewport_textures(device, width, height)?,
        noise,
        noise_sampler,
    })
}

pub(super) fn create_viewport_textures(
    device: &Device,
    width: u32,
    height: u32,
) -> RenderResult<SsaoViewportTextures> {
    let occlusion_texture =
        |label, usage| effect_texture(device, label, width, height, TextureFormat::R32Float, usage);
    let raw = occlusion_texture(
        "ssao_texture",
        TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC,
    )?;
    let blurred = occlusion_texture(
        "ssao_blurred",
        TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC,
    )?;
    let temporary = occlusion_texture(
        "ssao_tmp",
        TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
    )?;
    let history = occlusion_texture(
        "ssao_history",
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
    )?;
    let resolved = occlusion_texture(
        "ssao_resolved",
        TextureUsages::STORAGE_BINDING
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_SRC
            | TextureUsages::COPY_DST,
    )?;
    let composited = effect_texture(
        device,
        "ssao_composited",
        width,
        height,
        TextureFormat::Rgba8Unorm,
        TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
    )?;

    Ok(SsaoViewportTextures {
        raw,
        blurred,
        history,
        resolved,
        temporary,
        composited,
    })
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BlurSettingsStd140 {
    blur_radius: u32,
    depth_sigma: f32,
    normal_sigma: f32,
    _pad: u32,
}

fn create_noise_resources(device: &Device) -> RenderResult<(EffectTexture, Sampler)> {
    let noise_size = 4u32;
    let mut noise_data: Vec<f32> = vec![0.0; (noise_size * noise_size) as usize];
    for (i, sample) in noise_data.iter_mut().enumerate() {
        *sample = (i as f32 * 0.618033988749895) % 1.0;
    }
    let _ = noise_data;

    let noise = effect_texture(
        device,
        "ssao_noise",
        noise_size,
        noise_size,
        TextureFormat::R32Float,
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
    )?;
    let noise_sampler = device.create_sampler(&SamplerDescriptor {
        label: Some("ssao_noise_sampler"),
        address_mode_u: AddressMode::Repeat,
        address_mode_v: AddressMode::Repeat,
        address_mode_w: AddressMode::Repeat,
        ..Default::default()
    });

    Ok((noise, noise_sampler))
}
