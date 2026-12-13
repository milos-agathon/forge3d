use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::core::resource_tracker::{tracked_updatable_uniform_buffer, StorageBufferUsage};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SsrCompositeParamsStd140 {
    boost: f32,
    exposure: f32,
    gamma: f32,
    weight_floor: f32,
    tone_white: f32,
    tone_bias: f32,
    reinhard_k: f32,
    _pad0: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SsrTemporalParamsStd140 {
    temporal_alpha: f32,
    pad: [f32; 3],
}

pub(super) fn create_buffers(device: &Device) -> RenderResult<ConstructorBuffers> {
    Ok(ConstructorBuffers {
        settings_buffer: uniform_buffer::<SsrSettings>(device, "ssr_settings")?,
        camera_buffer: uniform_buffer::<CameraParams>(device, "ssr_camera")?,
        counters_buffer: StorageBufferUsage::COPY_SRC_DST
            .allocate(device, "p5.ssr.counters", std::mem::size_of::<[u32; 5]>() as u64)?,
        counters_readback: device.tracked_readback(
            "p5.ssr.counters.readback", std::mem::size_of::<[u32; 5]>() as u64,
        )?,
        composite_params: tracked_updatable_uniform_buffer(
            device,
            "p5.ssr.composite.params",
            bytemuck::bytes_of(&SsrCompositeParamsStd140 {
                boost: 1.6,
                exposure: 1.1,
                gamma: 1.0,
                weight_floor: 0.2,
                tone_white: 1.0,
                tone_bias: 0.0,
                reinhard_k: 1.0,
                _pad0: 0.0,
            }),
        )?,
        temporal_params: tracked_updatable_uniform_buffer(
            device,
            "p5.ssr.temporal.params",
            bytemuck::bytes_of(&SsrTemporalParamsStd140 {
                temporal_alpha: 0.85,
                pad: [0.0; 3],
            }),
        )?,
    })
}

pub(super) fn create_textures(
    device: &Device,
    width: u32,
    height: u32,
) -> RenderResult<ConstructorResources> {
    let viewport = create_viewport_textures(device, width, height)?;
    let (env_texture, env_view) = environment_cube(
        device,
        "p5.ssr.env.placeholder",
        &TextureViewDescriptor {
            label: Some("p5.ssr.env.view"),
            dimension: Some(TextureViewDimension::Cube),
            ..Default::default()
        },
    )?;
    let env_sampler = linear_sampler(device, "p5.ssr.env.sampler");
    let linear_sampler = linear_sampler(device, "p5.ssr.linear");

    Ok(ConstructorResources {
        viewport,
        env_texture,
        env_view,
        env_sampler,
        linear_sampler,
    })
}

pub(in super::super) fn create_viewport_textures(
    device: &Device,
    width: u32,
    height: u32,
) -> RenderResult<ViewportTextures> {
    let specular =
        reflection_texture(device, "p5.ssr.spec", width, height, true)?;
    let EffectTexture { texture: ssr_final_texture, view: ssr_final_view } =
        reflection_texture(device, "p5.ssr.final", width, height, true)?;
    let history =
        reflection_texture(device, "p5.ssr.history", width, height, false)?;
    let filtered =
        reflection_texture(device, "p5.ssr.filtered", width, height, true)?;
    let hit =
        reflection_texture(device, "p5.ssr.hit", width, height, true)?;
    let composited = effect_texture(
        device,
        "p5.ssr.composited",
        width,
        height,
        TextureFormat::Rgba8Unorm,
        TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC,
    )?;

    Ok(ViewportTextures {
        specular,
        ssr_final_texture,
        ssr_final_view,
        history,
        filtered,
        hit,
        composited,
    })
}

fn reflection_texture(
    device: &Device,
    label: &str,
    width: u32,
    height: u32,
    storage_binding: bool,
) -> RenderResult<EffectTexture> {
    let extra_usage = select_value!(storage_binding =>
        TextureUsages::STORAGE_BINDING; otherwise TextureUsages::COPY_DST);
    effect_texture(
        device,
        label,
        width,
        height,
        TextureFormat::Rgba16Float,
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC | extra_usage,
    )
}

fn linear_sampler(device: &Device, label: &str) -> Sampler {
    use crate::core::gpu_types::descriptor;
    device.create_sampler(&descriptor::linear_sampler(label, wgpu::FilterMode::Linear))
}
