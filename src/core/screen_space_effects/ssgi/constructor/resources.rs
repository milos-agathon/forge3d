use crate::core::gpu_types::DeviceSetup as _;
use super::*;

pub(super) fn create_buffers(device: &Device) -> RenderResult<ConstructorBuffers> {
    let comp_params: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
    Ok(ConstructorBuffers {
        settings_buffer: uniform_buffer::<SsgiSettings>(device, "ssgi_settings")?,
        camera_buffer: uniform_buffer::<CameraParams>(device, "ssgi_camera")?,
        composite_uniform: device.tracked_updatable_uniform("ssgi.composite.uniform", &comp_params)?,
    })
}

pub(super) fn create_textures(
    device: &Device,
    width: u32,
    height: u32,
    material_format: TextureFormat,
    half_res: bool,
) -> RenderResult<ConstructorResources> {
    let viewport = create_viewport_textures(device, width, height, material_format, half_res)?;
    let (env_texture, env_view) = environment_cube(
        device,
        "ssgi_env_cube",
        &TextureViewDescriptor {
            label: Some("ssgi_env_cube_view"),
            format: Some(TextureFormat::Rgba8Unorm),
            dimension: Some(TextureViewDimension::Cube),
            ..Default::default()
        },
    )?;

    Ok(ConstructorResources {
        viewport,
        env_texture,
        env_view,
        env_sampler: device.create_sampler(&SamplerDescriptor::default()),
        linear_sampler: device.linear_sampler("ssgi.linear.sampler", wgpu::FilterMode::Linear),
    })
}

pub(in super::super) fn create_viewport_textures(
    device: &Device,
    width: u32,
    height: u32,
    material_format: TextureFormat,
    half_res: bool,
) -> RenderResult<ViewportTextures> {
    let size = trace_size(width, height, half_res);
    let hit = TraceTarget::Hit.allocate(device, size)?;
    let radiance = TraceTarget::Radiance.allocate(device, size)?;
    let history = TraceTarget::History.allocate(device, size)?;
    let filtered = TraceTarget::Filtered.allocate(device, size)?;
    let upscaled = effect_texture(
        device,
        "ssgi_upscaled",
        width,
        height,
        TextureFormat::Rgba16Float,
        TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
    )?;
    let composited = effect_texture(
        device,
        "ssgi_composited",
        width,
        height,
        TextureFormat::Rgba8Unorm,
        TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
    )?;

    let history_usage =
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::COPY_SRC;
    let scene_history = repeat_calls! { array using [function allocate_effect_texture; then (?)];
        (device, "ssgi_scene_history_a", width, height, material_format, history_usage),
        (device, "ssgi_scene_history_b", width, height, material_format, history_usage),
    }.map(EffectTexture::from);

    Ok(ViewportTextures {
        hit,
        radiance,
        history,
        filtered,
        upscaled,
        composited,
        scene_history,
    })
}
