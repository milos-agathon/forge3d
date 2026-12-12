use crate::core::{
    error::{OrError as _, RenderError, RenderResult},
    gpu_types::{
        DeviceSetup as _, QueueUpload as _, RenderPassExt as _,
        color_attachment as gpu_color_attachment, layout as gpu_layout, labeled_encoder,
        draw_fullscreen,
    },
    resource_tracker::{tracked_uniform_buffer, TrackedBuffer, TrackedTexture},
};
use super::night::{NightInstance, MAX_NIGHT_INSTANCES};
use std::{num::NonZeroU64, sync::Arc};

const MOON_DATA: &[u8] = include_bytes!("../../assets/astro/moon_albedo.bin");

pub struct NightGpuResources {
    pub pipeline: wgpu::RenderPipeline,
    pub instances: TrackedBuffer,
    pub bind_group: wgpu::BindGroup,
    pub moon_texture: TrackedTexture,
}

pub fn create_resources(
    device: &Arc<wgpu::Device>,
    queue: &wgpu::Queue,
    camera_layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
) -> RenderResult<NightGpuResources> {
    use crate::core::gpu_types::{descriptor, binding, layout};
    let layout = device.bind_group_layout("astro.night.bgl", &[
        gpu_layout::buffer_with_options(
            0,
            wgpu::ShaderStages::VERTEX,
            wgpu::BufferBindingType::Storage { read_only: true },
            false,
            NonZeroU64::new(std::mem::size_of::<NightInstance>() as u64),
        ),
        layout::filterable_texture_2d(1, wgpu::ShaderStages::FRAGMENT),
        layout::filtering_sampler(2, wgpu::ShaderStages::FRAGMENT),
    ]);
    let shader = device.registered_shader("astro.night.shader", include_str!("../shaders/stars.wgsl"));
    let pipeline_layout = device.pipeline_layout("astro.night.pl", &[&layout, camera_layout]);
    let pipeline =
        crate::core::shader_registry::with_error_scope(device, "astro.night.pipeline", || {
            descriptor::fullscreen_pipeline(
                device, "astro.night.pipeline",
                Some(&pipeline_layout), &shader,
                "vs_night", "fs_night",
                descriptor::blended_color_target(format, wgpu::BlendState::ALPHA_BLENDING),
            )
        });
    let instances = crate::core::resource_tracker::StorageBufferUsage::COPY_DST.allocate(
        device,
        "astro.night.instances",
        (MAX_NIGHT_INSTANCES * std::mem::size_of::<NightInstance>()) as u64,
    )?;
    let (moon_pixels, moon_width, moon_height) = moon_texture_data()?;
    let moon_texture = device.tracked_sampled_upload(
        "astro.night.moon_albedo", [moon_width, moon_height], wgpu::TextureFormat::R8Unorm,
    )?;
    queue.write_image_2d(&moon_texture, moon_pixels, moon_width, moon_width, moon_height);
    let moon_view = moon_texture.default_view();
    let sampler = device.create_sampler(&descriptor::longitude_sampler("astro.night.moon_sampler"));
    let bind_group = device.bind_group(
        "astro.night.bg", &layout, &binding::buffer_texture_sampler(&instances, &moon_view, &sampler),
    );
    Ok(NightGpuResources {
        pipeline,
        instances,
        bind_group,
        moon_texture,
    })
}

pub fn render_test_frame(
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    backend: wgpu::Backend,
    observation: &super::observation::ObservationSnapshot,
    width: u32,
    height: u32,
) -> RenderResult<TrackedTexture> {
    reject_if!(width == 0 || height == 0 || width > 4_096 || height > 4_096 =>
        RenderError::render("night-sky dimensions must be within 1..=4096"));
    let camera_layout = device.bind_group_layout("astro.night.test.camera_bgl", &[gpu_layout::buffer_with_options(
        0,
        wgpu::ShaderStages::VERTEX,
        wgpu::BufferBindingType::Uniform,
        false,
        NonZeroU64::new(288),
    )]);
    let camera = fixed_camera(width, height);
    let camera_buffer =
        tracked_uniform_buffer(&device, "astro.night.test.camera", bytemuck::bytes_of(&camera))?;
    let camera_bind_group =
        device.bind_buffers("astro.night.test.camera_bg", &camera_layout, [(0, &camera_buffer)]);
    let night = create_resources(
        &device,
        &queue,
        &camera_layout,
        wgpu::TextureFormat::Rgba16Float,
    )?;
    let instances = super::night::instances(observation);
    queue.write_buffer(&night.instances, 0, bytemuck::cast_slice(&instances));
    let hdr_target = device.tracked_sampled_target(
        "astro.night.test.hdr_target", [width, height], wgpu::TextureFormat::Rgba16Float,
    )?;
    let target_view = hdr_target.default_view();
    let target = device.tracked_readback_target(
        "astro.night.test.sdr_target", [width, height], wgpu::TextureFormat::Rgba8Unorm,
    )?;
    let resolved_view = target.default_view();
    let mut timing = night_golden_uses_timestamp_queries(backend)
        .then(|| crate::core::gpu_timing::OneShotTiming::for_device(device.clone(), queue.clone()));
    crate::core::shader_registry::record_shader_use("astro.night.shader");
    let mut encoder = labeled_encoder(&device, "astro.night.test.encoder");
    let overlay_scope = timing
        .as_mut()
        .map(|timing| timing.begin(&mut encoder, "astro.night.overlay"));
    {
        let mut pass = encoder.color_pass("astro.night.test.pass", &[Some(gpu_color_attachment(
            &target_view,
            wgpu::LoadOp::Clear(crate::core::gpu_types::descriptor::rgb(0.004, 0.006, 0.018)),
        ))]);
        pass.set_pipeline(&night.pipeline);
        bind_groups!(pass; 0 => &night.bind_group, 1 => &camera_bind_group);
        pass.draw(0..6, 0..instances.len() as u32);
    }
    apply_if!(let Some(timing) = timing.as_mut() =>
        timing.end(&mut encoder, overlay_scope.flatten(), 1));
    let resolve_scope = timing
        .as_mut()
        .map(|timing| timing.begin(&mut encoder, "astro.night.resolve"));
    encode_sdr_resolve(&device, &mut encoder, &target_view, &resolved_view);
    if let Some(timing) = timing.as_mut() {
        timing.end(&mut encoder, resolve_scope.flatten(), 1);
        timing.resolve(&mut encoder);
    }
    queue.submit(Some(encoder.finish()));
    crate::core::gpu::wait_for_device_idle(&device);
    crate::core::certificate::record_model(
        "astro.twilight",
        "SIDERA civil-to-astronomical smoothstep; solar altitude -4 to -18 degrees; rendering visibility model",
    );
    crate::core::certificate::record_model(
        "astro.moonlight",
        "Krisciunas and Schaefer 1991 phase and extinction; 0.172 mag per airmass; 0.25 lux pre-extinction reference; live terrain term normalized by the modeled zenith full Moon after extinction (not applied to this sky-only golden)",
    );
    crate::core::certificate::record_model(
        "astro.star_photometry",
        "catalogue magnitude-to-irradiance ratio; resolution-invariant pixel-integrated tent splat in linear HDR; exposure 0.20; one Reinhard plus sRGB display resolve; no visibility floor",
    );
    crate::core::certificate::record_model(
        "astro.planet_display",
        "artistic fixed display intensities; no physical planetary photometry claim",
    );
    let timing_recorded = timing
        .take()
        .is_some_and(crate::core::gpu_timing::OneShotTiming::record_into_certificate);
    if !timing_recorded {
        if backend == wgpu::Backend::Metal {
            for label in ["astro.night.overlay", "astro.night.resolve"] {
                crate::core::degradation::record_degradation(
                    "timing_unavailable",
                    label,
                    "one-shot timestamp queries are disabled for the SIDERA golden path on Metal because synchronous query readback is unreliable; gpu_ms is reported as 0",
                );
            }
        }
        crate::core::certificate::record_pass("astro.night.overlay", 0.0, 1);
        crate::core::certificate::record_pass("astro.night.resolve", 0.0, 1);
    }
    Ok(target)
}

fn night_golden_uses_timestamp_queries(backend: wgpu::Backend) -> bool {
    backend != wgpu::Backend::Metal
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    view: [[f32; 4]; 4],
    projection: [[f32; 4]; 4],
    inverse_view: [[f32; 4]; 4],
    inverse_projection: [[f32; 4]; 4],
    eye: [f32; 4],
    viewport: [f32; 4],
}

fn fixed_camera(width: u32, height: u32) -> CameraUniform {
    let direction = super::night::horizontal_direction(180.0, 80.0).as_vec3();
    let view = glam::Mat4::look_at_rh(glam::Vec3::ZERO, direction, glam::Vec3::Y);
    let projection = glam::Mat4::perspective_rh(
        30_f32.to_radians(),
        width as f32 / height as f32,
        0.01,
        10.0,
    );
    CameraUniform {
        view: view.to_cols_array_2d(),
        projection: projection.to_cols_array_2d(),
        inverse_view: view.inverse().to_cols_array_2d(),
        inverse_projection: projection.inverse().to_cols_array_2d(),
        eye: [0.0; 4],
        viewport: [
            width as f32,
            height as f32,
            1.0 / width as f32,
            1.0 / height as f32,
        ],
    }
}

fn encode_sdr_resolve(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    hdr_view: &wgpu::TextureView,
    output_view: &wgpu::TextureView,
) {
    use crate::core::gpu_types::{descriptor, layout, color_attachment};
    let layout = device.bind_group_layout(
        "astro.night.resolve.bgl", &[layout::unfilterable_texture_2d(0, wgpu::ShaderStages::FRAGMENT)],
    );
    let shader = device.registered_shader("astro.night.resolve.shader", NIGHT_RESOLVE_SHADER);
    let pipeline_layout = device.pipeline_layout("astro.night.resolve.pl", &[&layout]);
    let pipeline = descriptor::fullscreen_pipeline(
        device, "astro.night.resolve.pipeline",
        Some(&pipeline_layout), &shader,
        "vs_resolve", "fs_resolve",
        wgpu::TextureFormat::Rgba8Unorm,
    );
    let bind_group = device.bind_group(
        "astro.night.resolve.bg", &layout, &[crate::core::gpu_types::binding::texture(0, hdr_view)],
    );
    crate::core::shader_registry::record_shader_use("astro.night.resolve.shader");
    let mut pass = encoder.color_pass("astro.night.resolve.pass", &[Some(color_attachment(
        output_view,
        wgpu::LoadOp::Clear(wgpu::Color::BLACK),
    ))]);
    draw_fullscreen(&mut pass, &pipeline, &bind_group);
}

const NIGHT_RESOLVE_SHADER: &str = r#"
@group(0) @binding(0) var hdr: texture_2d<f32>;

@vertex
fn vs_resolve(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vertex_index << 1u) & 2u);
    let y = f32(vertex_index & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

fn linear_to_srgb(linear: vec3<f32>) -> vec3<f32> {
    let low = linear * 12.92;
    let high = 1.055 * pow(linear, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(high, low, linear <= vec3<f32>(0.0031308));
}

@fragment
fn fs_resolve(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let dimensions = textureDimensions(hdr);
    let coordinate = clamp(vec2<i32>(position.xy), vec2<i32>(0), vec2<i32>(dimensions) - 1);
    let linear = max(textureLoad(hdr, coordinate, 0).rgb, vec3<f32>(0.0));
    let mapped = linear / (vec3<f32>(1.0) + linear);
    return vec4<f32>(linear_to_srgb(mapped), 1.0);
}
"#;

fn moon_texture_data() -> RenderResult<(&'static [u8], u32, u32)> {
    reject_if!(MOON_DATA.len() < 16 || &MOON_DATA[..8] != b"F3DMAP01" =>
        RenderError::render("invalid SIDERA Moon texture header"));
    let width = u32::from_le_bytes(
        MOON_DATA[8..12]
            .try_into().or_render_error("invalid SIDERA Moon texture width")?,
    );
    let height = u32::from_le_bytes(
        MOON_DATA[12..16]
            .try_into().or_render_error("invalid SIDERA Moon texture height")?,
    );
    let pixels = &MOON_DATA[16..];
    reject_if!(pixels.len() != width as usize * height as usize =>
        RenderError::render("invalid SIDERA Moon texture length"));
    Ok((pixels, width, height))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moon_texture_asset_is_exact() {
        let (pixels, width, height) = moon_texture_data().unwrap();
        assert_eq!((width, height, pixels.len()), (128, 64, 8_192));
        assert!(pixels.iter().copied().min().unwrap() < 130);
        assert!(pixels.iter().copied().max().unwrap() > 200);
    }

    #[test]
    fn metal_only_disables_one_shot_timing_for_the_night_golden() {
        assert!(!night_golden_uses_timestamp_queries(wgpu::Backend::Metal));
        assert!(night_golden_uses_timestamp_queries(wgpu::Backend::Vulkan));
        assert!(night_golden_uses_timestamp_queries(wgpu::Backend::Dx12));
    }
}
