use crate::core::gpu_types::{QueueUpload as _, DeviceSetup as _, layout as gpu_layout};
use crate::core::gpu_types::layout::compute::{
    unfilterable_texture_2d as sampled_texture_layout_entry,
    uniform as uniform_buffer_layout_entry,
    write_only_texture_2d as storage_texture_layout_entry,
};
use crate::core::error::RenderResult;
use wgpu::{BindGroupLayoutEntry, Device, Queue, SamplerBindingType};

struct SsaoLayouts {
    ssao_bind_group_layout: wgpu::BindGroupLayout,
    composite_bind_group_layout: wgpu::BindGroupLayout,
}
struct SsaoPipelines {
    ssao_pipeline: wgpu::ComputePipeline,
    composite_pipeline: wgpu::ComputePipeline,
}
struct SsaoBuffers {
    settings_buffer: TrackedBuffer,
    view_buffer: TrackedBuffer,
}
struct SsaoNoiseResources {
    texture: TrackedTexture,
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}
struct SsaoDepthResources {
    texture: TrackedTexture,
    view: wgpu::TextureView,
}

fn create_ssao_shader(device: &wgpu::Device) -> wgpu::ShaderModule {
    device.registered_shader("ssao-compute", include_str!("../../shaders/ssao.wgsl"))
}

fn create_ssao_layouts(device: &wgpu::Device) -> SsaoLayouts {
    repeat_calls! { bind [method device => bind_group_layout];
        ssao_bind_group_layout => (
            "ssao_bind_group_layout",
            &[
                sampled_texture_layout_entry(0),
                sampled_texture_layout_entry(1),
                sampled_texture_layout_entry(2),
                sampled_texture_layout_entry(3),
                sampler_layout_entry(4, wgpu::SamplerBindingType::NonFiltering),
                storage_texture_layout_entry(5, wgpu::TextureFormat::R32Float),
                uniform_buffer_layout_entry(6),
                uniform_buffer_layout_entry(7),
            ],
        ),
        composite_bind_group_layout => (
            "ssao_composite_bind_group_layout",
            &[
                sampled_texture_layout_entry(0),
                storage_texture_layout_entry(1, wgpu::TextureFormat::Rgba8Unorm),
                sampled_texture_layout_entry(2),
                uniform_buffer_layout_entry(3),
            ],
        ),
    };

    SsaoLayouts {
        ssao_bind_group_layout,
        composite_bind_group_layout,
    }
}

fn create_ssao_pipelines(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layouts: &SsaoLayouts) -> SsaoPipelines {
    let ssao_pipeline =
        crate::core::shader_registry::with_error_scope(device, "ssao-pipeline", || {
            crate::core::shader_registry::create_compute_pipeline_scoped(device, &wgpu::ComputePipelineDescriptor {
                label: Some("ssao-pipeline"),
                layout: Some(
                    &device.pipeline_layout("ssao-pipeline-layout", &[&layouts.ssao_bind_group_layout]),
                ),
                module: shader,
                entry_point: "cs_ssao",
            })
        });


    let composite_pipeline =
        crate::core::shader_registry::with_error_scope(device, "ssao-composite-pipeline", || {
            crate::core::shader_registry::create_compute_pipeline_scoped(device, &wgpu::ComputePipelineDescriptor {
                label: Some("ssao-composite-pipeline"),
                layout: Some(
                    &device.pipeline_layout(
                        "ssao-composite-pipeline-layout", &[&layouts.composite_bind_group_layout],
                    ),
                ),
                module: shader,
                entry_point: "cs_ssao_composite",
            })
        });

    SsaoPipelines {
        ssao_pipeline,
        composite_pipeline,
    }
}

fn create_ssao_buffers(device: &wgpu::Device) -> Result<SsaoBuffers, RenderError> {
    let settings_buffer = crate::core::resource_tracker::tracked_empty_uniform_buffer::<SsaoSettingsUniform>(
        device, "ssao-settings",
    )?;
    let view_buffer = device.tracked_uniform_upload("ssao-view-params", 256)?;

    Ok(SsaoBuffers {
        settings_buffer,
        view_buffer,
    })
}

fn create_ssao_noise_resources(device: &Device, queue: &Queue) -> RenderResult<SsaoNoiseResources> {
    let noise_size = 4u32;
    let mut noise_data = vec![0u8; (noise_size * noise_size * 4) as usize];
    for (i, chunk) in noise_data.chunks_mut(4).enumerate() {
        let angle = (i as f32 * 2.0 * std::f32::consts::PI) / 16.0;
        chunk[0] = ((angle.cos() * 0.5 + 0.5) * 255.0) as u8;
        chunk[1] = ((angle.sin() * 0.5 + 0.5) * 255.0) as u8;
        chunk[2] = 0;
        chunk[3] = 255;
    }
    let texture = device.tracked_sampled_upload(
        "ssao-noise", [noise_size, noise_size], wgpu::TextureFormat::Rgba8Unorm,
    )?;
    queue.write_image_2d(&texture, &noise_data, noise_size * 4, noise_size, noise_size);
    let view = texture.default_view();
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("ssao-noise-sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        ..Default::default()
    });

    Ok(SsaoNoiseResources {
        texture,
        view,
        sampler,
    })
}

fn create_ssao_depth_resources(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> Result<SsaoDepthResources, RenderError> {
    let texture =
        device.tracked_sampled_upload("ssao-depth", [width, height], wgpu::TextureFormat::R32Float)?;
    let view = texture.default_view();
    Ok(SsaoDepthResources { texture, view })
}

fn sampler_layout_entry(binding: u32, sampler_type: SamplerBindingType) -> BindGroupLayoutEntry {
    gpu_layout::sampler(binding, wgpu::ShaderStages::COMPUTE, sampler_type)
}
