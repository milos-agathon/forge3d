// src/viewer/init/sky_init.rs
// Sky pipeline initialization for the Viewer

use crate::{core::gpu_types::DeviceSetup as _, viewer::render_targets::{Target, TargetKind}};
use std::sync::Arc;
use wgpu::{BindGroupLayout, ComputePipeline, Device};

use crate::core::error::{RenderError, RenderResult};
use crate::core::resource_tracker::{tracked_updatable_uniform_buffer, TrackedBuffer, TrackedTexture};

use super::super::viewer_types::SkyUniforms;

/// Storage, sampling, and night-overlay format shared by every viewer sky path.
pub const SKY_OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Resources created during sky initialization
pub struct SkyResources {
    pub sky_bind_group_layout0: BindGroupLayout,
    pub sky_bind_group_layout1: BindGroupLayout,
    pub sky_pipeline: ComputePipeline,
    pub sky_params: TrackedBuffer,
    pub sky_camera: TrackedBuffer,
    pub sky: Target,
    pub sky_present_bind_group_layout: BindGroupLayout,
    pub sky_present_depth_pipeline: wgpu::RenderPipeline,
    pub sky_present_flat_pipeline: wgpu::RenderPipeline,
    pub sky_present_sampler: wgpu::Sampler,
    pub night_pipeline: wgpu::RenderPipeline,
    pub night_instances: TrackedBuffer,
    pub night_bind_group: wgpu::BindGroup,
    pub _night_moon_texture: TrackedTexture,
}

/// The one definition of the sky output texture.
///
/// `Viewer::resize_render_targets` recreates this texture, so init and resize
/// must build it from the same descriptor: the SIDERA night overlay draws into
/// `sky_output_view` as a colour attachment, and a resize that silently dropped
/// `RENDER_ATTACHMENT` would fail wgpu validation on the next frame.
pub fn sky_output_descriptor(width: u32, height: u32) -> wgpu::TextureDescriptor<'static> {
    use crate::core::gpu_types::texture_2d_descriptor;
    texture_2d_descriptor(
        "viewer.sky.output",
        width,
        height,
        SKY_OUTPUT_FORMAT,
        wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
    )
}

/// Create sky compute pipeline and resources
pub fn create_sky_resources(
    device: &Arc<Device>,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    target_format: wgpu::TextureFormat,
) -> RenderResult<SkyResources> {
    use crate::core::gpu_types::{descriptor, layout};
    // Sky BGL0: params (binding 0) + output texture (binding 1)
    let sky_bgl0 = device.bind_group_layout("viewer.sky.bgl0", &[
        layout::compute::uniform(0),
        layout::compute::write_only_texture_2d(1, SKY_OUTPUT_FORMAT),
    ]);

    // Sky BGL1: camera uniform (binding 0)
    let sky_bgl1 = device.bind_group_layout(
        "viewer.sky.bgl1", &[layout::uniform(0, wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::VERTEX)],
    );

    let sky_shader = device.registered_shader(
        "viewer.sky.shader", &crate::shader_sources::sky_module(),
    );

    let sky_pl = device.pipeline_layout("viewer.sky.pl", &[&sky_bgl0, &sky_bgl1]);

    let sky_pipeline = crate::core::shader_registry::try_create_compute_pipeline_for_entry(
        device,
        "viewer.sky.pipeline",
        Some(&sky_pl),
        &sky_shader,
        "cs_render_sky",
    )
    .map_err(|message| RenderError::render(format!("viewer.sky.pipeline: {message}")))?;

    let sky_params_data = SkyUniforms::new([0.3, 0.8, -0.5], 2.0, 0.3, 1.0, 5.0, 1.0, 0);
    let sky_params = device.tracked_updatable_uniform("viewer.sky.params", &sky_params_data)?;

    // The first 272 bytes match CameraUniforms in sky.wgsl; stars.wgsl reads
    // the trailing viewport vec4 to build a resolution-invariant point splat.
    let sky_camera_data: [f32; 72] = [0.0; 72]; // 288 bytes
    let sky_camera = tracked_updatable_uniform_buffer(
        device,
        "viewer.sky.camera",
        bytemuck::cast_slice(&sky_camera_data),
    )?;

    // Sky output texture
    let sky = TargetKind::Sky.create(device, width, height)?;
    let sky_present_bind_group_layout =
        device.bind_group_layout("viewer.sky.present.bgl", &layout::fragment_texture_sampler());
    let sky_present_sampler =
        device.linear_sampler("viewer.sky.present.sampler", wgpu::FilterMode::Nearest);
    let sky_present_shader = device.registered_shader("viewer.sky.present.shader", SKY_PRESENT_SHADER);
    let sky_present_layout = device.layout_for("viewer.sky.present.pl", &sky_present_bind_group_layout);
    let make_present_pipeline = |label: &'static str, depth_aware: bool| {
        crate::core::shader_registry::with_error_scope(device, label, || {
            crate::core::shader_registry::create_render_pipeline_scoped(
                device,
                &wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&sky_present_layout),
                    vertex: descriptor::vertex_stage(&sky_present_shader, "vs_present_sky", &[]),
                    fragment: Some(wgpu::FragmentState {
                        module: &sky_present_shader,
                        entry_point: "fs_present_sky",
                        targets: &[Some(wgpu::ColorTargetState::from(target_format))],
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: sky_present_depth_state(depth_aware),
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                },
            )
        })
    };
    let sky_present_depth_pipeline =
        make_present_pipeline("viewer.sky.present.depth_pipeline", true);
    let sky_present_flat_pipeline =
        make_present_pipeline("viewer.sky.present.flat_pipeline", false);
    let night =
        crate::astro::night_gpu::create_resources(device, queue, &sky_bgl1, SKY_OUTPUT_FORMAT)?;

    Ok(SkyResources {
        sky_bind_group_layout0: sky_bgl0,
        sky_bind_group_layout1: sky_bgl1,
        sky_pipeline,
        sky_params,
        sky_camera,
        sky,
        sky_present_bind_group_layout,
        sky_present_depth_pipeline,
        sky_present_flat_pipeline,
        sky_present_sampler,
        night_pipeline: night.pipeline,
        night_instances: night.instances,
        night_bind_group: night.bind_group,
        _night_moon_texture: night.moon_texture,
    })
}

const SKY_PRESENT_SHADER: &str = r#"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@group(0) @binding(0) var sky_texture: texture_2d<f32>;
@group(0) @binding(1) var sky_sampler: sampler;

@vertex
fn vs_present_sky(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let x = f32((vertex_index << 1u) & 2u);
    let y = f32(vertex_index & 2u);
    var output: VertexOutput;
    // Far-plane depth plus LessEqual means this pass fills only pixels whose
    // terrain depth stayed at the clear value of 1.0.
    output.position = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 1.0, 1.0);
    output.uv = vec2<f32>(x, 1.0 - y);
    return output;
}

@fragment
fn fs_present_sky(input: VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(sky_texture, sky_sampler, input.uv);
}
"#;

fn sky_present_depth_state(depth_aware: bool) -> Option<wgpu::DepthStencilState> {
    depth_aware.then_some(crate::core::gpu_types::descriptor::depth_test(
        wgpu::TextureFormat::Depth32Float, false, wgpu::CompareFunction::LessEqual,
    ))
}

#[cfg(test)]
mod tests {
    use super::{
        create_sky_resources, sky_output_descriptor, sky_present_depth_state, SKY_OUTPUT_FORMAT,
    };
    use std::sync::Arc;

    #[test]
    fn viewer_and_terrain_share_hdr_storage_format() {
        let shared = include_str!("../../shaders/sky.wgsl");
        assert_eq!(sky_output_descriptor(1, 1).format, SKY_OUTPUT_FORMAT);
        assert_eq!(
            shared
                .matches("texture_storage_2d<rgba16float, write>")
                .count(),
            1
        );
    }

    #[test]
    fn creates_sky_pipeline_when_adapter_available() {
        let instance = wgpu::Instance::default();
        let Some((_adapter, device, queue)) = crate::core::gpu::default_test_device(
            &instance,
            Some("No GPU adapter available, skipping viewer sky pipeline test"),
            Some("Could not request GPU device, skipping viewer sky pipeline test"),
        ) else {
            return;
        };

        let device = Arc::new(device);
        let resources =
            create_sky_resources(&device, &queue, 16, 16, wgpu::TextureFormat::Rgba8Unorm)
                .expect("sky resources");

        use crate::core::gpu_types::{
            binding, color_attachment, depth_attachment, draw_fullscreen, labeled_encoder,
            texture_2d_descriptor, DeviceSetup as _, RenderPassExt as _,
        };
        use crate::core::resource_tracker::tracked_create_texture;
        use wgpu::{Color, LoadOp, TextureFormat, TextureUsages};

        let source_view = &resources.sky.view;
        let layout = resources
            .sky_present_depth_pipeline
            .get_bind_group_layout(0);
        let sky_bind_group = device.bind_group(
            "viewer.sky.present.test.bg",
            &layout,
            &[
                binding::texture(0, source_view),
                binding::sampler(1, &resources.sky_present_sampler),
            ],
        );
        let dimensions = (1, 1);
        let format = TextureFormat::Rgba8Unorm;
        let target = tracked_create_texture(
            &device,
            &texture_2d_descriptor(
                "viewer.sky.present.test.target",
                dimensions.0,
                dimensions.1,
                format,
                TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            ),
        )
        .expect("tracked test target");
        let depth = tracked_create_texture(
            &device,
            &texture_2d_descriptor(
                "viewer.sky.present.test.depth",
                dimensions.0,
                dimensions.1,
                TextureFormat::Depth32Float,
                TextureUsages::RENDER_ATTACHMENT,
            ),
        )
        .expect("tracked test depth");
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let cases = [
            (
                "viewer.sky.present.test.encoder",
                "viewer.sky.present.test.clear_target",
                "viewer.sky.present.test.present",
                "read presented sky pixel",
                Some(Color::RED),
                1.0,
                [255, 0, 0, 255],
            ),
            (
                "viewer.sky.present.test.occluded.encoder",
                "viewer.sky.present.test.occluded.clear",
                "viewer.sky.present.test.occluded.present",
                "read terrain-covered pixel",
                None,
                0.5,
                [0, 0, 255, 255],
            ),
        ];
        for (encoder_label, clear_label, present_label, read_error, sky_color, depth, expected) in
            cases
        {
            let mut encoder = labeled_encoder(&device, encoder_label);
            if let Some(color) = sky_color {
                let _clear_sky = encoder.color_pass(
                    "viewer.sky.present.test.clear_sky",
                    &[Some(color_attachment(source_view, LoadOp::Clear(color)))],
                );
            }
            {
                let _clear_target = encoder.render_pass(
                    clear_label,
                    &[Some(color_attachment(
                        &target_view,
                        LoadOp::Clear(Color::BLUE),
                    ))],
                    Some(depth_attachment(&depth_view, LoadOp::Clear(depth))),
                );
            }
            {
                let mut pass = encoder.render_pass(
                    present_label,
                    &[Some(color_attachment(&target_view, LoadOp::Load))],
                    Some(depth_attachment(&depth_view, LoadOp::Load)),
                );
                draw_fullscreen(
                    &mut pass,
                    &resources.sky_present_depth_pipeline,
                    &sky_bind_group,
                );
            }
            queue.submit(Some(encoder.finish()));
            let pixels = crate::renderer::readback::read_texture_tight(
                &device, &queue, &target, dimensions, format,
            )
            .expect(read_error);
            assert_eq!(&pixels[..4], &expected);
        }
    }

    #[test]
    fn terrain_sky_presenter_uses_far_depth_without_writing_it() {
        let state = sky_present_depth_state(true).expect("depth-aware presenter");
        assert_eq!(state.format, wgpu::TextureFormat::Depth32Float);
        assert_eq!(state.depth_compare, wgpu::CompareFunction::LessEqual);
        assert!(!state.depth_write_enabled);
        assert!(sky_present_depth_state(false).is_none());
    }
}
