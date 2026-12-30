use crate::core::gpu_types::{DeviceSetup as _, layout as gpu_layout};
use super::TerrainPipeline;
use wgpu::*;

/// Create the terrain pipeline. Does **not** record commands or create bind groups.
pub fn create_terrain_pipeline(
    device: &Device,
    color_format: TextureFormat,
    normal_format: TextureFormat,
    sample_count: u32,
    depth_format: Option<TextureFormat>,
    height_filterable: bool,
    scene_effects: bool,
) -> TerrainPipeline {
    use crate::core::gpu_types::layout;
    // Detect descriptor indexing capabilities from current device
    let features = device.features();
    let limits = device.limits();
    let descriptor_indexing = features.contains(Features::TEXTURE_BINDING_ARRAY)
        && features
            .contains(Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
    let sample_count = sample_count.max(1);
    let max_palette_textures = select_value!(descriptor_indexing =>
        limits.max_texture_array_layers.min(64); otherwise 1);
    // ---- Bind group layouts -------------------------------------------------
    // group(0) — Globals UBO (@group(0) @binding(0) var<uniform> globals : Globals)
    let bgl_globals = device.bind_group_layout(
        "vf.Terrain.bgl.globals",
        &[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::VERTEX_FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None, // WGSL layout validated by naga
            },
            count: None,
        }],
    );

    // group(1) — height texture + sampler
    // Note: height_filterable is provided by caller — can be true either when
    // - device supports FLOAT32_FILTERABLE for R32F, or
    // - we're using a filterable fallback format (e.g., RG16Float)
    let bgl_height = device.bind_group_layout(
        "vf.Terrain.bgl.height",
        &[
            gpu_layout::float_texture_2d(0, ShaderStages::VERTEX_FRAGMENT, height_filterable),
            gpu_layout::sampler(
                1,
                ShaderStages::VERTEX_FRAGMENT,
                select_value!(height_filterable =>
                    SamplerBindingType::Filtering; otherwise SamplerBindingType::NonFiltering),
            ),
            gpu_layout::float_texture_2d(2, ShaderStages::VERTEX_FRAGMENT, height_filterable),
        ],
    );

    // Binding 1 remains part of the public tile layout. Terrain samples the slot at binding 2.
    let bgl_tile = layout::for_stage!(device, "vf.Terrain.bgl.tile", ShaderStages::VERTEX_FRAGMENT;
        0 => uniform,
        1 => buffer(BufferBindingType::Storage { read_only: true }),
        2 => uniform,
        3 => uniform,
    );

    // group(2) — LUT RGBA8UnormSrgb texture + sampler
    // Support texture arrays when descriptor indexing is available
    let bgl_lut = if descriptor_indexing {
        device.bind_group_layout(
            "vf.Terrain.bgl.lut.array",
            &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: Some(std::num::NonZeroU32::new(max_palette_textures).unwrap()),
                },
                layout::filtering_sampler(1, ShaderStages::FRAGMENT),
            ],
        )
    } else {
        device.bind_group_layout(
            "vf.Terrain.bgl.lut.single",
            &layout::fragment_texture_sampler(),
        )
    };

    let bgl_cloud_shadows = device.bind_group_layout(
        "vf.Terrain.bgl.cloud_shadows",
        &layout::fragment_texture_sampler(),
    );
    let bgl_reflection = device.bind_group_layout(
        "vf.Terrain.bgl.reflection",
        &[
            layout::uniform(0, ShaderStages::VERTEX_FRAGMENT),
            layout::filterable_texture_2d(1, ShaderStages::FRAGMENT),
            layout::filtering_sampler(2, ShaderStages::FRAGMENT),
            layout::depth_texture(3, ShaderStages::FRAGMENT, TextureViewDimension::D2),
        ],
    );

    // Respect device bind group limit (some devices only support 4)
    let max_groups = limits.max_bind_groups;
    let use_minimal_layout = !scene_effects || max_groups < 6;

    let mut bgls: Vec<&BindGroupLayout> = vec![&bgl_globals, &bgl_height, &bgl_lut];
    // Always put tile at group(3)
    bgls.push(&bgl_tile);
    if !use_minimal_layout {
        bgls.push(&bgl_cloud_shadows); // group(4)
        bgls.push(&bgl_reflection); // group(5)
    }

    let layout = device.pipeline_layout("vf.Terrain.pipelineLayout", &bgls);

    // ---- Shader module ------------------------------------------------------
    // Choose shader variant: minimal (<=4 bind groups) or full
    let shader_label = select_value!(use_minimal_layout =>
        "vf.Terrain.shader.minimal"; otherwise "vf.Terrain.shader.full");
    let source = if use_minimal_layout {
        concat!(
            include_str!("../../shaders/includes/terrain_heightfield.wgsl"),
            include_str!("../../shaders/terrain_minimal.wgsl"),
        )
    } else {
        concat!(
            include_str!("../../shaders/includes/terrain_heightfield.wgsl"),
            include_str!("../../shaders/terrain.wgsl"),
        )
    };
    let shader = device.registered_shader(shader_label, source);
    // ---- Vertex buffer layout ----------------------------------------------
    // Matches T3.1: location0 = position.xy (Float32x2), location1 = uv (Float32x2)
    const STRIDE: BufferAddress = 4 * 4; // 16 bytes
    let vertex_buffers = [VertexBufferLayout {
        array_stride: STRIDE,
        step_mode: VertexStepMode::Vertex,
        attributes: &vertex_attr_array![0 => Float32x2, 1 => Float32x2],
    }];

    // ---- Render pipeline ----------------------------------------------------
    let pipeline = crate::core::shader_registry::create_render_pipeline_scoped(
        device,
        &RenderPipelineDescriptor {
            label: Some("vf.Terrain.pipeline"),
            layout: Some(&layout),
            vertex: VertexState {
                module: &shader,
                entry_point: "vs_main", // must match T3.1
                buffers: &vertex_buffers,
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: "fs_main", // must match T3.2
                targets: &[
                    Some(ColorTargetState {
                        format: color_format, // Rgba8UnormSrgb recommended
                        blend: None, // straight alpha by default; no blending for opaque terrain
                        write_mask: ColorWrites::ALL,
                    }),
                    Some(ColorTargetState::from(normal_format)),
                ],
            }),
            primitive: PrimitiveState {
                cull_mode: Some(Face::Back),
                ..Default::default()
            },
            depth_stencil: depth_format.map(|format| crate::core::gpu_types::descriptor::depth_test(
                format, true, CompareFunction::LessEqual,
            )),
            multisample: MultisampleState {
                count: sample_count,
                ..Default::default()
            },
            multiview: None,
        },
    );

    TerrainPipeline {
        layout,
        pipeline,
        bgl_globals,
        bgl_height,
        bgl_lut,
        bgl_cloud_shadows, // B7: Add cloud shadows bind group layout
        bgl_reflection,    // B5: Planar reflection bind group layout
        bgl_tile,
        descriptor_indexing,
        max_palette_textures,
        sample_count,
        depth_format,
        normal_format,
        shader_label,
    }
}
