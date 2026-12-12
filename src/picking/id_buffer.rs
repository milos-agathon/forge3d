// src/picking/id_buffer.rs
// ID buffer rendering pass for feature picking
// Renders feature IDs to an R32Uint texture for GPU-based picking

use crate::core::{gpu_types::{DeviceSetup as _, RenderPassExt as _}, error::RenderResult};
use crate::core::resource_tracker::{TrackedBuffer, TrackedTexture};
use wgpu::{
    BindGroup, BindGroupLayout, CommandEncoder, Device, RenderPass, RenderPipeline, TextureView,
};

/// Vertex format for ID buffer rendering
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct IdVertex {
    pub position: [f32; 3],
    pub feature_id: u32,
}

impl IdVertex {
    pub fn new(x: f32, y: f32, z: f32, feature_id: u32) -> Self {
        Self {
            position: [x, y, z],
            feature_id,
        }
    }

    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<IdVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &repeat_calls! { array
                using [record wgpu::VertexAttribute; fields (offset, shader_location, format)];
                (0, 0, wgpu::VertexFormat::Float32x3),
                (12, 1, wgpu::VertexFormat::Uint32),
            },
        }
    }
}

/// ID buffer uniforms
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct IdBufferUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub depth_bias: f32,
    pub _pad: [f32; 3],
}

pub(super) enum IdPassKind {
    Full,
    Tile,
}

struct IdPassLabels {
    texture: &'static str,
    depth: &'static str,
    shader: &'static str,
    bind_group_layout: &'static str,
    uniform_buffer: &'static str,
    bind_group: &'static str,
    pipeline_layout: &'static str,
    pipeline: &'static str,
}

macro_rules! id_pass_labels {
    ($prefix:literal, $uniform_buffer:literal) => {
        IdPassLabels {
            texture: concat!($prefix, "_texture"),
            depth: concat!($prefix, "_depth"),
            shader: concat!($prefix, "_shader"),
            bind_group_layout: concat!($prefix, "_bind_group_layout"),
            uniform_buffer: $uniform_buffer,
            bind_group: concat!($prefix, "_bind_group"),
            pipeline_layout: concat!($prefix, "_pipeline_layout"),
            pipeline: concat!($prefix, "_pipeline"),
        }
    };
}

pub(super) struct IdPassResources {
    pub(super) id_texture: TrackedTexture,
    pub(super) id_view: TextureView,
    _depth_texture: TrackedTexture,
    pub(super) depth_view: TextureView,
    pub(super) pipeline: RenderPipeline,
    _bind_group_layout: BindGroupLayout,
    pub(super) uniform_buffer: TrackedBuffer,
    pub(super) bind_group: BindGroup,
}

impl IdPassResources {
    pub(super) fn new(
        device: &Device,
        width: u32,
        height: u32,
        kind: IdPassKind,
        source: &str,
        uniform_size: u64,
    ) -> RenderResult<Self> {
        use crate::core::gpu_types::{descriptor, layout};
        use crate::core::shader_registry::{
            create_labeled_shader_module, create_render_pipeline_scoped,
        };

        let (labels, vertex_entry, fragment_entry) = match kind {
            IdPassKind::Full => (
                id_pass_labels!("id_buffer", "id_buffer_uniforms"),
                "vs_id",
                "fs_id",
            ),
            IdPassKind::Tile => (
                id_pass_labels!("tile_id", "tile_id_uniform_buffer"),
                "vs_main",
                "fs_main",
            ),
        };
        let id_texture = device.tracked_readback_target(
            labels.texture, [width, height], wgpu::TextureFormat::R32Uint,
        )?;
        let id_view = id_texture.default_view();

        let depth_texture = device.tracked_attachment(
            labels.depth, [width, height], wgpu::TextureFormat::Depth32Float,
        )?;
        let depth_view = depth_texture.default_view();

        let create_shader = || create_labeled_shader_module(device, labels.shader, source);
        let early_shader = matches!(kind, IdPassKind::Tile).then(create_shader);
        let bind_group_layout = device.bind_group_layout(
            labels.bind_group_layout, &[layout::uniform(0, wgpu::ShaderStages::VERTEX)],
        );
        let uniform_buffer = device.tracked_uniform_upload(labels.uniform_buffer, uniform_size)?;
        let bind_group =
            device.bind_buffers(labels.bind_group, &bind_group_layout, [(0, &uniform_buffer)]);
        let shader = early_shader.unwrap_or_else(create_shader);

        let pipeline_layout = device.pipeline_layout(labels.pipeline_layout, &[&bind_group_layout]);
        let pipeline = create_render_pipeline_scoped(
            device,
            &wgpu::RenderPipelineDescriptor {
                label: Some(labels.pipeline),
                layout: Some(&pipeline_layout),
                vertex: descriptor::vertex_stage(&shader, vertex_entry, &[IdVertex::desc()]),
                fragment: Some(descriptor::fragment_stage(
                    &shader,
                    fragment_entry,
                    &[Some(wgpu::TextureFormat::R32Uint.into())],
                )),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(descriptor::depth_test(
                    wgpu::TextureFormat::Depth32Float, true, wgpu::CompareFunction::Less,
                )),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
            },
        );

        Ok(Self {
            id_texture,
            id_view,
            _depth_texture: depth_texture,
            depth_view,
            pipeline,
            _bind_group_layout: bind_group_layout,
            uniform_buffer,
            bind_group,
        })
    }

    pub(super) fn begin_pass<'a>(
        &'a self,
        encoder: &'a mut wgpu::CommandEncoder,
        label: &str,
        depth_store: wgpu::StoreOp,
    ) -> wgpu::RenderPass<'a> {
        use crate::core::gpu_types::color_attachment;

        encoder.render_pass(
            label,
            &[Some(color_attachment(
                &self.id_view,
                wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            ))],
            Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: depth_store,
                }),
                stencil_ops: None,
            }),
        )
    }
}

/// ID buffer render pass resources
pub struct IdBufferPass {
    resources: IdPassResources,
    width: u32,
    height: u32,
}

impl IdBufferPass {
    /// Create a new ID buffer pass
    pub fn new(device: &Device, width: u32, height: u32) -> RenderResult<Self> {
        Ok(Self {
            resources: IdPassResources::new(
                device,
                width,
                height,
                IdPassKind::Full,
                ID_BUFFER_SHADER,
                std::mem::size_of::<IdBufferUniforms>() as u64,
            )?,
            width,
            height,
        })
    }

    field_getters! {
        /// Get the ID texture
        pub fn id_texture(&self) -> &wgpu::Texture = &resources.id_texture;

        /// Get the ID texture view
        pub fn id_view(&self) -> &TextureView = &resources.id_view;

        /// Get the depth texture view
        pub fn depth_view(&self) -> &TextureView = &resources.depth_view;

        /// Get the render pipeline
        pub fn pipeline(&self) -> &RenderPipeline = &resources.pipeline;

        /// Get the bind group
        pub fn bind_group(&self) -> &BindGroup = &resources.bind_group;

        /// Get the uniform buffer
        pub fn uniform_buffer(&self) -> &wgpu::Buffer = &resources.uniform_buffer;
    }

    /// Get dimensions
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Update uniforms
    pub fn update_uniforms(&self, queue: &wgpu::Queue, view_proj: [[f32; 4]; 4], depth_bias: f32) {
        let uniforms = IdBufferUniforms {
            view_proj,
            depth_bias,
            _pad: [0.0; 3],
        };
        queue.write_buffer(&self.resources.uniform_buffer, 0, bytemuck::cast_slice(&[uniforms]));
    }

    /// Begin render pass and return the render pass
    pub fn begin_render_pass<'a>(&'a self, encoder: &'a mut CommandEncoder) -> RenderPass<'a> {
        self.resources
            .begin_pass(encoder, "id_buffer_render_pass", wgpu::StoreOp::Store)
    }
}

/// WGSL shader for ID buffer rendering
const ID_BUFFER_SHADER: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    depth_bias: f32,
    _pad: vec3<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) feature_id: u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) @interpolate(flat) feature_id: u32,
};

@vertex
fn vs_id(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    var pos = in.position;
    pos.y += u.depth_bias;
    out.clip_position = u.view_proj * vec4<f32>(pos, 1.0);
    out.feature_id = in.feature_id;
    return out;
}

@fragment
fn fs_id(in: VertexOutput) -> @location(0) u32 {
    return in.feature_id;
}
"#;
