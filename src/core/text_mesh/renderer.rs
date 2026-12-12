use crate::core::gpu_types::DeviceSetup as _;
use super::types::{MeshUniforms, VertexPN};
use glam::Mat4;
use wgpu::{
    BindGroup, BindGroupLayout, Buffer, BufferUsages, Device, FragmentState, IndexFormat,
    PrimitiveState, Queue, RenderPass, RenderPipeline, RenderPipelineDescriptor, ShaderStages,
    TextureFormat, VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode,
};

use crate::core::error::RenderResult;
use crate::core::resource_tracker::{tracked_create_unmapped_buffer, tracked_empty_uniform_buffer, TrackedBuffer};

pub struct TextMeshRenderer {
    pipeline: RenderPipeline,
    pub uniforms: MeshUniforms,
    uniforms_buf: TrackedBuffer,
    pub bind_group_layout: BindGroupLayout,
    pub bind_group: BindGroup,
    vbuf: Option<TrackedBuffer>,
    ibuf: Option<TrackedBuffer>,
    index_count: u32,
}

impl TextMeshRenderer {
    pub fn new(
        device: &Device,
        color_format: TextureFormat,
        depth_format: Option<TextureFormat>,
    ) -> RenderResult<Self> {
        use crate::core::gpu_types::{descriptor, layout};
        let shader = device.registered_shader(
            "mesh_basic_shader", include_str!("../../shaders/mesh_basic.wgsl"),
        );

        let bind_group_layout = device.bind_group_layout(
            "text_mesh_bgl",
            &[
                // uniforms
                layout::uniform(0, ShaderStages::VERTEX | ShaderStages::FRAGMENT),
            ],
        );

        let pipeline_layout = device.pipeline_layout("text_mesh_pl", &[&bind_group_layout]);

        let vertex_layout = VertexBufferLayout {
            array_stride: std::mem::size_of::<VertexPN>() as u64,
            step_mode: VertexStepMode::Vertex,
            attributes: &repeat_calls! { array
                using [record VertexAttribute; fields (offset, shader_location, format)];
                (0, 0, VertexFormat::Float32x3),
                (12, 1, VertexFormat::Float32x3),
            },
        };

        let pipeline = crate::core::shader_registry::create_render_pipeline_scoped(
            device,
            &RenderPipelineDescriptor {
                label: Some("text_mesh_pipeline"),
                layout: Some(&pipeline_layout),
                vertex: descriptor::vertex_stage(&shader, "vs_main", &[vertex_layout]),
                primitive: PrimitiveState::default(),
                depth_stencil: depth_format.map(|df| descriptor::depth_test(
                    df, true, wgpu::CompareFunction::Less,
                )),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(FragmentState {
                    module: &shader,
                    entry_point: "fs_main",
                    targets: &[Some(descriptor::blended_color_target(
                        color_format,
                        wgpu::BlendState::ALPHA_BLENDING,
                    ))],
                }),
                multiview: None,
            },
        );

        let uniforms = MeshUniforms::default();
        let uniforms_buf =
            tracked_empty_uniform_buffer::<MeshUniforms>(device, "text_mesh_uniforms")?;
        let bind_group = device.bind_buffers("text_mesh_bg", &bind_group_layout, [(0, &uniforms_buf)]);

        Ok(Self {
            pipeline,
            uniforms,
            uniforms_buf,
            bind_group_layout,
            bind_group,
            vbuf: None,
            ibuf: None,
            index_count: 0,
        })
    }

    pub fn set_mesh(
        &mut self,
        device: &Device,
        queue: &Queue,
        vertices: &[VertexPN],
        indices: &[u32],
    ) -> RenderResult<()> {
        let vsize = (vertices.len() * std::mem::size_of::<VertexPN>()) as u64;
        let isize = (indices.len() * std::mem::size_of::<u32>()) as u64;
        repeat_calls! { bind [function tracked_create_unmapped_buffer; before (device) then (?)];
            vbuf => ("text_mesh_vbuf", vsize, BufferUsages::VERTEX | BufferUsages::COPY_DST),
            ibuf => ("text_mesh_ibuf", isize, BufferUsages::INDEX | BufferUsages::COPY_DST),
        };
        queue.write_buffer(&vbuf, 0, bytemuck::cast_slice(vertices));
        queue.write_buffer(&ibuf, 0, bytemuck::cast_slice(indices));
        self.vbuf = Some(vbuf);
        self.ibuf = Some(ibuf);
        self.index_count = indices.len() as u32;
        Ok(())
    }

    pub fn set_model(&mut self, model: Mat4) {
        self.uniforms.model = model.to_cols_array_2d();
    }
    pub fn set_view_proj(&mut self, view: Mat4, proj: Mat4) {
        self.uniforms.view = view.to_cols_array_2d();
        self.uniforms.proj = proj.to_cols_array_2d();
    }
    pub fn set_color(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.uniforms.color = [r, g, b, a];
    }
    pub fn set_light(&mut self, dir: [f32; 3], intensity: f32) {
        self.uniforms.light_dir_ws = [dir[0], dir[1], dir[2], intensity.max(0.0)];
    }
    pub fn set_light_dir(&mut self, dir: [f32; 3]) {
        self.set_light(dir, 1.0);
    }
    pub fn set_material(&mut self, metallic: f32, roughness: f32) {
        self.uniforms.mr = [metallic.clamp(0.0, 1.0), roughness.clamp(0.04, 1.0)];
    }
    pub fn upload_uniforms(&self, queue: &Queue) {
        queue.write_buffer(&self.uniforms_buf, 0, bytemuck::bytes_of(&self.uniforms));
    }

    pub fn render<'a>(&'a self, pass: &mut RenderPass<'a>) {
        return_if!(self.index_count == 0);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        apply_if! {
            let Some(ref v) = self.vbuf => pass.set_vertex_buffer(0, v.slice(..)),
            let Some(ref i) = self.ibuf => pass.set_index_buffer(i.slice(..), IndexFormat::Uint32),
        }
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }

    pub fn draw_instance_with_light<'rp>(
        &'rp self,
        pass: &mut RenderPass<'rp>,
        queue: &Queue,
        model: Mat4,
        color: [f32; 4],
        light_dir: [f32; 3],
        light_intensity: f32,
        metallic: f32,
        roughness: f32,
        vbuf: &'rp Buffer,
        ibuf: &'rp Buffer,
        index_count: u32,
    ) {
        // Stage uniforms without mutating self.uniforms to avoid &mut self borrows
        let mut u = self.uniforms;
        u.model = model.to_cols_array_2d();
        u.color = color;
        u.light_dir_ws = crate::util::with_w(light_dir, light_intensity.max(0.0));
        u.mr = [metallic.clamp(0.0, 1.0), roughness.clamp(0.04, 1.0)];
        queue.write_buffer(&self.uniforms_buf, 0, bytemuck::bytes_of(&u));
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, vbuf.slice(..));
        pass.set_index_buffer(ibuf.slice(..), IndexFormat::Uint32);
        pass.draw_indexed(0..index_count, 0, 0..1);
    }
}
