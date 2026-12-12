//! Normal mapping pipeline implementation
//!
//! Provides GPU pipeline for rendering meshes with tangent-space normal mapping
//! support using the TBN vertex attributes from the mesh module.

use crate::core::{gpu_types::{QueueUpload as _, DeviceSetup as _, binding}, error::RenderResult};
use crate::core::resource_tracker::{tracked_empty_uniform_buffer, TrackedBuffer, TrackedTexture};
use crate::mesh::TbnVertex;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use wgpu::{
    BindGroup, BindGroupLayout, BindingResource, BufferAddress, BufferBinding, Device, Queue,
    RenderPass, RenderPipeline, Texture, TextureFormat,
};

settings_with_defaults! {
    /// Uniforms for normal mapping pipeline
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    pub struct NormalMappingUniforms {
        pub model_matrix: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d(),
        pub view_matrix: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d(),
        pub projection_matrix: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d(),
        pub normal_matrix: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d(), // Expanded to 4x4 for alignment
        // Default downward light
        pub light_direction: [f32; 4] = [0.0, -1.0, 0.0, 1.0],    // w component for strength
        pub normal_strength: f32 = 1.0,
        pub _padding: [f32; 3] = [0.0; 3],
    }
}

/// Normal mapping render pipeline
pub struct NormalMappingPipeline {
    pipeline: RenderPipeline,
    uniforms_bind_group_layout: BindGroupLayout,
    texture_bind_group_layout: BindGroupLayout,
    uniforms_buffer: TrackedBuffer,
    vertex_buffer: Option<TrackedBuffer>,
    index_buffer: Option<TrackedBuffer>,
    index_count: u32,
}

impl NormalMappingPipeline {
    /// Create a new normal mapping pipeline
    pub fn new(device: &Device, surface_format: TextureFormat) -> RenderResult<Self> {
        use crate::core::gpu_types::{descriptor, layout};
        // Create shader module
        let shader = device.registered_shader(
            "normal_mapping_shader", include_str!("../shaders/normal_mapping_vertex.wgsl"),
        );

        // Create bind group layouts
        let uniforms_bind_group_layout = device.bind_group_layout(
            "normal_mapping_uniforms_layout",
            &[layout::uniform(
                0,
                wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            )],
        );

        let texture_bind_group_layout = device.bind_group_layout(
            "normal_mapping_texture_layout",
            &[
                // Normal map texture
                layout::filterable_texture_2d(0, wgpu::ShaderStages::FRAGMENT),
                // Normal map sampler
                layout::filtering_sampler(1, wgpu::ShaderStages::FRAGMENT),
            ],
        );

        // Create pipeline layout
        let pipeline_layout = device.pipeline_layout(
            "normal_mapping_pipeline_layout", &[&uniforms_bind_group_layout, &texture_bind_group_layout],
        );

        // Create render pipeline
        let pipeline = crate::core::shader_registry::create_render_pipeline_scoped(
            device,
            &descriptor::mesh_color_pipeline(
                "normal_mapping_pipeline",
                &pipeline_layout,
                descriptor::vertex_stage(&shader, "vs_main", &[TbnVertex::buffer_layout()]),
                descriptor::fragment_stage(
                    &shader,
                    "fs_main",
                    &[Some(descriptor::blended_color_target(
                        surface_format,
                        wgpu::BlendState::REPLACE,
                    ))],
                ),
                true,
                wgpu::CompareFunction::Less,
            ),
        );

        // Create uniforms buffer
        let uniforms_buffer = tracked_empty_uniform_buffer::<NormalMappingUniforms>(
            device,
            "normal_mapping_uniforms",
        )?;

        Ok(Self {
            pipeline,
            uniforms_bind_group_layout,
            texture_bind_group_layout,
            uniforms_buffer,
            vertex_buffer: None,
            index_buffer: None,
            index_count: 0,
        })
    }

    /// Upload mesh data to GPU buffers
    pub fn upload_mesh(
        &mut self,
        device: &Device,
        vertices: &[TbnVertex],
        indices: &[u32],
    ) -> RenderResult<()> {
        // Create vertex buffer
        let vertex_buffer = device.tracked_vertex_upload(
            "normal_mapping_vertices",
            (vertices.len() * std::mem::size_of::<TbnVertex>()) as BufferAddress,
        )?;

        // Create index buffer
        let index_buffer = device.tracked_index_upload(
            "normal_mapping_indices", (indices.len() * std::mem::size_of::<u32>()) as BufferAddress,
        )?;

        self.vertex_buffer = Some(vertex_buffer);
        self.index_buffer = Some(index_buffer);
        self.index_count = indices.len() as u32;
        Ok(())
    }

    /// Update uniform data
    pub fn update_uniforms(&self, queue: &Queue, uniforms: &NormalMappingUniforms) {
        queue.write_buffer(&self.uniforms_buffer, 0, bytemuck::cast_slice(&[*uniforms]));
    }

    /// Create uniforms bind group
    pub fn create_uniforms_bind_group(&self, device: &Device) -> BindGroup {
        device.bind_group(
            "normal_mapping_uniforms_bind_group",
            &self.uniforms_bind_group_layout,
            &[binding::resource(
                0,
                BindingResource::Buffer(BufferBinding {
                    buffer: &self.uniforms_buffer,
                    offset: 0,
                    size: None,
                }),
            )],
        )
    }

    /// Create texture bind group for normal map
    pub fn create_texture_bind_group(
        &self,
        device: &Device,
        normal_texture: &Texture,
        sampler: &wgpu::Sampler,
    ) -> BindGroup {
        let texture_view = normal_texture.create_view(&wgpu::TextureViewDescriptor::default());

        device.bind_group(
            "normal_mapping_texture_bind_group",
            &self.texture_bind_group_layout,
            &binding::texture_sampler(&texture_view, sampler),
        )
    }

    /// Render with the normal mapping pipeline
    pub fn render<'a>(
        &'a self,
        render_pass: &mut RenderPass<'a>,
        uniforms_bind_group: &'a BindGroup,
        texture_bind_group: &'a BindGroup,
    ) {
        if let (Some(vertex_buffer), Some(index_buffer)) = (&self.vertex_buffer, &self.index_buffer)
        {
            render_pass.set_pipeline(&self.pipeline);
            bind_groups!(render_pass; 0 => uniforms_bind_group, 1 => texture_bind_group);
            render_pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            render_pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..self.index_count, 0, 0..1);
        }
    }
}

/// Helper to compute normal matrix from model matrix
pub fn compute_normal_matrix(model_matrix: Mat4) -> Mat4 {
    // Extract upper-left 3x3 and compute inverse-transpose
    // For simplicity, we'll use the full 4x4 inverse-transpose
    // In production, this should be optimized to 3x3 operations

    // Check if matrix is invertible by testing determinant
    if model_matrix.determinant().abs() < 1e-8 {
        Mat4::IDENTITY // Fallback for non-invertible matrices
    } else {
        model_matrix.inverse().transpose()
    }
}

/// Create a simple checkerboard normal map texture for testing
pub fn create_checkerboard_normal_texture(
    device: &Device,
    queue: &Queue,
    size: u32,
) -> RenderResult<TrackedTexture> {
    let texture = device.tracked_sampled_upload(
        "checkerboard_normal_texture", [size, size], wgpu::TextureFormat::Rgba8Unorm,
    )?;

    // Generate checkerboard normal map data
    let mut data = Vec::with_capacity((size * size * 4) as usize);
    for (y, x) in crate::util::grid_indices(0..size, 0..size) {
        let checker = ((x / 8) + (y / 8)) % 2;
        if checker == 0 {
            // Flat normal (pointing up in tangent space)
            data.extend_from_slice(&[128u8, 128u8, 255u8, 255u8]); // (0,0,1) in [0,255]
        } else {
            // Perturbed normal (slightly tilted)
            data.extend_from_slice(&[148u8, 148u8, 235u8, 255u8]); // Slightly off-normal
        }
    }

    // Upload texture data
    queue.write_image_2d(&texture, &data, size * 4, size, size);

    Ok(texture)
}
