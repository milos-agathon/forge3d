use super::*;
use crate::core::error::RenderResult;
use crate::core::resource_tracker::{tracked_create_buffer_from_bytes, TrackedBuffer};
use wgpu::BufferUsages;

impl CloudRenderer {
    pub fn create_cloud_quad_geometry(
        device: &Device,
    ) -> RenderResult<(TrackedBuffer, TrackedBuffer, u32)> {
        let vertices: &[f32] = &[
            -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0,
            1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
        ];
        let indices: &[u16] = &[0, 1, 2, 2, 3, 0];

        repeat_calls! { bind [function tracked_create_buffer_from_bytes; before (device) then (?)];
            vertex_buffer => (
                "cloud_vertex_buffer",
                bytemuck::cast_slice(vertices),
                BufferUsages::VERTEX | BufferUsages::COPY_DST,
            ),
            index_buffer => (
                "cloud_index_buffer",
                bytemuck::cast_slice(indices),
                BufferUsages::INDEX | BufferUsages::COPY_DST,
            ),
        };

        Ok((vertex_buffer, index_buffer, indices.len() as u32))
    }
}
