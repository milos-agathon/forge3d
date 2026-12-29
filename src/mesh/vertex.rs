//! Extended vertex structures with TBN attributes
//!
//! Provides vertex layouts that include tangent and bitangent data for normal mapping

use bytemuck::{Pod, Zeroable};

struct_with_constructor! {
    /// Vertex with full TBN (Tangent, Bitangent, Normal) attributes for PBR rendering
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Zeroable, Pod)]
    pub struct TbnVertex {
        /// World space position [x, y, z]
        pub position: [f32; 3],
        /// Texture coordinates [u, v]
        pub uv: [f32; 2],
        /// Surface normal [x, y, z]
        pub normal: [f32; 3],
        /// Tangent vector [x, y, z]
        pub tangent: [f32; 3],
        /// Bitangent vector [x, y, z]
        pub bitangent: [f32; 3],
    }
    pub fn new;
}

impl TbnVertex {
    /// Get the vertex buffer layout for wgpu
    pub fn buffer_layout() -> wgpu::VertexBufferLayout<'static> {
        crate::core::gpu_types::descriptor::vertex_layout::<TbnVertex>(
            &crate::mesh::TBN_VERTEX_ATTRIBUTES,
        )
    }
}

/// Compact vertex with handedness-encoded tangent for memory efficiency
#[repr(C)]
#[derive(Clone, Copy, Debug, Zeroable, Pod)]
pub struct CompactTbnVertex {
    /// World space position [x, y, z]
    pub position: [f32; 3],
    /// Texture coordinates [u, v]
    pub uv: [f32; 2],
    /// Surface normal [x, y, z]
    pub normal: [f32; 3],
    /// Tangent vector with handedness [x, y, z, handedness]
    pub tangent: [f32; 4],
}

impl CompactTbnVertex {
    pub fn new(
        position: [f32; 3],
        uv: [f32; 2],
        normal: [f32; 3],
        tangent: [f32; 3],
        handedness: f32,
    ) -> Self {
        Self {
            position,
            uv,
            normal,
            tangent: [tangent[0], tangent[1], tangent[2], handedness],
        }
    }

    /// Get the vertex buffer layout for wgpu
    pub fn buffer_layout() -> wgpu::VertexBufferLayout<'static> {
        const ATTRIBUTES: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
            0 => Float32x3, // position
            1 => Float32x2, // UV
            2 => Float32x3, // normal
            3 => Float32x4  // tangent and handedness
        ];
        crate::core::gpu_types::descriptor::vertex_layout::<CompactTbnVertex>(&ATTRIBUTES)
    }
}

/// Convert TBN mesh data to GPU vertex buffers
pub fn create_tbn_vertices_from_mesh(
    vertices: &[crate::mesh::tbn::TbnVertex],
    tbn_data: &[crate::mesh::tbn::TbnData],
) -> Vec<TbnVertex> {
    assert_eq!(vertices.len(), tbn_data.len());

    crate::util::map_collect(vertices.iter().zip(tbn_data.iter()), |(vertex, tbn)| {
        TbnVertex::new(
            vertex.position.to_array(),
            vertex.uv.to_array(),
            tbn.normal.to_array(),
            tbn.tangent.to_array(),
            tbn.bitangent.to_array(),
        )
    })
}

/// Convert TBN mesh data to compact GPU vertex buffers
pub fn create_compact_tbn_vertices_from_mesh(
    vertices: &[crate::mesh::tbn::TbnVertex],
    tbn_data: &[crate::mesh::tbn::TbnData],
) -> Vec<CompactTbnVertex> {
    assert_eq!(vertices.len(), tbn_data.len());

    crate::util::map_collect(vertices.iter().zip(tbn_data.iter()), |(vertex, tbn)| {
        CompactTbnVertex::new(
            vertex.position.to_array(),
            vertex.uv.to_array(),
            tbn.normal.to_array(),
            tbn.tangent.to_array(),
            tbn.handedness,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tbn_vertex_layout() {
        use wgpu::VertexFormat::Float32x3;
        let layout = TbnVertex::buffer_layout();
        assert_eq!(layout.array_stride, 56);
        assert_eq!(layout.step_mode, wgpu::VertexStepMode::Vertex);
        let attributes: Vec<_> = layout
            .attributes
            .iter()
            .map(|attribute| (attribute.shader_location, attribute.offset, attribute.format))
            .collect();
        assert_eq!(
            attributes,
            [
                (0, 0, Float32x3),
                (1, 12, wgpu::VertexFormat::Float32x2),
                (2, 20, Float32x3),
                (3, 32, Float32x3),
                (4, 44, Float32x3),
            ]
        );
    }

    #[test]
    fn test_compact_tbn_vertex_layout() {
        use wgpu::VertexFormat::Float32x3;
        let layout = CompactTbnVertex::buffer_layout();
        assert_eq!(layout.array_stride, 48);
        assert_eq!(layout.step_mode, wgpu::VertexStepMode::Vertex);
        let attributes: Vec<_> = layout
            .attributes
            .iter()
            .map(|attribute| (attribute.shader_location, attribute.offset, attribute.format))
            .collect();
        assert_eq!(
            attributes,
            [
                (0, 0, Float32x3),
                (1, 12, wgpu::VertexFormat::Float32x2),
                (2, 20, Float32x3),
                (3, 32, wgpu::VertexFormat::Float32x4),
            ]
        );
    }
}
