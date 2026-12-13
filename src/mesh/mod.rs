//! Mesh generation and processing utilities
//!
//! Provides utilities for generating and processing 3D mesh data including
//! TBN (Tangent, Bitangent, Normal) generation for normal mapping.

// Full tangent frame used by the mesh renderer and the offscreen BRDF sphere.
pub(crate) const TBN_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x3, // position
    1 => Float32x2, // UV
    2 => Float32x3, // normal
    3 => Float32x3, // tangent
    4 => Float32x3  // bitangent
];

/// Position and normal per vertex, with one column-major transform per instance.
#[cfg(all(feature = "enable-pbr", feature = "enable-tbn"))]
pub(crate) fn instanced_vertex_layouts(
    vertex_stride: wgpu::BufferAddress,
) -> [wgpu::VertexBufferLayout<'static>; 2] {
    const VERTEX: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];
    const TRANSFORM: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4
    ];
    repeat_calls! { array
        using [record wgpu::VertexBufferLayout; fields (array_stride, step_mode, attributes)];
        (vertex_stride, wgpu::VertexStepMode::Vertex, &VERTEX),
        (64, wgpu::VertexStepMode::Instance, &TRANSFORM),
    }
}

#[cfg(feature = "enable-tbn")]
pub mod tbn;

#[cfg(feature = "enable-tbn")]
pub mod vertex;

#[cfg(feature = "enable-tbn")]
pub use tbn::{
    generate_cube_tbn, generate_plane_tbn, generate_tbn, TbnData, TbnVertex as TbnMeshVertex,
};

#[cfg(feature = "enable-tbn")]
pub use vertex::{
    create_compact_tbn_vertices_from_mesh, create_tbn_vertices_from_mesh, CompactTbnVertex,
    TbnVertex,
};
