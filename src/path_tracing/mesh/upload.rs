use super::types::{BlasDesc, GpuVertex, MeshAtlas};
use crate::{accel::cpu_bvh::{BvhCPU, BvhNode, MeshCPU}, core::resource_tracker::StorageBufferUsage};
use wgpu::Device;

/// BVH node padded to the WGSL `BvhNode` layout consumed by the wavefront
/// kernels (pt_intersect/pt_shadow): vec3 members force a 16-byte struct
/// alignment there, so the array stride is 48 bytes — not the 40 bytes of the
/// packed CPU `BvhNode`. Field offsets: aabb_min@0, left@12, aabb_max@16,
/// right@28, flags@32.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuBvhNode48 {
    aabb_min: [f32; 3],
    left: u32,
    aabb_max: [f32; 3],
    right: u32,
    flags: u32,
    _pad: [u32; 3],
}

impl From<&BvhNode> for GpuBvhNode48 {
    fn from(n: &BvhNode) -> Self {
        record_fields! { Self;
            (from n; aabb_min, left, aabb_max, right, flags)
            (fields
                _pad: [0; 3],
            )
        }
    }
}

/// Build a mesh atlas from multiple MeshCPU/BvhCPU pairs.
/// The atlas concatenates all vertices, indices (triangles), and BVH nodes into three buffers,
/// and creates a descriptor table describing offsets/counts for each BLAS.
pub fn build_mesh_atlas(device: &Device, items: &[(MeshCPU, BvhCPU)]) -> anyhow::Result<MeshAtlas> {
    if items.is_empty() {
        anyhow::bail!("build_mesh_atlas: items must be non-empty");
    }

    // Concatenate vertices, indices, nodes
    let mut all_vertices: Vec<GpuVertex> = Vec::new();
    let mut all_indices: Vec<u32> = Vec::new(); // triangle index stream (3 per triangle)
    let mut all_nodes: Vec<GpuBvhNode48> = Vec::new();
    let mut descs: Vec<BlasDesc> = Vec::with_capacity(items.len());

    let mut vtx_ofs: u32 = 0;
    let mut tri_ofs: u32 = 0; // measured in triangles, not u32s
    let mut node_ofs: u32 = 0;

    for (mesh, bvh) in items.iter() {
        // Vertices
        let start_vtx = vtx_ofs;
        let vtx_count = mesh.vertex_count();
        all_vertices.extend(mesh.vertices.iter().copied().map(GpuVertex::from));
        vtx_ofs += vtx_count;

        // Indices (triangles) in the exact order referenced by BVH leaves
        // BVH nodes refer to triangle ranges by index into bvh.tri_indices
        let start_tri = tri_ofs;
        let tri_count = mesh.triangle_count();
        for &tri_idx in &bvh.tri_indices {
            let tri = mesh.indices[tri_idx as usize];
            all_indices.extend_from_slice(&[tri[0], tri[1], tri[2]]);
        }
        tri_ofs += tri_count;

        // BVH nodes (padded to the 48-byte WGSL stride)
        let start_node = node_ofs;
        let node_count = bvh.node_count();
        all_nodes.extend(bvh.nodes.iter().map(GpuBvhNode48::from));
        node_ofs += node_count;

        // Descriptor entry
        descs.push(BlasDesc {
            node_offset: start_node,
            node_count,
            tri_offset: start_tri,
            tri_count,
            vtx_offset: start_vtx,
            vtx_count,
            _pad0: 0,
            _pad1: 0,
        });
    }

    // Create GPU buffers
    let vertex_buffer = StorageBufferUsage::COPY_DST
        .initialize(device, "atlas-vertex-buffer", bytemuck::cast_slice(&all_vertices))?;

    let index_buffer = StorageBufferUsage::COPY_DST
        .initialize(device, "atlas-index-buffer", bytemuck::cast_slice(&all_indices))?;

    let bvh_buffer = StorageBufferUsage::COPY_DST
        .initialize(device, "atlas-bvh-buffer", bytemuck::cast_slice(&all_nodes))?;

    let descs_buffer = StorageBufferUsage::COPY_DST
        .initialize(device, "atlas-blas-descs", bytemuck::cast_slice(&descs))?;

    Ok(MeshAtlas {
        vertex_buffer,
        index_buffer,
        bvh_buffer,
        descs_buffer,
        desc_count: descs.len() as u32,
    })
}
