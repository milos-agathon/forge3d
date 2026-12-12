use crate::accel::types::Triangle;
use bytemuck::{Pod, Zeroable};

crate::core::record_with_constructor! {
    /// Triangle mesh for BVH construction - simple vertex/index representation
    #[derive(Debug, Clone)]
    pub struct MeshCPU {
        pub vertices: Vec<[f32; 3]>,
        pub indices: Vec<[u32; 3]>, // triangle indices (CCW winding)
    }
    pub fn new(fields);
}

impl MeshCPU {
    pub fn triangle_count(&self) -> u32 {
        self.indices.len() as u32
    }

    pub fn vertex_count(&self) -> u32 {
        self.vertices.len() as u32
    }

    /// Get triangle vertices by index
    pub fn get_triangle(&self, tri_idx: usize) -> Option<([f32; 3], [f32; 3], [f32; 3])> {
        self.triangle(tri_idx).map(|t| (t.v0, t.v1, t.v2))
    }

    pub(crate) fn triangle(&self, tri_idx: usize) -> Option<Triangle> {
        let [a, b, c] = *self.indices.get(tri_idx)?;
        let vertex = |i: u32| self.vertices.get(i as usize).copied();
        Some(Triangle::new(vertex(a)?, vertex(b)?, vertex(c)?))
    }

    /// Compute triangle centroid
    pub fn triangle_centroid(&self, tri_idx: usize) -> Option<[f32; 3]> {
        self.triangle(tri_idx).map(|t| t.centroid())
    }

    /// Compute triangle AABB
    pub fn triangle_aabb(&self, tri_idx: usize) -> Option<Aabb> {
        Some(Aabb::from_triangle(&self.triangle(tri_idx)?))
    }
}

/// GPU-compatible AABB layout (16-byte aligned)
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Aabb {
    pub min: [f32; 3],
    pub _pad0: f32,
    pub max: [f32; 3],
    pub _pad1: f32,
}

crate::accel::types::impl_aabb!(Aabb);

/// GPU-compatible BVH node layout as specified in task A3.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BvhNode {
    pub aabb_min: [f32; 3],
    pub left: u32, // if internal: left child index; if leaf: first triangle index
    pub aabb_max: [f32; 3],
    pub right: u32, // if internal: right child index; if leaf: triangle count
    pub flags: u32, // bit 0: leaf flag (1 = leaf, 0 = internal)
    pub _pad: u32,  // padding for 16-byte alignment
}

impl BvhNode {
    pub fn internal(aabb: Aabb, left_idx: u32, right_idx: u32) -> Self {
        Self {
            aabb_min: aabb.min,
            left: left_idx,
            aabb_max: aabb.max,
            right: right_idx,
            flags: 0,
            _pad: 0,
        }
    }

    pub fn leaf(aabb: Aabb, first_tri: u32, tri_count: u32) -> Self {
        Self {
            flags: 1,
            ..Self::internal(aabb, first_tri, tri_count)
        }
    }

    pub fn is_leaf(&self) -> bool {
        (self.flags & 1) != 0
    }

    pub fn is_internal(&self) -> bool {
        (self.flags & 1) == 0
    }

    pub fn aabb(&self) -> Aabb {
        Aabb::new(self.aabb_min, self.aabb_max)
    }

    /// Get child indices for internal nodes
    pub fn children(&self) -> Option<(u32, u32)> {
        self.is_internal().then_some((self.left, self.right))
    }

    /// Get triangle range for leaf nodes
    pub fn triangles(&self) -> Option<(u32, u32)> {
        self.is_leaf().then_some((self.left, self.right))
    }
}

const _: () = {
    assert!(std::mem::size_of::<BvhNode>() == 40);
    assert!(std::mem::align_of::<BvhNode>() == 4);
};

settings_with_defaults! {
    /// Build options for BVH construction
    #[derive(Debug, Clone)]
    pub struct BuildOptions {
        pub max_leaf_size: u32 = 4,
        pub method: BuildMethod = BuildMethod::MedianSplit,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BuildMethod {
    MedianSplit,
}

/// CPU BVH data with flattened layout suitable for GPU upload
#[derive(Debug, Clone)]
pub struct BvhCPU {
    pub nodes: Vec<BvhNode>,
    pub tri_indices: Vec<u32>, // reordered triangle indices
    pub world_aabb: Aabb,
    pub build_stats: BuildStats,
}

impl BvhCPU {
    pub fn node_count(&self) -> u32 {
        self.nodes.len() as u32
    }

    pub fn triangle_count(&self) -> u32 {
        self.build_stats.triangle_count
    }
}

/// Build statistics
#[derive(Debug, Clone, Default)]
pub struct BuildStats {
    pub build_time_ms: f32,
    pub triangle_count: u32,
    pub node_count: u32,
    pub leaf_count: u32,
    pub internal_count: u32,
    pub max_depth: u32,
    pub avg_leaf_size: f32,
    pub memory_usage_bytes: u64,
}
