// src/accel/types.rs
// Core types for BVH acceleration structures - AABB, nodes, triangles, and build options.
// This file exists to provide GPU-compatible data structures and packing utilities for LBVH construction.
// RELEVANT FILES:src/accel/mod.rs,src/shaders/lbvh_link.wgsl,src/shaders/bvh_refit.wgsl

use crate::math::{cross, dot, sub};
use bytemuck::{Pod, Zeroable};
use std::fmt;

/// Axis-aligned bounding box - GPU compatible layout
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Aabb {
    pub min: [f32; 3],
    pub _pad0: f32,
    pub max: [f32; 3],
    pub _pad1: f32,
}

// The two Aabb types retain their own layout and identity.
macro_rules! impl_aabb {
    ($name:ident $(, $attribute:ident)?) => {
        impl $name {
            $(#[$attribute = "Create empty AABB (inverted bounds for union operations)"])?
            pub fn empty() -> Self {
                Self::new([f32::INFINITY; 3], [f32::NEG_INFINITY; 3])
            }

            $(#[$attribute = "Create AABB from min/max points"])?
            pub fn new(min: [f32; 3], max: [f32; 3]) -> Self {
                Self {
                    min,
                    _pad0: 0.0,
                    max,
                    _pad1: 0.0,
                }
            }

            $(#[$attribute = "Expand AABB to include a point"])?
            pub fn expand_point(&mut self, point: [f32; 3]) {
                for i in 0..3 {
                    self.min[i] = self.min[i].min(point[i]);
                    self.max[i] = self.max[i].max(point[i]);
                }
            }

            $(#[$attribute = "Expand AABB to include another AABB"])?
            pub fn expand_aabb(&mut self, other: &$name) {
                for i in 0..3 {
                    self.min[i] = self.min[i].min(other.min[i]);
                    self.max[i] = self.max[i].max(other.max[i]);
                }
            }

            pub(crate) fn from_triangle(triangle: &$crate::accel::types::Triangle) -> Self {
                let mut bounds = Self::empty();
                for vertex in [triangle.v0, triangle.v1, triangle.v2] {
                    bounds.expand_point(vertex);
                }
                bounds
            }

            pub(in crate::accel) fn enclosing(boxes: impl IntoIterator<Item = Self>) -> Self {
                let mut bounds = Self::empty();
                for other in boxes {
                    bounds.expand_aabb(&other);
                }
                bounds
            }

            pub(in crate::accel) fn enclosing_indices(boxes: &[Self], indices: &[u32]) -> Self {
                Self::enclosing(indices.iter().map(|&index| boxes[index as usize]))
            }

            $(#[$attribute = "Get AABB center"])?
            pub fn center(&self) -> [f32; 3] {
                $crate::math::scale($crate::math::add(self.min, self.max), 0.5)
            }

            $(#[$attribute = "Get AABB extent (max - min)"])?
            pub fn extent(&self) -> [f32; 3] {
                $crate::math::sub(self.max, self.min)
            }

            $(#[$attribute = "Check if AABB is valid (min <= max)"])?
            pub fn is_valid(&self) -> bool {
                self.min[0] <= self.max[0] && self.min[1] <= self.max[1] && self.min[2] <= self.max[2]
            }

            $(#[$attribute = "Get surface area for SAH calculations"])?
            pub fn surface_area(&self) -> f32 {
                let extent = self.extent();
                if extent[0] < 0.0 || extent[1] < 0.0 || extent[2] < 0.0 {
                    return 0.0;
                }
                2.0 * (extent[0] * extent[1] + extent[1] * extent[2] + extent[2] * extent[0])
            }
        }
    };
}
pub(super) use impl_aabb;

impl_aabb!(Aabb, doc);

default_from_constructor!(Aabb => empty());

/// BVH node - GPU compatible layout matching WGSL struct
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BvhNode {
    pub aabb: Aabb,
    pub kind: u32,      // 0 = internal, 1 = leaf
    pub left_idx: u32,  // for internal: left child; for leaf: first primitive
    pub right_idx: u32, // for internal: right child; for leaf: primitive count
    pub parent_idx: u32,
}

impl BvhNode {
    /// Create internal node
    pub fn internal(aabb: Aabb, left: u32, right: u32) -> Self {
        Self {
            aabb,
            kind: 0,
            left_idx: left,
            right_idx: right,
            parent_idx: u32::MAX,
        }
    }

    /// Create leaf node
    pub fn leaf(aabb: Aabb, first_prim: u32, prim_count: u32) -> Self {
        Self {
            kind: 1,
            ..Self::internal(aabb, first_prim, prim_count)
        }
    }

    /// Check if this is a leaf node
    pub fn is_leaf(&self) -> bool {
        self.kind == 1
    }

    /// Check if this is an internal node
    pub fn is_internal(&self) -> bool {
        self.kind == 0
    }

    /// Get child indices for internal nodes
    pub fn children(&self) -> Option<(u32, u32)> {
        self.is_internal()
            .then_some((self.left_idx, self.right_idx))
    }

    /// Get primitive range for leaf nodes (first_idx, count)
    pub fn primitives(&self) -> Option<(u32, u32)> {
        self.is_leaf().then_some((self.left_idx, self.right_idx))
    }
}

/// Triangle primitive for BVH construction
#[derive(Debug, Clone, Copy)]
pub struct Triangle {
    pub v0: [f32; 3],
    pub v1: [f32; 3],
    pub v2: [f32; 3],
}

/// Coordinates of a ray-triangle intersection before clipping to the caller's ray interval.
pub(crate) struct TriangleIntersection {
    pub(crate) t: f32,
    pub(crate) barycentric: [f32; 2],
    edges: [[f32; 3]; 2],
}

impl TriangleIntersection {
    pub(crate) fn normal(&self) -> [f32; 3] {
        cross(self.edges[0], self.edges[1])
    }
}

impl Triangle {
    /// Create triangle from vertices
    pub fn new(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> Self {
        Self { v0, v1, v2 }
    }

    /// Get triangle centroid
    pub fn centroid(&self) -> [f32; 3] {
        [0, 1, 2].map(|i| (self.v0[i] + self.v1[i] + self.v2[i]) / 3.0)
    }

    /// Get triangle AABB
    pub fn aabb(&self) -> Aabb {
        Aabb::from_triangle(self)
    }

    /// Get triangle normal (not normalized)
    pub fn normal(&self) -> [f32; 3] {
        let [a, b] = self.edges();
        cross(a, b)
    }

    fn edges(&self) -> [[f32; 3]; 2] {
        [sub(self.v1, self.v0), sub(self.v2, self.v0)]
    }

    /// Moller-Trumbore intersection. Picking and traversal retain their own
    /// handling of unordered barycentric coordinates and their own distance bounds.
    pub(crate) fn intersect_ray(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        reject_u: impl FnOnce(f32) -> bool,
    ) -> Option<TriangleIntersection> {
        let edges = self.edges();
        let h = cross(direction, edges[1]);
        let determinant = dot(edges[0], h);
        return_if!(determinant.abs() < 1e-7 => None);
        let inverse = 1.0 / determinant;
        let delta = sub(origin, self.v0);
        let u = inverse * dot(delta, h);
        return_if!(reject_u(u) => None);
        let q = cross(delta, edges[0]);
        let v = inverse * dot(direction, q);
        return_if!(v < 0.0 || u + v > 1.0 => None);
        Some(TriangleIntersection {
            t: inverse * dot(edges[1], q),
            barycentric: [u, v],
            edges,
        })
    }

    /// Get triangle area
    pub fn area(&self) -> f32 {
        self.double_area() * 0.5
    }

    pub(crate) fn double_area(&self) -> f32 {
        let normal = self.normal();
        dot(normal, normal).sqrt()
    }
}

settings_with_defaults! {
    /// Build options for BVH construction
    #[derive(Debug, Clone)]
    pub struct BuildOptions {
        /// Random seed for deterministic builds
        pub seed: u32 = 1,
        /// Maximum primitives per leaf node
        pub max_leaf_size: u32 = 4,
        /// Use GPU if available (true) or force CPU (false)
        pub prefer_gpu: bool = true,
        /// SAH cost parameters
        pub traversal_cost: f32 = 1.0,
        pub intersection_cost: f32 = 1.0,
    }
}

/// Handle to a built BVH
pub struct BvhHandle {
    pub backend: crate::accel::BvhBackend,
    pub triangle_count: u32,
    pub node_count: u32,
    pub world_aabb: Aabb,
    pub build_stats: BuildStats,
}

impl BvhHandle {
    /// Check if this BVH uses GPU backend
    pub fn is_gpu(&self) -> bool {
        matches!(self.backend, crate::accel::BvhBackend::Gpu(_))
    }

    /// Check if this BVH uses CPU backend
    pub fn is_cpu(&self) -> bool {
        matches!(self.backend, crate::accel::BvhBackend::Cpu(_))
    }
}

impl fmt::Debug for BvhHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BvhHandle")
            .field(
                "backend",
                match &self.backend {
                    crate::accel::BvhBackend::Gpu(_) => &"GPU",
                    crate::accel::BvhBackend::Cpu(_) => &"CPU",
                },
            )
            .field("triangle_count", &self.triangle_count)
            .field("node_count", &self.node_count)
            .field("world_aabb", &self.world_aabb)
            .field("build_stats", &self.build_stats)
            .finish()
    }
}

/// Statistics from BVH construction
#[derive(Debug, Clone, Default)]
pub struct BuildStats {
    pub build_time_ms: f32,
    pub morton_time_ms: f32,
    pub sort_time_ms: f32,
    pub link_time_ms: f32,
    pub memory_usage_bytes: u64,
    pub leaf_count: u32,
    pub internal_count: u32,
    pub max_depth: u32,
    pub avg_leaf_size: f32,
}

/// Utility functions for working with triangles and AABBs
pub fn compute_scene_aabb(triangles: &[Triangle]) -> Aabb {
    Aabb::enclosing(triangles.iter().map(Triangle::aabb))
}

pub fn compute_triangle_centroids(triangles: &[Triangle]) -> Vec<[f32; 3]> {
    triangles.iter().map(|t| t.centroid()).collect()
}

pub fn compute_triangle_aabbs(triangles: &[Triangle]) -> Vec<Aabb> {
    triangles.iter().map(|t| t.aabb()).collect()
}
