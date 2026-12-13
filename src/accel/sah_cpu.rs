// src/accel/sah_cpu.rs
// CPU Surface Area Heuristic BVH builder as fallback for GPU LBVH construction.
// This file exists to provide API-compatible CPU BVH building when GPU is unavailable or for small scenes.
// RELEVANT FILES:src/accel/lbvh_gpu.rs,src/accel/types.rs,src/accel/mod.rs

use crate::accel::types::{Aabb, BuildOptions, BuildStats, BvhHandle, BvhNode, Triangle};
use crate::accel::{BuildRange, BvhBackend, CpuBvhData};
use anyhow::Result;
use std::time::Instant;

/// CPU SAH-based BVH builder
pub struct CpuSahBuilder {
    // No persistent state needed for CPU builder
}

impl CpuSahBuilder {
    /// Create new CPU SAH builder
    pub fn new() -> Self {
        Self {}
    }

    /// Build BVH from triangles using Surface Area Heuristic
    pub fn build(&mut self, triangles: &[Triangle], options: &BuildOptions) -> Result<BvhHandle> {
        let start_time = Instant::now();

        if triangles.is_empty() {
            anyhow::bail!("Cannot build BVH from empty triangle list");
        }

        let triangle_count = triangles.len() as u32;

        // Compute scene bounds and primitive information
        let primitive_aabbs = crate::accel::types::compute_triangle_aabbs(triangles);
        let world_aabb = Aabb::enclosing(primitive_aabbs.iter().copied());
        let mut primitive_indices: Vec<u32> = (0..triangle_count).collect();

        let mut nodes = Vec::new();
        let mut stats = BuildStats::default();
        let root_node = self.build_recursive(
            &primitive_aabbs,
            &mut primitive_indices,
            &mut nodes,
            BuildRange::root(world_aabb, triangle_count),
            options,
            &mut stats,
        );

        // Add root node
        nodes.push(root_node);
        let node_count = nodes.len() as u32;

        // Calculate final statistics
        stats.build_time_ms = start_time.elapsed().as_secs_f32() * 1000.0;
        stats.memory_usage_bytes = (nodes.len() * std::mem::size_of::<BvhNode>()
            + primitive_indices.len() * std::mem::size_of::<u32>())
            as u64;
        stats.internal_count = node_count - stats.leaf_count;

        if stats.leaf_count > 0 {
            stats.avg_leaf_size = triangle_count as f32 / stats.leaf_count as f32;
        }

        let cpu_data = CpuBvhData {
            nodes,
            indices: primitive_indices,
            world_aabb,
        };

        Ok(BvhHandle {
            backend: BvhBackend::Cpu(cpu_data),
            triangle_count,
            node_count,
            world_aabb,
            build_stats: stats,
        })
    }

    /// Refit existing BVH with updated triangle data
    pub fn refit(&mut self, handle: &mut BvhHandle, triangles: &[Triangle]) -> Result<()> {
        let cpu_data = match &mut handle.backend {
            BvhBackend::Cpu(data) => data,
            BvhBackend::Gpu(_) => anyhow::bail!("Cannot refit GPU BVH with CPU builder"),
        };

        if triangles.len() as u32 != handle.triangle_count {
            anyhow::bail!(
                "Triangle count mismatch: expected {}, got {}",
                handle.triangle_count,
                triangles.len()
            );
        }

        // Update primitive AABBs
        let primitive_aabbs = crate::accel::types::compute_triangle_aabbs(triangles);

        // Refit nodes bottom-up
        self.refit_recursive(&mut cpu_data.nodes, &cpu_data.indices, &primitive_aabbs, 0)?;

        // Update world AABB
        if !cpu_data.nodes.is_empty() {
            cpu_data.world_aabb = cpu_data.nodes[0].aabb;
            handle.world_aabb = cpu_data.world_aabb;
        }

        Ok(())
    }

    /// Recursively build BVH using SAH
    fn build_recursive(
        &self,
        primitive_aabbs: &[Aabb],
        primitive_indices: &mut [u32],
        nodes: &mut Vec<BvhNode>,
        info: BuildRange<Aabb>,
        options: &BuildOptions,
        stats: &mut BuildStats,
    ) -> BvhNode {
        stats.max_depth = stats.max_depth.max(info.depth);
        let Some(children) = info.children(
            primitive_indices,
            options.max_leaf_size,
            |indices, bounds| self.find_best_split(primitive_aabbs, indices, bounds, options),
            |index| primitive_aabbs[index].center(),
            |indices| Aabb::enclosing_indices(primitive_aabbs, indices),
        ) else {
            stats.leaf_count += 1;
            return BvhNode::leaf(info.bounds, info.first, info.count);
        };
        let [left, right] = children.map(|child| {
            self.build_recursive(
                primitive_aabbs,
                primitive_indices,
                nodes,
                child,
                options,
                stats,
            )
        });
        let left_idx = nodes.len() as u32;
        nodes.push(left);
        let right_idx = nodes.len() as u32;
        nodes.push(right);
        BvhNode::internal(info.bounds, left_idx, right_idx)
    }

    /// Find best split using Surface Area Heuristic
    fn find_best_split(
        &self,
        primitive_aabbs: &[Aabb],
        indices: &[u32],
        parent_aabb: &Aabb,
        options: &BuildOptions,
    ) -> Option<(usize, f32)> {
        return_if!(indices.len() < 2 => None);

        let mut best_split = None;
        let mut best_cost = f32::INFINITY;

        // Try splitting on each axis
        for axis in 0..3 {
            // Collect primitive centroids for this axis
            let mut centroids: Vec<f32> = crate::util::map_collect(indices.iter(), |&idx| {
                primitive_aabbs[idx as usize].center()[axis]
            });
            centroids.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

            // Try splits between unique centroid values
            for i in 1..centroids.len() {
                if centroids[i] == centroids[i - 1] {
                    continue; // Skip duplicate positions
                }

                let split_pos = (centroids[i] + centroids[i - 1]) * 0.5;

                // Count primitives and compute AABBs for each side
                let (left_aabb, right_aabb, left_count, right_count) =
                    self.evaluate_split(primitive_aabbs, indices, axis, split_pos);

                continue_if!(left_count == 0 || right_count == 0);

                // Compute SAH cost
                let parent_sa = parent_aabb.surface_area();
                continue_if!(parent_sa <= 0.0);

                let left_sa = left_aabb.surface_area();
                let right_sa = right_aabb.surface_area();

                let cost = options.traversal_cost
                    + options.intersection_cost
                        * ((left_sa / parent_sa) * left_count as f32
                            + (right_sa / parent_sa) * right_count as f32);

                if cost < best_cost {
                    best_cost = cost;
                    best_split = Some((axis, split_pos));
                }
            }
        }

        // Only return split if it's better than leaf cost
        let leaf_cost = options.intersection_cost * indices.len() as f32;
        select_value!(best_cost < leaf_cost => best_split; otherwise None)
    }

    /// Evaluate a potential split
    fn evaluate_split(
        &self,
        primitive_aabbs: &[Aabb],
        indices: &[u32],
        axis: usize,
        split_pos: f32,
    ) -> (Aabb, Aabb, u32, u32) {
        let mut left_aabb = Aabb::empty();
        let mut right_aabb = Aabb::empty();
        let mut left_count = 0;
        let mut right_count = 0;

        for &idx in indices {
            let aabb = &primitive_aabbs[idx as usize];
            let centroid = aabb.center();

            if centroid[axis] < split_pos {
                left_aabb.expand_aabb(aabb);
                left_count += 1;
            } else {
                right_aabb.expand_aabb(aabb);
                right_count += 1;
            }
        }

        (left_aabb, right_aabb, left_count, right_count)
    }

    /// Recursively refit BVH nodes bottom-up
    fn refit_recursive(
        &self,
        nodes: &mut [BvhNode],
        indices: &[u32],
        primitive_aabbs: &[Aabb],
        node_idx: usize,
    ) -> Result<()> {
        return_if!(node_idx >= nodes.len() => Ok(()));

        let node = nodes[node_idx];

        nodes[node_idx].aabb = if let Some((first, count)) = node.primitives() {
            Aabb::enclosing((0..count).map(|i| {
                let prim_idx = indices[(first + i) as usize];
                primitive_aabbs[prim_idx as usize]
            }))
        } else {
            let (left_idx, right_idx) = node.children().unwrap();
            self.refit_recursive(nodes, indices, primitive_aabbs, left_idx as usize)?;
            self.refit_recursive(nodes, indices, primitive_aabbs, right_idx as usize)?;
            Aabb::enclosing([
                nodes[left_idx as usize].aabb,
                nodes[right_idx as usize].aabb,
            ])
        };

        Ok(())
    }
}

default_from_constructor!(CpuSahBuilder => new());
