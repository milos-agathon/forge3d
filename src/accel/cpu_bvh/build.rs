use super::{Aabb, BuildOptions, BuildStats, BvhCPU, BvhNode, MeshCPU};
use crate::accel::BuildRange;
use anyhow::{Context, Result};
use std::time::Instant;

/// Build BVH from mesh using specified method
pub fn build_bvh_cpu(mesh: &MeshCPU, options: &BuildOptions) -> Result<BvhCPU> {
    let start_time = Instant::now();

    if mesh.indices.is_empty() {
        anyhow::bail!("Cannot build BVH from empty mesh");
    }

    let triangle_count = mesh.triangle_count();

    let mut tri_aabbs = Vec::with_capacity(triangle_count as usize);
    let mut tri_centroids = Vec::with_capacity(triangle_count as usize);

    for i in 0..triangle_count {
        let triangle = mesh
            .triangle(i as usize)
            .context("Failed to compute triangle AABB")?;
        tri_aabbs.push(Aabb::from_triangle(&triangle));
        tri_centroids.push(triangle.centroid());
    }

    let world_aabb = Aabb::enclosing(tri_aabbs.iter().copied());

    let mut tri_indices: Vec<u32> = (0..triangle_count).collect();
    let mut nodes = Vec::new();
    let mut stats = BuildStats {
        triangle_count,
        ..Default::default()
    };

    build_recursive(
        &tri_aabbs,
        &tri_centroids,
        &mut tri_indices,
        &mut nodes,
        BuildRange::root(world_aabb, triangle_count),
        options,
        &mut stats,
    );

    stats.build_time_ms = start_time.elapsed().as_secs_f32() * 1000.0;
    stats.node_count = nodes.len() as u32;
    stats.internal_count = stats.node_count - stats.leaf_count;
    stats.memory_usage_bytes = (nodes.len() * std::mem::size_of::<BvhNode>()
        + tri_indices.len() * std::mem::size_of::<u32>()) as u64;

    if stats.leaf_count > 0 {
        stats.avg_leaf_size = triangle_count as f32 / stats.leaf_count as f32;
    }

    Ok(BvhCPU {
        nodes,
        tri_indices,
        world_aabb,
        build_stats: stats,
    })
}

fn build_recursive(
    tri_aabbs: &[Aabb],
    tri_centroids: &[[f32; 3]],
    tri_indices: &mut [u32],
    nodes: &mut Vec<BvhNode>,
    info: BuildRange<Aabb>,
    options: &BuildOptions,
    stats: &mut BuildStats,
) -> u32 {
    stats.max_depth = stats.max_depth.max(info.depth);
    let node = match info.children(
        tri_indices,
        options.max_leaf_size,
        |indices, bounds| find_median_split(tri_centroids, indices, bounds),
        |index| tri_centroids[index],
        |indices| Aabb::enclosing_indices(tri_aabbs, indices),
    ) {
        Some(children) => {
            let [left, right] = children.map(|child| {
                build_recursive(
                    tri_aabbs,
                    tri_centroids,
                    tri_indices,
                    nodes,
                    child,
                    options,
                    stats,
                )
            });
            BvhNode::internal(info.bounds, left, right)
        }
        None => {
            stats.leaf_count += 1;
            BvhNode::leaf(info.bounds, info.first, info.count)
        }
    };
    let index = nodes.len() as u32;
    nodes.push(node);
    index
}

fn find_median_split(
    tri_centroids: &[[f32; 3]],
    indices: &[u32],
    parent_aabb: &Aabb,
) -> Option<(usize, f32)> {
    return_if!(indices.len() < 2 => None);

    let extent = parent_aabb.extent();
    let axis = select_value! {
        extent[0] > extent[1] && extent[0] > extent[2] => 0,
        extent[1] > extent[2] => 1;
        otherwise 2,
    };

    let mut centroids: Vec<f32> =
        crate::util::map_collect(indices.iter(), |&idx| tri_centroids[idx as usize][axis]);
    centroids.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let median_idx = centroids.len() / 2;
    Some((axis, centroids[median_idx]))
}
