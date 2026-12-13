//! Point cloud renderer with caching

use glam::DVec3;
use std::collections::HashMap;

use super::error::PointCloudResult;
use super::traversal::{PointCloudTraverser, TraversalParams, VisibleNode};
use super::{CopcDataset, EptDataset, OctreeKey, PointData};

/// Point buffer ready for GPU upload
#[derive(Debug)]
pub struct PointBuffer {
    pub positions: Vec<f64>,
    pub colors: Option<Vec<u8>>,
    pub point_count: usize,
}

/// Number of floats per vertex in the interleaved GPU buffer: [x, y, z, r, g, b]
const GPU_FLOATS_PER_VERTEX: usize = 6;
/// Matches the viewer's `PointInstance3D` layout (48 bytes / 12 floats).
const VIEWER_FLOATS_PER_VERTEX: usize = 12;

impl PointBuffer {
    pub fn new() -> Self {
        Self {
            positions: Vec::new(),
            colors: None,
            point_count: 0,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.positions.len() * 8 + self.colors.as_ref().map_or(0, |c| c.len())
    }

    fn append(&mut self, other: &Self) {
        if let Some(colors) = &other.colors {
            self.colors
                .get_or_insert_with(|| vec![255; self.positions.len()])
                .extend(colors);
        } else if let Some(colors) = &mut self.colors {
            colors.resize(colors.len() + other.positions.len(), 255);
        }
        self.positions.extend(&other.positions);
        self.point_count += other.point_count;
    }

    /// Create interleaved GPU vertex data: [x, y, z, r, g, b] per point.
    ///
    /// Positions are taken from `self.positions` (packed [x,y,z,x,y,z,...]).
    /// Colors are taken from `self.colors` (packed [r,g,b,r,g,b,...] as u8, normalized to 0..1).
    /// If no colors are present, defaults to white (1.0, 1.0, 1.0).
    pub fn create_gpu_buffer(&self) -> Vec<f32> {
        let anchor = self.default_anchor();
        self.create_gpu_buffer_anchored(&anchor)
    }

    fn default_anchor(&self) -> crate::camera::Anchor {
        let mut anchor = crate::camera::Anchor::new();
        if let Some(point) = self.positions.chunks_exact(3).next() {
            anchor.rebase_if_needed(DVec3::new(point[0], point[1], point[2]));
        }
        anchor
    }

    /// Create GPU data after rebasing positions against an explicit anchor.
    pub fn create_gpu_buffer_anchored(&self, anchor: &crate::camera::Anchor) -> Vec<f32> {
        if self.point_count == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.point_count * GPU_FLOATS_PER_VERTEX);
        let colors = self.colors.as_deref();

        for i in 0..self.point_count {
            let pi = i * 3;
            // Position: x, y, z
            let point = DVec3::new(
                self.positions.get(pi).copied().unwrap_or(0.0),
                self.positions.get(pi + 1).copied().unwrap_or(0.0),
                self.positions.get(pi + 2).copied().unwrap_or(0.0),
            );
            let render = anchor.to_render_f32(crate::geo::units::SceneCoord::scene(point));
            out.push(render.x);
            out.push(render.y);
            out.push(render.z);

            // Color: r, g, b (normalized from u8 or default white)
            if let Some(cols) = colors {
                let ci = i * 3;
                let r = cols.get(ci).copied().unwrap_or(255) as f32 / 255.0;
                let g = cols.get(ci + 1).copied().unwrap_or(255) as f32 / 255.0;
                let b = cols.get(ci + 2).copied().unwrap_or(255) as f32 / 255.0;
                out.push(r);
                out.push(g);
                out.push(b);
            } else {
                out.push(1.0);
                out.push(1.0);
                out.push(1.0);
            }
        }
        out
    }

    /// Byte size of the interleaved GPU buffer that `create_gpu_buffer()` would produce.
    pub fn gpu_byte_size(&self) -> usize {
        self.point_count * GPU_FLOATS_PER_VERTEX * std::mem::size_of::<f32>()
    }

    /// Create viewer-compatible GPU buffer matching `PointInstance3D` layout.
    ///
    /// Layout per point (12 floats = 48 bytes):
    /// `[x, y, z, elevation_norm, r, g, b, intensity, size, pad, pad, pad]`
    ///
    /// `bounds_min`/`bounds_max` normalise elevation (Y axis) to \[0, 1\].
    pub fn create_viewer_gpu_buffer(&self, bounds_min: [f64; 3], bounds_max: [f64; 3]) -> Vec<f32> {
        let anchor = self.default_anchor();
        self.create_viewer_gpu_buffer_anchored(&anchor, bounds_min, bounds_max)
    }

    /// Create viewer data after rebasing positions against an explicit anchor.
    pub fn create_viewer_gpu_buffer_anchored(
        &self,
        anchor: &crate::camera::Anchor,
        bounds_min: [f64; 3],
        bounds_max: [f64; 3],
    ) -> Vec<f32> {
        if self.point_count == 0 {
            return Vec::new();
        }
        let elev_range = (bounds_max[1] - bounds_min[1]).max(0.001);
        let mut out = Vec::with_capacity(self.point_count * VIEWER_FLOATS_PER_VERTEX);
        let colors = self.colors.as_deref();

        for i in 0..self.point_count {
            let pi = i * 3;
            let point = DVec3::new(
                self.positions.get(pi).copied().unwrap_or(0.0),
                self.positions.get(pi + 1).copied().unwrap_or(0.0),
                self.positions.get(pi + 2).copied().unwrap_or(0.0),
            );
            let render = anchor.to_render_f32(crate::geo::units::SceneCoord::scene(point));
            let elev_norm = ((point.y - bounds_min[1]) / elev_range).clamp(0.0, 1.0) as f32;

            let (r, g, b) = if let Some(cols) = colors {
                let ci = i * 3;
                (
                    cols.get(ci).copied().unwrap_or(255) as f32 / 255.0,
                    cols.get(ci + 1).copied().unwrap_or(255) as f32 / 255.0,
                    cols.get(ci + 2).copied().unwrap_or(255) as f32 / 255.0,
                )
            } else {
                (1.0, 1.0, 1.0)
            };

            out.extend_from_slice(&[
                render.x, render.y, render.z,  // position
                elev_norm, // elevation_norm
                r, g, b,   // rgb
                0.5, // intensity (default)
                1.0, // size (default)
                0.0, 0.0, 0.0, // padding
            ]);
        }
        out
    }
}

impl Default for PointBuffer {
    fn default() -> Self {
        Self::new()
    }
}

struct CacheEntry {
    buffer: PointBuffer,
    last_used: std::time::Instant,
}

/// Render statistics
#[derive(Debug, Clone, Default)]
pub struct RenderStats {
    pub nodes_rendered: usize,
    pub points_rendered: u64,
    pub cache_hits: usize,
    pub cache_misses: usize,
}

/// Memory usage report for the point cloud cache.
#[derive(Debug, Clone)]
pub struct MemoryReport {
    /// Bytes currently used by the LRU cache.
    pub cache_used: usize,
    /// Maximum cache budget in bytes.
    pub cache_budget: usize,
    /// Utilization as a fraction (0.0 .. 1.0).
    pub utilization: f64,
    /// Number of entries currently in the cache.
    pub entry_count: usize,
}

/// Point cloud renderer
pub struct PointCloudRenderer {
    cache: HashMap<(usize, OctreeKey), CacheEntry>,
    cache_budget: usize,
    cache_used: usize,
    traverser: PointCloudTraverser,
    stats: RenderStats,
}

impl Default for PointCloudRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl PointCloudRenderer {
    pub fn new() -> Self {
        Self::with_cache_budget(256 * 1024 * 1024)
    }

    pub fn with_cache_budget(budget: usize) -> Self {
        Self {
            cache: HashMap::new(),
            cache_budget: budget,
            cache_used: 0,
            traverser: PointCloudTraverser::default(),
            stats: RenderStats::default(),
        }
    }

    pub fn set_point_budget(&mut self, budget: u64) {
        self.traverser.set_point_budget(budget);
    }

    pub fn set_traversal_params(&mut self, params: TraversalParams) {
        self.traverser = PointCloudTraverser::new(params);
    }

    /// Get visible nodes from COPC dataset
    pub fn get_visible_copc(&self, dataset: &CopcDataset, camera_pos: DVec3) -> Vec<VisibleNode> {
        let root = dataset.root_node();
        self.traverser
            .visible_nodes(&root, camera_pos, None, |key| dataset.children(key))
    }

    /// Get visible nodes from EPT dataset
    pub fn get_visible_ept(&self, dataset: &EptDataset, camera_pos: DVec3) -> Vec<VisibleNode> {
        let root = dataset.root_node();
        self.traverser
            .visible_nodes(&root, camera_pos, None, |key| dataset.children(key))
    }

    /// Load points for visible nodes from COPC.
    pub fn load_copc_points(
        &mut self,
        dataset: &CopcDataset,
        visible: &[VisibleNode],
    ) -> PointCloudResult<PointBuffer> {
        self.load_points(dataset.id, visible, |key| dataset.read_points(key))
    }

    /// Load points for visible nodes from EPT.
    pub fn load_ept_points(
        &mut self,
        dataset: &EptDataset,
        visible: &[VisibleNode],
    ) -> PointCloudResult<PointBuffer> {
        self.load_points(dataset.id, visible, |key| dataset.read_points(key))
    }

    fn load_points(
        &mut self,
        dataset: usize,
        visible: &[VisibleNode],
        read: impl Fn(&OctreeKey) -> PointCloudResult<PointData>,
    ) -> PointCloudResult<PointBuffer> {
        self.stats = RenderStats::default();
        let mut combined = PointBuffer::new();
        for node in visible {
            let key = (dataset, node.key.clone());
            if let Some(entry) = self.cache.get_mut(&key) {
                entry.last_used = std::time::Instant::now();
                self.stats.cache_hits += 1;
                combined.append(&entry.buffer);
                continue;
            }

            self.stats.cache_misses += 1;
            let data = read(&node.key)?;
            let buffer = PointBuffer {
                point_count: data.positions.len() / 3,
                positions: data.positions,
                colors: data.colors,
            };
            combined.append(&buffer);
            let bytes = buffer.byte_size();
            if bytes > 0 && bytes <= self.cache_budget {
                self.ensure_cache_space(bytes);
                self.cache.insert(
                    key,
                    CacheEntry {
                        buffer,
                        last_used: std::time::Instant::now(),
                    },
                );
                self.cache_used += bytes;
            }
        }
        self.stats.nodes_rendered = visible.len();
        self.stats.points_rendered = combined.point_count as u64;
        Ok(combined)
    }

    fn ensure_cache_space(&mut self, needed: usize) {
        while self.cache_used + needed > self.cache_budget && !self.cache.is_empty() {
            let oldest = self
                .cache
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone());

            if let Some(key) = oldest {
                if let Some(entry) = self.cache.remove(&key) {
                    self.cache_used = self.cache_used.saturating_sub(entry.buffer.byte_size());
                }
            }
        }
    }

    pub fn stats(&self) -> &RenderStats {
        &self.stats
    }

    /// Cache budget in bytes.
    pub fn cache_budget(&self) -> usize {
        self.cache_budget
    }

    /// Current cache usage in bytes.
    pub fn cache_used(&self) -> usize {
        self.cache_used
    }

    /// Report on memory usage vs budget.
    pub fn memory_report(&self) -> MemoryReport {
        let utilization = if self.cache_budget > 0 {
            self.cache_used as f64 / self.cache_budget as f64
        } else {
            0.0
        };
        MemoryReport {
            cache_used: self.cache_used,
            cache_budget: self.cache_budget,
            utilization,
            entry_count: self.cache.len(),
        }
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.cache_used = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copc(relative: &str) -> CopcDataset {
        CopcDataset::open(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)).unwrap()
    }

    #[test]
    fn a_cached_node_belongs_to_one_file_and_respects_the_budget() {
        let a = copc("tests/fixtures/splat_fusion/swath.copc.laz");
        let b = copc("tests/data/copc/hierarchy-pages.copc.laz");
        let mut renderer = PointCloudRenderer::new();
        let root = a.root_node();
        let mut visible = [VisibleNode {
            key: root.key,
            bounds: root.bounds,
            point_count: root.point_count,
            spacing: root.spacing,
            priority: 1.0,
        }];
        for hits in [0, 1] {
            let points = renderer.load_copc_points(&a, &visible).unwrap();
            assert_eq!(points.point_count, 344);
            assert_eq!(renderer.stats().cache_hits, hits);
        }
        assert_eq!(
            renderer.load_copc_points(&b, &visible).unwrap().point_count,
            0
        );
        assert_eq!(renderer.stats().cache_hits, 0);
        let mut small = PointCloudRenderer::with_cache_budget(1);
        assert_eq!(
            small.load_copc_points(&a, &visible).unwrap().point_count,
            344
        );
        assert_eq!(small.cache_used(), 0);
        visible[0].key = visible[0].key.child(7);
        assert!(renderer.load_copc_points(&a, &visible).is_err());
        assert_eq!(renderer.stats().nodes_rendered, 0);
    }

    #[cfg(feature = "copc_laz")]
    #[test]
    fn traversal_finds_a_compressed_leaf_below_two_empty_levels() {
        let cloud = copc("tests/data/copc/hierarchy-pages.copc.laz");
        let mut renderer = PointCloudRenderer::new();
        let visible = renderer.get_visible_copc(&cloud, DVec3::splat(0.5));
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].key.depth, 2);
        let points = renderer.load_copc_points(&cloud, &visible).unwrap();
        assert_eq!(points.point_count, 50);
        assert!(points.colors.is_none());
        for (i, p) in points.positions.chunks_exact(3).enumerate() {
            assert_eq!(p, [i as f64 * 0.01; 3]);
        }
        renderer.set_point_budget(49);
        assert!(renderer
            .get_visible_copc(&cloud, DVec3::splat(0.5))
            .is_empty());
    }

    #[test]
    fn anchored_gpu_buffer_preserves_earth_scale_point_offset() {
        let buffer = PointBuffer {
            positions: vec![6_378_137.000_25, 2.0, -3.0, 6_378_137.000_50, 2.0, -3.0],
            colors: None,
            point_count: 2,
        };
        let mut anchor = crate::camera::Anchor::new();
        anchor.rebase_if_needed(DVec3::new(6_378_137.0, 0.0, 0.0));
        let gpu = buffer.create_gpu_buffer_anchored(&anchor);
        assert!((gpu[0] - 0.000_25).abs() < 1e-6);
        assert_eq!(gpu[1], 2.0);
        assert_eq!(gpu[2], -3.0);
        let automatic = buffer.create_gpu_buffer();
        assert!((automatic[6] - 0.000_25).abs() < 1e-6);
    }
}
