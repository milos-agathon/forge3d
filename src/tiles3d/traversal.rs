//! Tileset traversal for LOD selection

use super::bounds::BoundingVolume;
use super::sse::{compute_sse, SseParams};
use super::tile::{Tile, TileRefine};
use super::tileset::Tileset;
use glam::{DMat4, DVec3};

/// Result of traversal for a single tile
#[derive(Debug, Clone)]
pub struct VisibleTile<'a> {
    /// Reference to the tile
    pub tile: &'a Tile,
    /// World transform for this tile
    pub world_transform: DMat4,
    /// World-space bounding volume
    pub world_bounds: BoundingVolume,
    /// Computed SSE for this tile
    pub sse: f32,
    /// Depth in the hierarchy (0 = root)
    pub depth: usize,
}

settings_with_defaults! {
    /// Tileset traverser for LOD selection
    #[derive(Debug)]
    pub struct TilesetTraverser {
        /// SSE threshold for refinement (in pixels)
        pub sse_threshold: f32 = 16.0,
        /// Maximum depth to traverse
        pub max_depth: usize = 32,
        /// SSE computation parameters
        pub sse_params: SseParams = SseParams::default(),
        /// Whether to cull tiles outside frustum
        pub frustum_cull: bool = true,
    }
}

impl TilesetTraverser {
    /// Create a new traverser with given SSE threshold
    pub fn new(sse_threshold: f32) -> Self {
        Self {
            sse_threshold,
            ..Default::default()
        }
    }

    /// Set SSE parameters
    pub fn with_sse_params(mut self, params: SseParams) -> Self {
        self.sse_params = params;
        self
    }

    /// Set maximum traversal depth
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Enable/disable frustum culling
    pub fn with_frustum_cull(mut self, enabled: bool) -> Self {
        self.frustum_cull = enabled;
        self
    }

    /// Traverse the tileset and return visible tiles
    pub fn visible_tiles<'a>(
        &self,
        tileset: &'a Tileset,
        camera_position: DVec3,
        view_proj: Option<&DMat4>,
    ) -> Vec<VisibleTile<'a>> {
        let mut result = Vec::new();
        let default_refine = tileset.default_refine();

        self.traverse_tile(
            tileset.root(),
            DMat4::IDENTITY,
            default_refine,
            camera_position,
            view_proj,
            0,
            &mut result,
        );

        result
    }

    /// Traverse a single tile and its children
    fn traverse_tile<'a>(
        &self,
        tile: &'a Tile,
        parent_transform: DMat4,
        parent_refine: TileRefine,
        camera_position: DVec3,
        view_proj: Option<&DMat4>,
        depth: usize,
        result: &mut Vec<VisibleTile<'a>>,
    ) {
        return_if!(depth > self.max_depth);

        let local_transform = tile.get_transform();
        let world_transform = parent_transform * local_transform;
        let world_bounds = tile.bounding_volume.transform(&world_transform);

        // Frustum culling
        if self.frustum_cull {
            if let Some(vp) = view_proj {
                if !world_bounds.intersects_frustum(vp) {
                    return;
                }
            }
        }

        let sse = compute_sse(
            tile.geometric_error,
            &world_bounds,
            camera_position,
            &self.sse_params,
        );

        let refine = tile.effective_refine(parent_refine);
        let should_refine =
            depth < self.max_depth && sse > self.sse_threshold && !tile.children.is_empty();

        // Additive refinement keeps the parent. Replacement visits its children only.
        if (!should_refine || refine == TileRefine::Add) && tile.has_content() {
            result.push(VisibleTile {
                tile,
                world_transform,
                world_bounds,
                sse,
                depth,
            });
            if !should_refine {
                return;
            }
        }

        // A tile without content may still have renderable descendants.
        for child in &tile.children {
            self.traverse_tile(
                child,
                world_transform,
                refine,
                camera_position,
                view_proj,
                depth + 1,
                result,
            );
        }
    }

    /// Count tiles that would be visible at given SSE threshold
    pub fn count_visible_tiles(&self, tileset: &Tileset, camera_position: DVec3) -> usize {
        self.visible_tiles(tileset, camera_position, None).len()
    }

    /// Get statistics about the traversal
    pub fn traversal_stats(&self, tileset: &Tileset, camera_position: DVec3) -> TraversalStats {
        let visible = self.visible_tiles(tileset, camera_position, None);

        let max_depth = visible.iter().map(|t| t.depth).max().unwrap_or(0);
        let min_sse = visible.iter().map(|t| t.sse).fold(f32::MAX, f32::min);
        let max_sse = visible.iter().map(|t| t.sse).fold(0.0f32, f32::max);
        let avg_sse = if visible.is_empty() {
            0.0
        } else {
            visible.iter().map(|t| t.sse).sum::<f32>() / visible.len() as f32
        };

        TraversalStats {
            visible_tile_count: visible.len(),
            max_depth,
            min_sse,
            max_sse,
            avg_sse,
        }
    }
}

/// Statistics from a traversal
#[derive(Debug, Clone)]
pub struct TraversalStats {
    /// Number of visible tiles
    pub visible_tile_count: usize,
    /// Maximum depth reached
    pub max_depth: usize,
    /// Minimum SSE among visible tiles
    pub min_sse: f32,
    /// Maximum SSE among visible tiles
    pub max_sse: f32,
    /// Average SSE among visible tiles
    pub avg_sse: f32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiles3d::tileset::Tileset;
    use std::path::PathBuf;

    #[test]
    fn depth_limit_retains_parent_content() {
        let tileset = Tileset::from_json(
            r#"{
            "asset":{"version":"1.0"},"geometricError":1000,
            "root":{"boundingVolume":{"sphere":[0,0,0,1]},"geometricError":1000,
            "refine":"REPLACE","content":{"uri":"root.pnts"},
            "children":[{"boundingVolume":{"sphere":[0,0,0,1]},"geometricError":0,
            "content":{"uri":"child.pnts"}}]}}
        "#,
            PathBuf::from("."),
        )
        .unwrap();
        let visible = TilesetTraverser::new(1.0).with_max_depth(0).visible_tiles(
            &tileset,
            DVec3::new(0.0, 0.0, 10.0),
            None,
        );
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].depth, 0);
    }

    #[test]
    fn test_traverser_default() {
        let traverser = TilesetTraverser::default();
        assert_eq!(traverser.sse_threshold, 16.0);
        assert_eq!(traverser.max_depth, 32);
    }

    #[test]
    fn test_visible_tiles_decreases_with_sse() {
        let tileset =
            super::super::tileset::branching_tileset(PathBuf::from("."), Some("root.b3dm"));
        let camera = DVec3::new(0.0, 0.0, 500.0);

        // Low SSE threshold -> more tiles (refined)
        let traverser_low = TilesetTraverser::new(1.0);
        let visible_low = traverser_low.visible_tiles(&tileset, camera, None);

        // High SSE threshold -> fewer tiles (coarse)
        let traverser_high = TilesetTraverser::new(1000.0);
        let visible_high = traverser_high.visible_tiles(&tileset, camera, None);

        assert!(visible_low.len() >= visible_high.len());
    }
}
