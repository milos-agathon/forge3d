//! P5: Point Cloud support for forge3d
//!
//! This module provides parsing, LOD traversal, and rendering of point cloud datasets.
//! Supports COPC (Cloud Optimized Point Cloud) and EPT (Entwine Point Tile) formats.

mod copc;
mod copc_decode;
mod ept;
mod error;
mod octree;
mod renderer;
mod traversal;

pub use copc::{CopcDataset, CopcHeader, CopcInfo};
pub use ept::{EptDataset, EptInfo, EptSchema};
pub use error::{PointCloudError, PointCloudResult};
pub use octree::{OctreeBounds, OctreeKey, OctreeNode};
pub use renderer::{MemoryReport, PointBuffer, PointCloudRenderer, RenderStats};
pub use traversal::{PointCloudTraverser, TraversalParams, VisibleNode};

// Each open gets a new identity, including when a file at the same path changes.
fn next_dataset_id() -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Attributes returned by all point decoders. XYZ stays in world precision.
#[derive(Debug, Default)]
pub struct PointData {
    pub positions: Vec<f64>,
    pub colors: Option<Vec<u8>>,
    pub intensities: Option<Vec<u16>>,
    pub classifications: Option<Vec<u8>>,
}

impl PointData {
    pub(crate) fn push_las(&mut self, point: las::Point) {
        self.positions.extend([point.x, point.y, point.z]);
        self.intensities
            .get_or_insert_with(Vec::new)
            .push(point.intensity);
        self.classifications
            .get_or_insert_with(Vec::new)
            .push(point.classification.into());
        if let Some(rgb) = point.color {
            self.colors
                .get_or_insert_with(Vec::new)
                .extend([rgb.red, rgb.green, rgb.blue].map(|c| (c >> 8) as u8));
        }
    }
}
