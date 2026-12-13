//! Octree data structures for point cloud LOD

use glam::{BVec3, DMat4, DVec3};
use std::collections::HashMap;

/// Octree node key (Morton code style: D-X-Y-Z)
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct OctreeKey {
    pub depth: u32,
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl OctreeKey {
    pub fn root() -> Self {
        Self::new(0, 0, 0, 0)
    }

    pub fn new(depth: u32, x: u32, y: u32, z: u32) -> Self {
        Self { depth, x, y, z }
    }

    /// Get child key for given octant (0-7)
    pub fn child(&self, octant: u8) -> Self {
        let cx = (self.x << 1) | ((octant & 1) as u32);
        let cy = (self.y << 1) | (((octant >> 1) & 1) as u32);
        let cz = (self.z << 1) | (((octant >> 2) & 1) as u32);
        Self::new(self.depth + 1, cx, cy, cz)
    }

    /// Get parent key
    pub fn parent(&self) -> Option<Self> {
        return_if!(self.depth == 0 => None);
        Some(Self {
            depth: self.depth - 1,
            x: self.x >> 1,
            y: self.y >> 1,
            z: self.z >> 1,
        })
    }

    /// Convert to string representation (e.g., "0-0-0-0" for root)
    pub fn to_string(&self) -> String {
        format!("{}-{}-{}-{}", self.depth, self.x, self.y, self.z)
    }

    /// Parse from string
    pub fn from_str(s: &str) -> Option<Self> {
        let mut parts = s.split('-');
        let mut next = || parts.next()?.parse().ok();
        let key = Self::new(next()?, next()?, next()?, next()?);
        parts.next().is_none().then_some(key)
    }
}

crate::core::record_with_constructor! {
    /// Axis-aligned bounding box for octree nodes
    #[derive(Debug, Clone, Copy)]
    pub struct OctreeBounds {
        pub min: DVec3,
        pub max: DVec3,
    }
    pub fn new(fields);
}

impl OctreeBounds {
    pub fn center(&self) -> DVec3 {
        (self.min + self.max) * 0.5
    }

    pub fn size(&self) -> DVec3 {
        self.max - self.min
    }

    pub fn radius(&self) -> f64 {
        self.size().length() * 0.5
    }

    /// Get bounds for child octant
    pub fn child_bounds(&self, octant: u8) -> Self {
        let center = self.center();
        let upper = BVec3::new(octant & 1 != 0, octant & 2 != 0, octant & 4 != 0);
        Self {
            min: DVec3::select(upper, center, self.min),
            max: DVec3::select(upper, self.max, center),
        }
    }

    pub(super) fn for_key(self, key: &OctreeKey) -> OctreeBounds {
        let mut bounds = self;
        for d in 0..key.depth {
            let shift = key.depth - d - 1;
            let octant = (((key.x >> shift) & 1)
                | (((key.y >> shift) & 1) << 1)
                | (((key.z >> shift) & 1) << 2)) as u8;
            bounds = bounds.child_bounds(octant);
        }
        bounds
    }

    pub fn contains_point(&self, p: DVec3) -> bool {
        p.x >= self.min.x
            && p.x <= self.max.x
            && p.y >= self.min.y
            && p.y <= self.max.y
            && p.z >= self.min.z
            && p.z <= self.max.z
    }

    pub fn intersects_frustum(&self, view_proj: &DMat4) -> bool {
        let center = self.center();
        let radius = self.radius();
        let clip = *view_proj * center.extend(1.0);
        return_if!(clip.w <= 0.0 => radius > clip.z.abs());
        let ndc = clip.truncate() / clip.w;
        let margin = radius / clip.w;
        ndc.x.abs() <= 1.0 + margin && ndc.y.abs() <= 1.0 + margin && ndc.z >= -margin
    }
}

/// Octree node with metadata
#[derive(Debug, Clone)]
pub struct OctreeNode {
    pub key: OctreeKey,
    pub bounds: OctreeBounds,
    pub point_count: u64,
    pub spacing: f32,
    pub children: Vec<OctreeKey>,
}

impl OctreeNode {
    pub fn new(key: OctreeKey, bounds: OctreeBounds, point_count: u64) -> Self {
        let spacing = (bounds.size().x / f64::from(1 << key.depth)) as f32;
        Self {
            key,
            bounds,
            point_count,
            spacing,
            children: Vec::new(),
        }
    }

    pub(super) fn with_children<T>(mut self, hierarchy: &HashMap<OctreeKey, T>) -> Self {
        for octant in 0..8 {
            let child = self.key.child(octant);
            apply_if!(hierarchy.contains_key(&child) => self.children.push(child))
        }
        self
    }

    pub fn has_children(&self) -> bool {
        !self.children.is_empty()
    }

    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }
}

/// Enumerate occupied octants in order and attach each child's occupied descendants.
pub(super) fn child_nodes<T>(
    key: &OctreeKey,
    root_bounds: OctreeBounds,
    hierarchy: &HashMap<OctreeKey, T>,
    point_count: impl Fn(&T) -> u64,
) -> Vec<OctreeNode> {
    let mut children = Vec::new();
    for octant in 0..8 {
        let child = key.child(octant);
        if let Some(entry) = hierarchy.get(&child) {
            let bounds = root_bounds.for_key(&child);
            let node = OctreeNode::new(child, bounds, point_count(entry));
            children.push(node.with_children(hierarchy));
        }
    }
    children
}
