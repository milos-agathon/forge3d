//! Deterministic snap-rounded polygon overlay.
//!
//! Segment discovery follows the Bentley--Ottmann sweep model with a fixed
//! lexicographic event order.  This correctness-first v1 checks every active
//! segment rather than only neighboring status entries, retaining the sweep's
//! completeness while accepting O(n^2) worst-case work.  Intersections are
//! represented as exact expansion ratios until the Hobby/Guibas--Marimont
//! hot-pixel snap-rounding step.  Every segment crossing a hot pixel is routed
//! through its center; therefore vertices move by at most half a pixel diagonal
//! and rounding introduces no new crossings.

mod faces;
mod rectangles;
mod rings;
pub mod snap;
pub mod sweep;
pub mod validity;

#[cfg(feature = "extension-module")]
mod verification;
#[cfg(all(feature = "extension-module", feature = "geos-topology"))]
mod verification_oracle;

use std::{cmp::Ordering, fmt};

use crate::geometry::exact::predicates::{orient2d, sign_ordering, signed_area2};

pub use validity::{is_valid_polygonal, ValidityReport};
#[cfg(feature = "extension-module")]
pub use verification::euclidea_boolean_fuzz_report_py;

/// A finite planar point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    pub fn as_array(self) -> [f64; 2] {
        [self.x, self.y]
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
}

pub type Ring = Vec<Point>;

#[derive(Debug, Clone, PartialEq)]
pub struct Polygon {
    pub exterior: Ring,
    pub holes: Vec<Ring>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct MultiPolygon(pub Vec<Polygon>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BooleanOp {
    Union,
    Intersection,
    Difference,
    SymmetricDifference,
}

impl BooleanOp {
    fn evaluate(self, left: bool, right: bool) -> bool {
        match self {
            Self::Union => left || right,
            Self::Intersection => left && right,
            Self::Difference => left && !right,
            Self::SymmetricDifference => left ^ right,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OverlayResult {
    pub geometry: MultiPolygon,
    pub max_snap_motion: f64,
    pub snap_motion_bound: f64,
    pub snap_step: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayError(pub String);

impl fmt::Display for OverlayError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for OverlayError {}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Segment {
    pub start: Point,
    pub end: Point,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PointKey(u64, u64);

impl PointKey {
    fn of(point: Point) -> Self {
        Self(point.x.to_bits(), point.y.to_bits())
    }

    fn without_signed_zero(point: Point) -> Self {
        let bits = |value: f64| if value == 0.0 { 0 } else { value.to_bits() };
        Self(bits(point.x), bits(point.y))
    }
}

type EdgeKey = (PointKey, PointKey);

impl Segment {
    fn orientation(self, point: Point) -> Ordering {
        sign_ordering(orient2d(
            self.start.as_array(),
            self.end.as_array(),
            point.as_array(),
        ))
    }

    fn contains(self, point: Point) -> bool {
        self.orientation(point) == Ordering::Equal
            && point.x >= self.start.x.min(self.end.x)
            && point.x <= self.start.x.max(self.end.x)
            && point.y >= self.start.y.min(self.end.y)
            && point.y <= self.start.y.max(self.end.y)
    }

    fn undirected_key(self, key: impl Fn(Point) -> PointKey) -> EdgeKey {
        let start = key(self.start);
        let end = key(self.end);
        select_value!(start <= end => (start, end); otherwise (end, start))
    }
}

fn ring_segments(ring: &[Point]) -> impl Iterator<Item = Segment> + '_ {
    ring.windows(2).map(|pair| Segment {
        start: pair[0],
        end: pair[1],
    })
}

fn polygon_segments(polygonal: &MultiPolygon) -> Vec<Segment> {
    let mut segments = Vec::new();
    for polygon in &polygonal.0 {
        for ring in std::iter::once(&polygon.exterior).chain(&polygon.holes) {
            segments.extend(ring_segments(ring).filter(|edge| edge.start != edge.end));
        }
    }
    segments
}

fn snap_ring(ring: &Ring, grid: snap::SnapGrid) -> Option<Ring> {
    let mut snapped = Vec::with_capacity(ring.len());
    for point in ring.iter().copied().map(|point| grid.snap(point)) {
        apply_if!(snapped.last() != Some(&point) => snapped.push(point))
    }
    apply_if!(snapped.first() != snapped.last() => snapped.push(*snapped.first()?));
    option_if!(
        unless snapped.len() < 4
            || signed_area2(
                &snapped
                    .iter()
                    .copied()
                    .map(Point::as_array)
                    .collect::<Vec<_>>(),
            ) == 0.0 => snapped,
    )
}

fn snap_polygonal(value: &MultiPolygon, grid: snap::SnapGrid) -> MultiPolygon {
    MultiPolygon(
        crate::util::filter_map_collect(value.0.iter(), |polygon| {
            Some(Polygon {
                exterior: snap_ring(&polygon.exterior, grid)?,
                holes: polygon
                    .holes
                    .iter()
                    .filter_map(|ring| snap_ring(ring, grid))
                    .collect(),
            })
        }),
    )
}

/// Execute one deterministic snap-rounded polygonal boolean operation.
pub fn overlay(
    left: &MultiPolygon,
    right: &MultiPolygon,
    operation: BooleanOp,
) -> Result<OverlayResult, OverlayError> {
    let grid = snap::SnapGrid::for_polygonals(left, right)?;
    let snapped_left = snap_polygonal(left, grid);
    let snapped_right = snap_polygonal(right, grid);
    let geometry =
        if let Some(result) = rectangles::try_overlay(&snapped_left, &snapped_right, operation) {
            // Recognition proves closure, four distinct axis-aligned corners,
            // and no holes or self-intersections, so the general O(n^2)
            // checker is redundant on this common exact fast path.
            result?
        } else {
            let left_validity = is_valid_polygonal(left);
            reject_if!(!left_validity.valid =>
                OverlayError(format!(
                    "invalid left polygonal input: {}",
                    left_validity.reasons.join("; ")
                )));
            let right_validity = is_valid_polygonal(right);
            reject_if!(!right_validity.valid =>
                OverlayError(format!(
                    "invalid right polygonal input: {}",
                    right_validity.reasons.join("; ")
                )));
            let mut segments = polygon_segments(&snapped_left);
            segments.extend(polygon_segments(&snapped_right));
            let atomic = sweep::snap_rounded_atomic_segments(&segments, grid)?;
            faces::assemble(&atomic, &snapped_left, &snapped_right, operation, grid)?
        };
    let report = is_valid_polygonal(&geometry);
    reject_if!(!report.valid =>
        OverlayError(format!(
            "constructive overlay produced invalid topology: {}; geometry={geometry:?}",
            report.reasons.join("; "),
        )));
    let max_snap_motion = left
        .0
        .iter()
        .chain(&right.0)
        .flat_map(|polygon| std::iter::once(&polygon.exterior).chain(&polygon.holes))
        .flat_map(|ring| ring.iter().copied())
        .map(|point| grid.motion(point))
        .fold(0.0, f64::max);
    Ok(OverlayResult {
        geometry,
        max_snap_motion,
        snap_motion_bound: grid.motion_bound(),
        snap_step: grid.step(),
    })
}

#[cfg(test)]
mod tests;
