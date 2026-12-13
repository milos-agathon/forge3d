//! Construct boundary rings and assign holes from snap-rounded atomic edges.

use std::{cmp::Ordering, collections::BTreeMap};

use super::snap::SnapGrid;
use super::{ring_segments, BooleanOp, MultiPolygon, OverlayError, Point, PointKey, Ring, Segment};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Location {
    Outside,
    Inside,
    Boundary,
}

pub(crate) fn locate_in_ring(point: Point, ring: &Ring) -> Location {
    let mut winding = 0i32;
    for segment in ring_segments(ring) {
        return_if!(segment.contains(point) => Location::Boundary);
        if segment.start.y <= point.y && segment.end.y > point.y {
            apply_if!(segment.orientation(point) == Ordering::Greater => winding += 1)
        } else if segment.start.y > point.y
            && segment.end.y <= point.y
            && segment.orientation(point) == Ordering::Less
        {
            winding -= 1;
        }
    }
    select_value!(winding == 0 => Location::Outside; otherwise Location::Inside)
}

pub(crate) fn locate(point: Point, polygonal: &MultiPolygon) -> Location {
    for polygon in &polygonal.0 {
        match locate_in_ring(point, &polygon.exterior) {
            Location::Outside => continue,
            Location::Boundary => return Location::Boundary,
            Location::Inside => {
                let mut in_hole = false;
                for hole in &polygon.holes {
                    match locate_in_ring(point, hole) {
                        Location::Boundary => return Location::Boundary,
                        Location::Inside => {
                            in_hole = true;
                            break;
                        }
                        Location::Outside => {}
                    }
                }
                return_if!(!in_hole => Location::Inside);
            }
        }
    }
    Location::Outside
}

fn membership(point: Point, polygonal: &MultiPolygon) -> bool {
    locate(point, polygonal) == Location::Inside
}

fn oriented_boundary_edges(
    atomic: &[Segment],
    left: &MultiPolygon,
    right: &MultiPolygon,
    operation: BooleanOp,
    grid: SnapGrid,
) -> Vec<Segment> {
    let mut unique = BTreeMap::new();
    for segment in atomic.iter().copied() {
        unique
            .entry(segment.undirected_key(PointKey::of))
            .or_insert(segment);
    }
    let mut boundary = Vec::new();
    for segment in unique.into_values() {
        let dx = segment.end.x - segment.start.x;
        let dy = segment.end.y - segment.start.y;
        let length = dx.hypot(dy);
        continue_if!(length == 0.0);
        let midpoint = Point::new(
            (segment.start.x + segment.end.x) * 0.5,
            (segment.start.y + segment.end.y) * 0.5,
        );
        // Stay inside the hot pixel while moving far enough that both sample
        // coordinates survive binary64 rounding even on diagonal edges.
        let offset = grid.step() * 0.45;
        let normal = Point::new(-dy / length * offset, dx / length * offset);
        let left_sample = Point::new(midpoint.x + normal.x, midpoint.y + normal.y);
        let right_sample = Point::new(midpoint.x - normal.x, midpoint.y - normal.y);
        repeat_calls! { bind [method operation => evaluate];
            result_left => (membership(left_sample, left), membership(left_sample, right)),
            result_right => (membership(right_sample, left), membership(right_sample, right)),
        };
        apply_if!(result_left != result_right =>
            boundary.push(if result_left {
                segment
            } else {
                Segment {
                    start: segment.end,
                    end: segment.start,
                }
            }));
    }
    boundary.sort_by(|a, b| {
        PointKey::of(a.start)
            .cmp(&PointKey::of(b.start))
            .then_with(|| PointKey::of(a.end).cmp(&PointKey::of(b.end)))
    });
    boundary
}

pub(crate) fn assemble(
    atomic: &[Segment],
    left: &MultiPolygon,
    right: &MultiPolygon,
    operation: BooleanOp,
    grid: SnapGrid,
) -> Result<MultiPolygon, OverlayError> {
    super::rings::build_polygonal(super::rings::stitch(&oriented_boundary_edges(
        atomic, left, right, operation, grid,
    ))?)
}
