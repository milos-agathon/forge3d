//! Constructive polygon validity checks using the exact sweep predicates.

use super::faces::{locate_in_ring, Location};
use super::sweep::segment_intersections;
use super::{ring_segments, MultiPolygon, Point, Ring, Segment};
use crate::geometry::exact::predicates::signed_area2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidityReport {
    pub valid: bool,
    pub reasons: Vec<String>,
}

fn check_ring(ring: &Ring, label: &str, reasons: &mut Vec<String>) {
    exit_if!(ring.len() < 4 =>
        reasons.push(format!("{label} has fewer than four coordinates")); return);
    apply_if!(ring.first() != ring.last() => reasons.push(format!("{label} is not closed")));
    exit_if!(ring.iter().any(|point| !point.is_finite()) =>
        reasons.push(format!("{label} contains NaN or infinity")); return);
    apply_if! {
        ring.windows(2).any(|pair| pair[0] == pair[1]) =>
            reasons.push(format!("{label} has a zero-length edge")),
        signed_area2(
            &ring
                .iter()
                .copied()
                .map(Point::as_array)
                .collect::<Vec<_>>(),
        ) == 0.0 => reasons.push(format!("{label} has zero signed area")),
    }
    let segments: Vec<_> = ring_segments(ring).collect();
    for left in 0..segments.len() {
        for right in (left + 1)..segments.len() {
            let adjacent = right == left + 1 || (left == 0 && right + 1 == segments.len());
            if !adjacent && !segment_intersections(segments[left], segments[right]).is_empty() {
                reasons.push(format!("{label} self-intersects"));
                return;
            }
        }
    }
}

fn rings_have_intersection(
    left: &Ring,
    right: &Ring,
    accepts: impl Fn(Segment, Segment, &[Point]) -> bool,
) -> bool {
    ring_segments(left).any(|left_segment| {
        ring_segments(right).any(|right_segment| {
            let intersections = segment_intersections(left_segment, right_segment);
            accepts(left_segment, right_segment, &intersections)
        })
    })
}

fn rings_intersect(left: &Ring, right: &Ring) -> bool {
    rings_have_intersection(left, right, |_, _, points| !points.is_empty())
}

fn rings_cross_or_overlap(left: &Ring, right: &Ring) -> bool {
    rings_have_intersection(left, right, |left, right, intersections| {
        // Collinear boundary sharing is not an interior overlap.  It is
        // required for canonical antimeridian pieces, whose +/-180 seam
        // becomes one shared segment when aligned onto a common sheet.
        return_if!(intersections.len() > 1 => false);
        intersections.first().is_some_and(|point| {
            let left_endpoint = *point == left.start || *point == left.end;
            let right_endpoint = *point == right.start || *point == right.end;
            !(left_endpoint && right_endpoint)
        })
    })
}

fn sample(ring: &Ring) -> Option<Point> {
    ring.first().copied()
}

/// Check closure, self-intersections, shell/hole containment, and component
/// overlap using the same exact predicates as overlay.
pub fn is_valid_polygonal(value: &MultiPolygon) -> ValidityReport {
    let mut reasons = Vec::new();
    for (polygon_index, polygon) in value.0.iter().enumerate() {
        check_ring(
            &polygon.exterior,
            &format!("polygon {polygon_index} exterior"),
            &mut reasons,
        );
        for (hole_index, hole) in polygon.holes.iter().enumerate() {
            check_ring(
                hole,
                &format!("polygon {polygon_index} hole {hole_index}"),
                &mut reasons,
            );
            apply_if! {
                rings_intersect(&polygon.exterior, hole)
                    || sample(hole)
                        .map(|point| locate_in_ring(point, &polygon.exterior) != Location::Inside)
                        .unwrap_or(true) => reasons.push(format!(
                    "polygon {polygon_index} hole {hole_index} is not strictly inside its shell"
                )),
            }
        }
        for left in 0..polygon.holes.len() {
            for right in (left + 1)..polygon.holes.len() {
                apply_if! {
                    rings_intersect(&polygon.holes[left], &polygon.holes[right])
                        || sample(&polygon.holes[left])
                            .map(|point| {
                                locate_in_ring(point, &polygon.holes[right]) != Location::Outside
                            })
                            .unwrap_or(false)
                        || sample(&polygon.holes[right])
                            .map(|point| {
                                locate_in_ring(point, &polygon.holes[left]) != Location::Outside
                            })
                            .unwrap_or(false) => reasons.push(format!(
                        "polygon {polygon_index} holes {left} and {right} overlap"
                    )),
                }
            }
        }
    }
    for left in 0..value.0.len() {
        for right in (left + 1)..value.0.len() {
            let a = &value.0[left].exterior;
            let b = &value.0[right].exterior;
            apply_if!(rings_cross_or_overlap(a, b)
                || a.iter()
                    .any(|point| locate_in_ring(*point, b) == Location::Inside)
                || b.iter()
                    .any(|point| locate_in_ring(*point, a) == Location::Inside) =>
                reasons.push(format!("polygon components {left} and {right} overlap")));
        }
    }
    ValidityReport {
        valid: reasons.is_empty(),
        reasons,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::overlay::Polygon;

    #[test]
    fn checker_rejects_bowtie_and_orphan_hole() {
        let bowtie = MultiPolygon(vec![Polygon {
            exterior: vec![
                Point::new(0.0, 0.0),
                Point::new(2.0, 2.0),
                Point::new(0.0, 2.0),
                Point::new(2.0, 0.0),
                Point::new(0.0, 0.0),
            ],
            holes: Vec::new(),
        }]);
        assert!(!is_valid_polygonal(&bowtie).valid);

        let orphan = MultiPolygon(vec![Polygon {
            exterior: vec![
                Point::new(0.0, 0.0),
                Point::new(1.0, 0.0),
                Point::new(1.0, 1.0),
                Point::new(0.0, 1.0),
                Point::new(0.0, 0.0),
            ],
            holes: vec![vec![
                Point::new(2.0, 2.0),
                Point::new(3.0, 2.0),
                Point::new(3.0, 3.0),
                Point::new(2.0, 3.0),
                Point::new(2.0, 2.0),
            ]],
        }]);
        assert!(!is_valid_polygonal(&orphan).valid);
    }
}
