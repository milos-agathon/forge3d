//! Conservative bounds for distance queries on color-ordered outlines.

use super::edge::Edge;
use lyon_path::math::Point;

// Test consecutive segments together. Preserve outline order so a closest-
// distance tie still selects the same tangent and the same channel.
pub(super) struct EdgeBlock<'a> {
    pub(super) edges: &'a [Edge],
    lower: Point,
    upper: Point,
    colors: u8,
}

pub(super) fn edge_blocks(edges: &[Edge]) -> Vec<EdgeBlock<'_>> {
    edges
        .chunks(16)
        .map(|edges| {
            let mut lower = Point::new(f32::INFINITY, f32::INFINITY);
            let mut upper = Point::new(f32::NEG_INFINITY, f32::NEG_INFINITY);
            let mut colors = 0;
            for edge in edges {
                colors |= edge.color;
                // Include the rounded endpoint of from + (to - from) * t
                // as well as both literal endpoints used by edge_distance.
                for p in [edge.from, edge.to, edge.from + (edge.to - edge.from)] {
                    lower.x = lower.x.min(p.x);
                    lower.y = lower.y.min(p.y);
                    upper.x = upper.x.max(p.x);
                    upper.y = upper.y.max(p.y);
                }
            }
            EdgeBlock {
                edges,
                lower,
                upper,
                colors,
            }
        })
        .collect()
}

impl EdgeBlock<'_> {
    // Every segment projection lies within the box. A single axis can
    // rule out the whole block without evaluating a Euclidean distance.
    pub(super) fn beyond(&self, p: Point, radius: f32) -> bool {
        // Leave a few ulps for the platform hypot implementation.
        let radius = radius * (1.0 + 4.0 * f32::EPSILON);
        self.lower.x - p.x > radius
            || p.x - self.upper.x > radius
            || self.lower.y - p.y > radius
            || p.y - self.upper.y > radius
    }

    pub(super) fn outside_channels(&self, p: Point, nearest: f32, distances: [f32; 3]) -> bool {
        let mut radius = nearest;
        for (i, d) in distances.into_iter().enumerate() {
            if self.colors & (1 << i) != 0 {
                radius = radius.max(d);
            }
        }
        self.beyond(p, radius)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::labels::msdf::distance::edge_distance;

    #[test]
    fn pruning_preserves_ties_and_only_excludes_unreachable_channels() {
        let edges = [Edge {
            from: Point::new(0.0, 0.0),
            to: Point::new(4.0, 0.0),
            color: 3,
            winding: 1.0,
        }; 16];
        let block = &edge_blocks(&edges)[0];
        let point = Point::new(2.0, 5.0);
        assert!(block.outside_channels(point, 1.0, [2.0, 4.0, f32::INFINITY]));
        assert!(!block.outside_channels(point, 1.0, [2.0, 5.0, 1.0]));
        assert!(!block.outside_channels(point, 1.0, [f32::INFINITY, 4.0, 1.0]));
        assert!(!block.outside_channels(point, 5.0, [2.0, 4.0, 1.0]));
    }

    #[test]
    fn bound_includes_rounded_interpolation_and_degenerate_edges() {
        for (start, end) in [
            (0.0, 0.0),
            (2.0, 9.0),
            (16_777_216.0, -0.5),
            (-1.0, 8_388_608.0),
        ] {
            let edges = [Edge {
                from: Point::new(start, 9.0),
                to: Point::new(end, 9.0),
                color: 5,
                winding: -1.0,
            }];
            let block = &edge_blocks(&edges)[0];
            for x in [-5.0, -0.5, 0.0, 1.0, 5.0, 21.25, 16_777_218.0] {
                for y in [0.0, 9.0, 10.0] {
                    let p = Point::new(x, y);
                    let d = edge_distance(p, edges[0]).true_distance.abs();
                    assert!(!block.beyond(p, d));
                }
            }
        }
    }
}
