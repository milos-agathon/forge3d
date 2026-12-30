//! Outline coverage from lyon non-zero fill tessellation. Pixel-square clipping
//! integrates triangle area analytically; no sample grid participates.
use crate::labels::{font::outline::command_points, positioned::PositionedOutline};
use lyon_path::{
    iterator::PathIterator,
    math::{Point, Translation},
};
use lyon_tessellation::{BuffersBuilder, FillOptions, FillTessellator, FillVertex, VertexBuffers};
use ndarray::Array2;
use std::{collections::BTreeMap, ops::Range};

type Position = [f64; 2];

fn clip_impl(
    polygon: &[Position],
    axis: usize,
    boundary: f64,
    greater: bool,
    stable_edges: bool,
) -> Vec<Position> {
    let mut output = Vec::with_capacity(polygon.len() + 1);
    let_or!(Some(mut previous) = polygon.last().copied() => return output);
    let inside = |point: Position| (point[axis] >= boundary) == greater;
    for &point in polygon {
        if inside(previous) != inside(point) {
            // Shared mesh edges must yield identical clipped endpoints in
            // either direction, so their internal boundaries cancel exactly.
            // Keep the original fill-only arithmetic for compatibility.
            let (from, to) = if stable_edges
                && (previous[0] > point[0] || (previous[0] == point[0] && previous[1] > point[1]))
            {
                (point, previous)
            } else {
                (previous, point)
            };
            let t = (boundary - from[axis]) / (to[axis] - from[axis]);
            let mut intersection = [0, 1].map(|i| from[i] + t * (to[i] - from[i]));
            intersection[axis] = boundary;
            output.push(intersection);
        }
        apply_if!(inside(point) => output.push(point));
        previous = point;
    }
    output
}

fn clip_strip(polygon: &[Position], axis: usize, pixel: usize, stable: bool) -> Vec<Position> {
    let start = pixel as f64;
    let lower = clip_impl(polygon, axis, start, true, stable);
    clip_impl(&lower, axis, start + 1.0, false, stable)
}

fn pixel_span(polygon: &[Position], axis: usize, extent: usize) -> Range<usize> {
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    for point in polygon {
        low = low.min(point[axis]);
        high = high.max(point[axis]);
    }
    // Float-to-usize casts saturate at zero for negative coordinates.
    (low.floor() as usize).min(extent)..(high.ceil() as usize).min(extent)
}

fn clipped_columns(
    triangle: &[Position; 3],
    width: usize,
    height: usize,
    stable: bool,
) -> impl Iterator<Item = (usize, Vec<Position>, Range<usize>)> + '_ {
    let rows = pixel_span(triangle, 1, height);
    let columns = if rows.is_empty() {
        0..0
    } else {
        pixel_span(triangle, 0, width)
    };
    columns.map(move |x| {
        // The first two clips of every pixel in a column are identical.
        // Bound its rows using those exact vertices, retaining x-then-y
        // arithmetic and the original triangle bounds even at the viewport.
        let column = clip_strip(triangle, 0, x, stable);
        let span = pixel_span(&column, 1, rows.end);
        (x, column, rows.start.max(span.start)..span.end)
    })
}

fn polygon_area(polygon: &[Position]) -> f64 {
    signed_polygon_area(polygon).abs()
}

fn signed_polygon_area(polygon: &[Position]) -> f64 {
    // Translation avoids cancellation at large screen coordinates.
    let_or!(Some(anchor) = polygon.first() => return 0.0);
    polygon
        .windows(2)
        .map(|edge| {
            (edge[0][0] - anchor[0]) * (edge[1][1] - anchor[1])
                - (edge[1][0] - anchor[0]) * (edge[0][1] - anchor[1])
        })
        .sum::<f64>()
        * 0.5
}

/// Exact union area of convex clipped polygons. Normalize winding and cancel
/// shared internal mesh edges first. Only surviving boundaries participate in
/// the analytic slab sweep; densely subdivided triangle interiors cost nothing
/// in that sweep. Positive winding integrates overlaps exactly once.
fn union_area(polygons: &[Vec<Position>]) -> f64 {
    return_if!(polygons.len() == 1 => polygon_area(&polygons[0]));
    let mut boundary: BTreeMap<[u64; 4], (Position, Position, isize)> = BTreeMap::new();
    for polygon in polygons {
        let orientation = select_value!(signed_polygon_area(polygon) >= 0.0 => 1; otherwise -1);
        for (index, &from) in polygon.iter().enumerate() {
            let to = polygon[(index + 1) % polygon.len()];
            if from[0] != to[0] {
                let (a, b, winding) = select_value!(from[0] < to[0] =>
                    (from, to, orientation); otherwise (to, from, -orientation));
                let bits = |v: f64| if v == 0.0 { 0 } else { v.to_bits() };
                let key = [bits(a[0]), bits(a[1]), bits(b[0]), bits(b[1])];
                boundary.entry(key).or_insert((a, b, 0)).2 += winding;
            }
        }
    }
    let edges: Vec<_> = boundary.into_values().filter(|edge| edge.2 != 0).collect();
    let mut cuts: Vec<_> = edges.iter().flat_map(|&(a, b, _)| [a[0], b[0]]).collect();
    let cross = |a: Position, b: Position| a[0] * b[1] - a[1] * b[0];
    for (index, &(a, b, _)) in edges.iter().enumerate() {
        let ab = [b[0] - a[0], b[1] - a[1]];
        for &(c, d, _) in &edges[index + 1..] {
            continue_if!(a[0].max(b[0]) <= c[0].min(d[0]) || c[0].max(d[0]) <= a[0].min(b[0]));
            let cd = [d[0] - c[0], d[1] - c[1]];
            let denominator = cross(ab, cd);
            continue_if!(denominator == 0.0);
            let ac = [c[0] - a[0], c[1] - a[1]];
            let t = cross(ac, cd) / denominator;
            let u = cross(ac, ab) / denominator;
            apply_if!(t > 0.0 && t < 1.0 && u > 0.0 && u < 1.0 => cuts.push(a[0] + t * ab[0]))
        }
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    let mut area = 0.0;
    for slab in cuts.windows(2) {
        let x = (slab[0] + slab[1]) * 0.5;
        let mut crossings = Vec::new();
        for &(from, to, winding) in &edges {
            if from[0] <= x && x < to[0] {
                let y = from[1] + (x - from[0]) * (to[1] - from[1]) / (to[0] - from[0]);
                crossings.push((y, winding));
            }
        }
        crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut length = 0.0;
        let mut winding = 0;
        let mut previous_y = 0.0;
        for (y, delta) in crossings {
            apply_if!(winding > 0 => length += y - previous_y);
            winding += delta;
            previous_y = y;
        }
        area += (slab[1] - slab[0]) * length;
    }
    area
}

pub fn rasterize_with_halo(
    outlines: &[PositionedOutline],
    width: usize,
    height: usize,
    origin: (f32, f32),
    halo_width: f32,
) -> Result<Array2<f32>, String> {
    reject_if!(!halo_width.is_finite() || halo_width < 0.0 =>
        "outline halo width must be finite and non-negative".to_owned());
    reject_if!(!origin.0.is_finite() || !origin.1.is_finite() =>
        "outline raster origin must be finite".to_owned());
    let mut output = Array2::<f64>::zeros((height, width));
    if width == 0 || height == 0 || outlines.is_empty() {
        return Ok(output.mapv(|value| value as f32));
    }
    let offset = Translation::new(origin.0, origin.1);
    let events: Vec<_> = outlines
        .iter()
        .flat_map(|outline| outline.path.iter())
        .transformed(&offset)
        .collect();
    let mut coordinate_scale = 1.0f32;
    for point in events.iter().copied().flat_map(command_points) {
        reject_if!(!point.x.is_finite() || !point.y.is_finite() =>
            "outline raster coordinates must be finite".to_owned());
        coordinate_scale = coordinate_scale.max(point.x.abs()).max(point.y.abs());
    }
    let mut geometry: VertexBuffers<Point, u32> = VertexBuffers::new();
    // Resolve curves to the representable precision of f32 screen coordinates.
    let options = FillOptions::default()
        .with_fill_rule(lyon_tessellation::FillRule::NonZero)
        .with_tolerance(coordinate_scale * f32::EPSILON);
    FillTessellator::new()
        .tessellate(
            events.iter().copied(),
            &options,
            &mut BuffersBuilder::new(&mut geometry, |vertex: FillVertex| vertex.position()),
        )
        .map_err(|error| format!("outline fill tessellation failed: {error:?}"))?;
    let mut stroke: VertexBuffers<Point, u32> = VertexBuffers::new();
    if halo_width > 0.0 {
        // Halos are composited into UNORM8 surfaces. Subdivide to half one
        // output quantum in display pixels, rather than generating sub-ULP
        // triangles whose union cannot affect the output at that precision.
        // The coordinate ULP remains the lower representability bound.
        let halo_tolerance = (0.5 / f32::from(u8::MAX)).max(coordinate_scale * f32::EPSILON);
        let stroke_options = lyon_tessellation::StrokeOptions::default()
            .with_line_width(halo_width * 2.0)
            .with_line_join(lyon_tessellation::LineJoin::Round)
            .with_tolerance(halo_tolerance);
        lyon_tessellation::StrokeTessellator::new()
            .tessellate(
                events.iter().copied(),
                &stroke_options,
                &mut BuffersBuilder::new(&mut stroke, |vertex: lyon_tessellation::StrokeVertex| {
                    vertex.position()
                }),
            )
            .map_err(|error| format!("outline halo tessellation failed: {error:?}"))?;
    }
    // Never re-tessellate overlapping triangle paths: that changes their union
    // near glyph intersections. Only partial pixels need polygon storage.
    let mut partial: BTreeMap<usize, Vec<Vec<Position>>> = BTreeMap::new();
    for (mesh_index, mesh) in [&geometry, &stroke].into_iter().enumerate() {
        for indices in mesh.indices.chunks_exact(3) {
            let triangle: [Position; 3] = std::array::from_fn(|i| {
                let point = mesh.vertices[indices[i] as usize];
                [f64::from(point.x), f64::from(point.y)]
            });
            let halo = halo_width > 0.0;
            for (x, column, rows) in clipped_columns(&triangle, width, height, halo) {
                for y in rows {
                    if halo && output[(y, x)] >= 1.0 {
                        continue;
                    }
                    let mut polygon = clip_strip(&column, 1, y, halo);
                    let area = polygon_area(&polygon);
                    if !halo {
                        output[(y, x)] += area;
                    } else if area >= 1.0 {
                        output[(y, x)] = 1.0;
                        partial.remove(&(y * width + x));
                    } else if area > 0.0 {
                        if mesh_index == 0 {
                            // Fill tessellation has non-overlapping
                            // interiors. Multiple pieces can cover a full
                            // pixel even when none does so alone.
                            output[(y, x)] += area;
                            exit_if!(output[(y, x)] >= 1.0 =>
                                partial.remove(&(y * width + x)); continue)
                        }
                        for point in &mut polygon {
                            point[0] -= x as f64;
                            point[1] -= y as f64;
                        }
                        partial.entry(y * width + x).or_default().push(polygon);
                    }
                }
            }
        }
    }
    for (pixel, polygons) in partial {
        output[(pixel / width, pixel % width)] = union_area(&polygons);
    }
    Ok(output.mapv(|value| value.clamp(0.0, 1.0) as f32))
}

#[cfg(test)]
mod tests {
    use super::{
        clip_impl, clip_strip, clipped_columns, polygon_area, rasterize_with_halo, union_area,
    };
    use crate::labels::positioned::PositionedOutline;
    use lyon_path::{math::point, Path};

    #[test]
    fn columns_preserve_clipped_area_without_scanning_the_bounding_box() {
        let diagonal = [[-7.25, -8.25], [71.5, 70.5], [71.5, 71.25]];
        for triangle in [
            diagonal,
            [[0.0, 0.0], [32.0, 32.0], [0.0, 32.0]],
            [[0.125, 31.0], [63.0, 31.000001], [63.0, 30.875]],
            [[65.0, 8.0], [65.5, 8.0], [65.0, 80.0]],
            [[1.0, -3.0], [63.0, -1.0], [32.5, 0.0]],
        ] {
            for stable in [false, true] {
                let mut actual = vec![0.0; 64 * 64];
                let mut visited = 0;
                for (x, column, rows) in clipped_columns(&triangle, 64, 64, stable) {
                    for y in rows {
                        visited += 1;
                        actual[y * 64 + x] = polygon_area(&clip_strip(&column, 1, y, stable));
                    }
                }
                if triangle == diagonal {
                    assert!((64..=192).contains(&visited), "{visited} pixel visits");
                }
                // Independent of the bounds, repeat all four original clips
                // at every pixel, including those skipped by the column walk.
                for (y, x) in crate::util::grid_indices(0..64, 0..64) {
                    let p = clip_impl(&triangle, 0, x as f64, true, stable);
                    let p = clip_impl(&p, 0, x as f64 + 1.0, false, stable);
                    let p = clip_impl(&p, 1, y as f64, true, stable);
                    let p = clip_impl(&p, 1, y as f64 + 1.0, false, stable);
                    assert_eq!(actual[y * 64 + x], polygon_area(&p), "pixel {x},{y}");
                }
            }
        }
    }

    #[test]
    fn clipped_triangle_union_integrates_overlap_once() {
        let a = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let b = vec![[0.0, 0.0], [1.0, 1.0], [1.0, 0.0]];
        assert_eq!(union_area(&[a.clone(), b.clone()]), 0.75);
        assert_eq!(union_area(&[a.clone(), a]), 0.5);
        assert_eq!(union_area(&[b.clone(), b]), 0.5);
    }
    #[test]
    fn analytic_coverage_is_deterministic_and_subpixel() {
        let mut builder = Path::builder();
        builder.begin(point(0.25, 0.25));
        builder.line_to(point(1.75, 0.25));
        builder.line_to(point(1.75, 1.75));
        builder.line_to(point(0.25, 1.75));
        builder.close();
        let outlines = [PositionedOutline {
            glyph_id: 1,
            font_index: 0,
            cluster: 0,
            line_index: 0,
            path: builder.build(),
        }];
        let first = rasterize_with_halo(&outlines, 3, 3, (0.0, 0.0), 0.0).unwrap();
        assert_eq!(
            first,
            rasterize_with_halo(&outlines, 3, 3, (0.0, 0.0), 0.0).unwrap()
        );
        assert!(first[(0, 0)] > 0.0 && first[(0, 0)] < 1.0);
        assert_eq!(first[(1, 1)], 0.5625);
        assert_eq!(first[(2, 2)], 0.0);
    }
    #[test]
    fn fractional_area_is_not_grid_quantized() {
        let mut builder = Path::builder();
        builder.begin(point(0.1, 0.2));
        builder.line_to(point(1.7, 0.2));
        builder.line_to(point(1.7, 1.8));
        builder.line_to(point(0.1, 1.8));
        builder.close();
        let outlines = [PositionedOutline {
            glyph_id: 1,
            font_index: 0,
            cluster: 0,
            line_index: 0,
            path: builder.build(),
        }];
        let result = rasterize_with_halo(&outlines, 3, 3, (0.0, 0.0), 0.0).unwrap();
        assert!((result[(0, 0)] - 0.72).abs() < f32::EPSILON);
        assert!((result[(1, 1)] - 0.56).abs() < f32::EPSILON);
    }
}
