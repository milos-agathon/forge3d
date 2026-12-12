use crate::core::error::{OrError as _, value_error};
use super::super::*;

/// Internal scoped host-visible reservation for compile-time label depth
/// arrays. The returned object holds the authoritative tracker entry until
/// `close()` or garbage collection.
#[pyfunction]
#[pyo3(name = "_reserve_label_depth_host_allocation")]
pub(crate) fn reserve_label_depth_host_allocation_py(
    bytes: u64,
    label: &str,
) -> PyResult<crate::labels::py_bindings::PyLabelDepthHostAllocation> {
    let reservation = crate::labels::DepthHostAllocationReservation::reserve(bytes, label)?;
    Ok(crate::labels::py_bindings::PyLabelDepthHostAllocation { reservation })
}

/// CARTOGRAPHER-PRIME: bounded-optimal label declutter solve.
///
/// `candidates` is a list of `(label_id, candidate_index, (min_x, min_y,
/// max_x, max_y), weight, visible)` tuples. Returns `(placements,
/// optimality_gap, rationale)` where `placements` is a list of
/// `(label_id, candidate_index)` pairs sorted by label id, `optimality_gap`
/// is the certified gap versus the objective upper bound (honest — larger —
/// when the node budget was exhausted), and `rationale` is a
/// `LabelRationale` of typed decision records.
#[pyfunction]
#[pyo3(name = "declutter_optimal")]
#[pyo3(signature = (candidates, gap_tolerance = 0.02, node_budget = None, margin = 0.0))]
pub(crate) fn declutter_optimal_py(
    candidates: Vec<(u64, u32, (f32, f32, f32, f32), f64, bool)>,
    gap_tolerance: f64,
    node_budget: Option<u64>,
    margin: f32,
) -> PyResult<(
    Vec<(u64, u32)>,
    f64,
    crate::labels::py_bindings::PyLabelRationale,
)> {
    reject_if! {
        via PyValueError::new_err;
        !(0.0..=1.0).contains(&gap_tolerance) => "gap_tolerance must be within [0.0, 1.0]",
        !margin.is_finite() || margin < 0.0 => "margin must be finite and >= 0",
    }
    let solver_candidates: Vec<crate::labels::SolverCandidate> = candidates
        .iter()
        .map(|(label_id, candidate_index, bounds, weight, visible)| {
            crate::labels::SolverCandidate::try_new(
                *label_id,
                *candidate_index,
                [bounds.0, bounds.1, bounds.2, bounds.3],
                *weight,
                *visible,
            )
        })
        .collect::<Result<_, _>>().map_err(value_error)?;
    let config = crate::labels::DeclutterConfig {
        gap_tolerance,
        node_budget,
        margin,
        ..crate::labels::DeclutterConfig::default()
    };
    let outcome = crate::labels::declutter_optimal(&solver_candidates, &config)
        .map_err(value_error)?;
    Ok((
        outcome.placements,
        outcome.gap,
        crate::labels::py_bindings::PyLabelRationale {
            records: outcome.rationale,
        },
    ))
}

/// Generic native declutter entry point. The optimal algorithm is the typed,
/// certified surface; the dedicated `declutter_optimal` name remains as a
/// compatibility alias with the same inputs and outputs.
#[pyfunction]
#[pyo3(name = "declutter")]
#[pyo3(signature = (candidates, algorithm = "optimal", gap_tolerance = 0.02, node_budget = None, margin = 0.0))]
pub(crate) fn declutter_py(
    candidates: Vec<(u64, u32, (f32, f32, f32, f32), f64, bool)>,
    algorithm: &str,
    gap_tolerance: f64,
    node_budget: Option<u64>,
    margin: f32,
) -> PyResult<(
    Vec<(u64, u32)>,
    f64,
    crate::labels::py_bindings::PyLabelRationale,
)> {
    reject_if!(algorithm != "optimal" =>
        PyValueError::new_err(format!(
            "unsupported typed declutter algorithm {algorithm:?}; expected 'optimal'"
        )));
    declutter_optimal_py(candidates, gap_tolerance, node_budget, margin)
}

/// Arc-length point on a screen-space polyline `(x, y, depth)`.
/// Returns `(x, y, z)` with `z` linearly interpolated along the segment.
fn screen_path_sample(path: &[(f32, f32, f32)], distance: f32) -> Option<(f32, f32, f32)> {
    let mut traversed = 0.0f64;
    for segment in path.windows(2) {
        let (ax, ay, az) = segment[0];
        let (bx, by, bz) = segment[1];
        let length = ((bx - ax) as f64).hypot((by - ay) as f64);
        if length > 0.0 && traversed + length >= distance as f64 {
            let t = ((distance as f64 - traversed) / length) as f32;
            return Some((ax + (bx - ax) * t, ay + (by - ay) * t, az + (bz - az) * t));
        }
        traversed += length;
    }
    path.last().copied()
}

fn screen_path_length(path: &[(f32, f32, f32)]) -> f64 {
    path.windows(2)
        .map(|segment| {
            ((segment[1].0 - segment[0].0) as f64).hypot((segment[1].1 - segment[0].1) as f64)
        })
        .sum()
}

/// CARTOGRAPHER-PRIME: geometry-authority producer for line and curved
/// labels.
///
/// Lays the already-shaped `positioned_glyphs` stream (as emitted by
/// `text_shape().to_dict()["positioned_glyphs"]`) along a screen-space
/// `screen_path` polyline using the same arc-length placement math as
/// `compute_line_label_placement` / `layout_curved_text`, and returns a
/// `geometry_authority` payload in the exact shape `LabelPlan.compile`
/// validates: `{source, projection_authority, positioned_glyphs,
/// candidates}` where each candidate carries its own anchor, bounds, and
/// re-origined glyph stream. `arc_fractions` selects the candidate
/// positions along the path (defaults to center, quarter, three-quarter).
/// Returns `None` when the text cannot fit the path; raises `ValueError`
/// on malformed input. Pure function: no clock, no RNG, no global state.
#[pyfunction]
#[pyo3(name = "layout_label_candidates")]
#[pyo3(signature = (kind, label_id, text, screen_path, positioned_glyphs, font_size, arc_fractions = None, tracking = 0.0, ascent = None, descent = None))]
pub(crate) fn layout_label_candidates_py(
    py: Python<'_>,
    kind: &str,
    label_id: &str,
    text: &str,
    screen_path: Vec<(f32, f32, f32)>,
    positioned_glyphs: Vec<Py<PyDict>>,
    font_size: f32,
    arc_fractions: Option<Vec<f32>>,
    tracking: f32,
    ascent: Option<f32>,
    descent: Option<f32>,
) -> PyResult<Option<Py<PyDict>>> {
    reject_if! {
        via PyValueError::new_err;
        kind != "line" && kind != "curved" =>
            format!("layout_label_candidates kind must be 'line' or 'curved', got {kind:?}"),
        !font_size.is_finite() || font_size <= 0.0 => "font_size must be finite and > 0",
        !tracking.is_finite() => "tracking must be finite",
    }
    // Font line box in em units (ascent above, descent below the baseline).
    let line_box = match (ascent, descent) {
        (None, None) => None,
        (Some(ascent), Some(descent))
            if ascent.is_finite() && descent.is_finite() && ascent + descent > 0.0 =>
        {
            Some((ascent * font_size, descent * font_size))
        }
        _ => {
            return Err(PyValueError::new_err(
                "ascent and descent must be given together, finite, with a positive sum",
            ))
        }
    };
    reject_if!(for (x, y, z) in &screen_path; !x.is_finite() || !y.is_finite() || !z.is_finite() =>
            PyValueError::new_err("screen_path coordinates must be finite"));
    return_if!(screen_path.len() < 2 || text.is_empty() || positioned_glyphs.is_empty() => Ok(None));

    // Extract the required identity fields from the shaped glyph stream.
    struct GlyphIn {
        glyph_id: i64,
        font_index: i64,
        cluster: Option<i64>,
        line_index: Option<i64>,
        advance: Option<(f64, f64)>,
        has_outline: Option<bool>,
        unit_advance: f32,
        origin: (f32, f32),
    }
    let mut glyphs_in = Vec::with_capacity(positioned_glyphs.len());
    for item in &positioned_glyphs {
        let required_int = |key: &str| -> PyResult<i64> {
            let value = item.bind(py).get_item(key)?.ok_or_else(|| {
                PyValueError::new_err(format!("positioned_glyphs entries require integer {key}"))
            })?;
            value.extract::<i64>().map_err(|_| {
                PyValueError::new_err(format!(
                    "positioned_glyphs {key} must be a non-negative integer"
                ))
            })
        };
        let optional_int = |key: &str| -> PyResult<Option<i64>> {
            match item.bind(py).get_item(key)? {
                Some(value) => value.extract::<i64>().map(Some).map_err(|_| {
                    PyValueError::new_err(format!(
                        "positioned_glyphs {key} must be a non-negative integer"
                    ))
                }),
                None => Ok(None),
            }
        };
        let glyph_id = required_int("glyph_id")?;
        let font_index = required_int("font_index")?;
        let cluster = optional_int("cluster")?;
        let line_index = optional_int("line_index")?;
        reject_if! {
            glyph_id < 0
                || font_index < 0
                || cluster.is_some_and(|v| v < 0)
                || line_index.is_some_and(|v| v < 0) => PyValueError::new_err(
                "positioned_glyphs ids must be non-negative",
            ),
        }
        let advance = match item.bind(py).get_item("advance")? {
            Some(value) => {
                let pair = value.extract::<Vec<f64>>()
                    .or_value_error("positioned_glyphs advance must be a 2-sequence")?;
                reject_if!(pair.len() < 2 || !pair[0].is_finite() || !pair[1].is_finite() =>
                    PyValueError::new_err("positioned_glyphs advance must be a finite 2-sequence"));
                Some((pair[0], pair[1]))
            }
            None => None,
        };
        let has_outline = match item.bind(py).get_item("has_outline")? {
            Some(value) => Some(value.extract::<bool>()
                .or_value_error("positioned_glyphs has_outline must be a bool")?),
            None => None,
        };
        // The shaped stream is produced at size 1.0, so `advance` is the
        // unit-em advance; the device-pixel advance is `advance * font_size`.
        let unit_advance = match advance {
            Some((ax, _)) => ax as f32,
            None => 0.6,
        };
        reject_if!(!unit_advance.is_finite() || unit_advance < 0.0 =>
            PyValueError::new_err("positioned_glyphs advance must be non-negative"));
        let origin = match item.bind(py).get_item("origin")? {
            Some(value) => {
                let values = value.extract::<Vec<f32>>()?;
                reject_if!(values.len() != 2 =>
                    PyValueError::new_err("positioned_glyphs origin must be a 2-sequence"));
                let pair = (values[0], values[1]);
                reject_if!(!pair.0.is_finite() || !pair.1.is_finite() =>
                    PyValueError::new_err("positioned_glyphs origin must be finite"));
                pair
            }
            None => (
                glyphs_in
                    .iter()
                    .map(|glyph: &GlyphIn| glyph.unit_advance)
                    .sum(),
                0.0,
            ),
        };
        glyphs_in.push(GlyphIn {
            glyph_id,
            font_index,
            cluster,
            line_index,
            advance,
            has_outline,
            unit_advance,
            origin,
        });
    }

    let glyph_count = glyphs_in.len();
    let path_length = screen_path_length(&screen_path);
    let text_width = glyphs_in
        .iter()
        .map(|glyph| f64::from(glyph.unit_advance * font_size))
        .sum::<f64>()
        + f64::from(tracking * font_size)
            * glyphs_in
                .iter()
                .filter(|glyph| glyph.unit_advance > 0.0)
                .count()
                .saturating_sub(1) as f64;
    return_if!(!text_width.is_finite() || text_width <= 0.0 || path_length < text_width => Ok(None));

    let fractions = arc_fractions.unwrap_or_else(|| vec![0.5, 0.25, 0.75]);
    reject_if!(for fraction in &fractions;
        !fraction.is_finite() || !(0.0..=1.0).contains(fraction) =>
            PyValueError::new_err("arc_fractions must be finite values within [0.0, 1.0]"));

    // The visual glyph stream already owns bidi reordering. Canonicalize the
    // baseline traversal to an upright screen direction; never reverse glyphs.
    let (curved_path, reversed) = if kind == "curved" {
        let mut vertices: Vec<glam::Vec3> =
            crate::util::map_collect(screen_path.iter(), |(x, y, _z)| glam::Vec3::new(*x, 0.0, *y));
        let path = crate::labels::curved::SampledPath::from_polyline(&vertices);
        let reversed = path
            .sample_at_distance(path.total_length * 0.5)
            .is_some_and(|point| point.tangent.x < 0.0);
        apply_if!(reversed => vertices.reverse());
        (Some(crate::labels::curved::SampledPath::from_polyline(&vertices)), reversed)
    } else {
        (None, false)
    };
    let points2d: Vec<[f32; 2]> = screen_path.iter().map(|(x, y, _z)| [*x, *y]).collect();
    let pixel_advances: Vec<f32> =
        crate::util::map_collect(glyphs_in.iter(), |glyph| glyph.unit_advance * font_size);
    let tracking_px = tracking * font_size;

    let mut seen_offsets = std::collections::HashSet::new();
    let mut candidates_out: Vec<(f32, Vec<(f32, f32, f32)>)> = Vec::new();
    for fraction in &fractions {
        let max_start = (path_length - text_width).max(0.0) as f32;
        let traversal_fraction = if reversed { 1.0 - fraction } else { *fraction };
        let start_offset = (traversal_fraction * path_length as f32 - text_width as f32 * 0.5)
            .clamp(0.0, max_start);
        continue_if!(!seen_offsets.insert(start_offset.to_bits()));
        // Per-glyph `(x, y, rotation)` laid out by the authority math.
        let placed: Vec<(f32, f32, f32)> = if kind == "line" {
            // The line authority has no tracking parameter; fold it into the
            // inter-glyph spacing exactly as the curved authority does.
            let mut advances = pixel_advances.clone();
            for advance in advances.iter_mut().take(glyph_count.saturating_sub(1)) {
                *advance += tracking_px;
            }
            crate::labels::line_label::place_glyphs_along_path(
                &points2d,
                &advances,
                font_size,
                start_offset,
            )
            .iter()
            .map(|placement| {
                (
                    placement.screen_pos[0],
                    placement.screen_pos[1],
                    placement.rotation,
                )
            })
            .collect()
        } else {
            let path = curved_path.as_ref()
                .or_value_error("curved label candidate has no geometry path")?;
            crate::labels::curved::layout_positioned_curved_glyphs(
                path,
                &crate::util::map_vec(glyphs_in.iter(), |glyph| (glyph.origin, glyph.unit_advance)),
                font_size,
                tracking,
                start_offset,
            )
        };
        continue_if!(placed.len() != glyph_count);
        candidates_out.push((*fraction, placed));
    }
    return_if!(candidates_out.is_empty() => Ok(None));

    // Glyph origins follow the compositor contract shared with caller-supplied
    // authorities: em units relative to the candidate anchor (the compositor
    // draws each glyph at `anchor + origin * font_size`). `placed` holds
    // absolute screen positions, so rebase them on the candidate's anchor.
    // Curved placements already carry pen origins and shaping offsets. The
    // line authority returns advance centres, with tracking folded into spacing.
    let pen_origin = |(x, y, rotation): (f32, f32, f32), advance_px: f32, glyph_index: usize| {
        return_if!(kind == "curved" => (x, y));
        let sampled_advance = select_value!(glyph_index < glyph_count.saturating_sub(1) =>
            advance_px + tracking_px; otherwise advance_px);
        let half = sampled_advance * 0.5;
        (x - half * rotation.cos(), y - half * rotation.sin())
    };
    let emit_glyphs = |placed: &[(f32, f32, f32)],
                       anchor_x: f32,
                       anchor_y: f32|
     -> PyResult<Py<pyo3::types::PyList>> {
        let list = pyo3::types::PyList::empty_bound(py);
        for (glyph_index, ((glyph, (x, y, rotation)), advance_px)) in glyphs_in
            .iter()
            .zip(placed.iter())
            .zip(pixel_advances.iter())
            .enumerate()
        {
            let (pen_x, pen_y) = pen_origin((*x, *y, *rotation), *advance_px, glyph_index);
            let item = PyDict::new_bound(py);
            set_dict_fields!(item, glyph; glyph_id, font_index);
            apply_if! {
                let Some(cluster) = glyph.cluster => item.set_item("cluster", cluster)?,
                let Some(line_index) = glyph.line_index => item.set_item("line_index", line_index)?,
            }
            item.set_item(
                "origin",
                (
                    (pen_x - anchor_x) / font_size,
                    (pen_y - anchor_y) / font_size,
                ),
            )?;
            apply_if!(let Some((ax, ay)) = glyph.advance => item.set_item("advance", (ax, ay))?);
            item.set_item("rotation", rotation)?;
            item.set_item("scale", font_size)?;
            apply_if!(let Some(has_outline) = glyph.has_outline =>
                item.set_item("has_outline", has_outline)?);
            list.append(item)?;
        }
        Ok(list.unbind())
    };

    let pad = font_size * 0.5;
    let candidates = pyo3::types::PyList::empty_bound(py);
    let mut shared_glyphs: Option<Py<pyo3::types::PyList>> = None;
    for (index, (fraction, placed)) in candidates_out.iter().enumerate() {
        let anchor_distance = fraction * path_length as f32;
        let (anchor_x, anchor_y, anchor_z) = screen_path_sample(&screen_path, anchor_distance)
            .or_value_error("screen_path produced no anchor sample")?;
        let glyphs = emit_glyphs(placed, anchor_x, anchor_y)?;
        apply_if!(shared_glyphs.is_none() => shared_glyphs = Some(glyphs.clone_ref(py)));
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        );
        let mut candidate_pad = pad;
        if let Some((ascent_px, descent_px)) = line_box {
            // Reserve each glyph's rotated line box [pen, pen + advance] x
            // [-ascent, +descent] (screen y down) instead of the baseline
            // envelope, which cannot contain cap-height glyphs.
            candidate_pad = 0.0;
            for (glyph_index, (&(x, y, rotation), &advance_px)) in
                placed.iter().zip(pixel_advances.iter()).enumerate()
            {
                let (pen_x, pen_y) = pen_origin((x, y, rotation), advance_px, glyph_index);
                let (c, s) = (rotation.cos(), rotation.sin());
                for u in [0.0, advance_px] {
                    for v in [-ascent_px, descent_px] {
                        let (cx, cy) = (pen_x + u * c - v * s, pen_y + u * s + v * c);
                        min_x = min_x.min(cx);
                        min_y = min_y.min(cy);
                        max_x = max_x.max(cx);
                        max_y = max_y.max(cy);
                    }
                }
            }
        } else {
            for (x, y, rotation) in placed {
                if kind == "curved" {
                    // Rotating the reserved half-em square expands its screen
                    // half-extents by |cos(r)| + |sin(r)|. Use the largest glyph
                    // extent so the complete run retains its reserved font box.
                    candidate_pad =
                        candidate_pad.max(pad * (rotation.cos().abs() + rotation.sin().abs()));
                }
                min_x = min_x.min(*x);
                min_y = min_y.min(*y);
                max_x = max_x.max(*x);
                max_y = max_y.max(*y);
            }
        }
        let candidate = PyDict::new_bound(py);
        set_dict_fields!(candidate; items
            "candidate_id" => format!("{label_id}:authority-{index}"),
            "candidate_type" => "geometry_authority",
            "anchor" => (anchor_x, anchor_y, anchor_z),
            "bounds" => (
                    min_x - candidate_pad,
                    min_y - candidate_pad,
                    max_x + candidate_pad,
                    max_y + candidate_pad,
                ),
        );
        let details = PyDict::new_bound(py);
        details.set_item("arc_fraction", fraction)?;
        candidate.set_item("details", details)?;
        candidate.set_item("positioned_glyphs", glyphs)?;
        candidates.append(candidate)?;
    }

    let payload = PyDict::new_bound(py);
    set_dict_fields!(payload; items
        "source" => if kind == "curved" {
                "layout_curved_text"
            } else {
                "compute_line_label_placement"
            },
        "projection_authority" => "deterministic",
        "positioned_glyphs" => shared_glyphs
            .ok_or_else(|| PyValueError::new_err("label candidates have no positioned glyphs"))?,
    );
    payload.set_item("candidates", candidates)?;
    Ok(Some(payload.unbind()))
}

pub(crate) use crate::labels::py_text::{
    bake_msdf_atlas_py, bake_msdf_atlas_shaped_py, compiled_label_svg_path_py,
    rasterize_shaped_run_py, rasterize_svg_path_py,
    text_shape_py,
};
