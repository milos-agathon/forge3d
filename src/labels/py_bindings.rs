// src/labels/py_bindings.rs
// PyO3 bindings for label style types (P2.3) and the CARTOGRAPHER-PRIME
// optimal-declutter rationale.
// Exposes LabelStyle, LabelFlags, and LabelRationale to Python

use pyo3::prelude::*;

use pyo3::types::PyDict;

use super::{optimal::RationaleRecord, types::{LabelFlags, LabelStyle}};

/// Internal scoped reservation used by `_DepthOcclusionSampler`. It is not
/// re-exported from the public `forge3d` package.
#[pyclass(module = "forge3d._forge3d", name = "_LabelDepthHostAllocation")]
pub struct PyLabelDepthHostAllocation {
    pub(crate) reservation: super::optimal::DepthHostAllocationReservation,
}

#[pymethods]
impl PyLabelDepthHostAllocation {
    #[getter]
    fn bytes(&self) -> u64 {
        self.reservation.bytes()
    }

    #[getter]
    fn active(&self) -> bool {
        self.reservation.is_active()
    }

    /// Release now; returns true exactly once.
    fn close(&mut self) -> bool {
        self.reservation.release()
    }

    fn __repr__(&self) -> String {
        format!(
            "_LabelDepthHostAllocation(bytes={}, active={})",
            self.reservation.bytes(),
            self.reservation.is_active()
        )
    }
}

/// Python wrapper for LabelFlags.
#[pyclass(get_all, set_all, module = "forge3d._forge3d", name = "LabelFlags")]
#[derive(Clone)]
pub struct PyLabelFlags {
    pub underline: bool,
    pub small_caps: bool,
    pub leader: bool,
}

#[pymethods]
impl PyLabelFlags {
    #[new]
    #[pyo3(signature = (underline=false, small_caps=false, leader=false))]
    fn new(underline: bool, small_caps: bool, leader: bool) -> Self {
        Self {
            underline,
            small_caps,
            leader,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "LabelFlags(underline={}, small_caps={}, leader={})",
            self.underline, self.small_caps, self.leader
        )
    }
}

impl From<LabelFlags> for PyLabelFlags {
    fn from(f: LabelFlags) -> Self {
        record_fields!(Self; (from f; underline, small_caps, leader))
    }
}

impl From<&PyLabelFlags> for LabelFlags {
    fn from(f: &PyLabelFlags) -> Self {
        record_fields!(Self; (from f; underline, small_caps, leader))
    }
}

/// Python wrapper for LabelStyle.
#[pyclass(get_all, set_all, module = "forge3d._forge3d", name = "LabelStyle")]
#[derive(Clone)]
pub struct PyLabelStyle {
    pub size: f32,
    pub color: (f32, f32, f32, f32),
    pub halo_color: (f32, f32, f32, f32),
    pub halo_width: f32,
    pub priority: i32,
    pub min_depth: f32,
    pub max_depth: f32,
    pub depth_fade: f32,
    pub min_zoom: f32,
    pub max_zoom: f32,
    pub rotation: f32,
    pub offset: (f32, f32),
    pub flags: PyLabelFlags,
    pub horizon_fade_angle: f32,
}

#[pymethods]
impl PyLabelStyle {
    #[new]
    #[pyo3(signature = (
        size = 14.0,
        color = (0.1, 0.1, 0.1, 1.0),
        halo_color = (1.0, 1.0, 1.0, 0.8),
        halo_width = 1.5,
        priority = 0,
        min_depth = 0.0,
        max_depth = 1.0,
        depth_fade = 0.0,
        min_zoom = 0.0,
        max_zoom = 3.4028235e38,
        rotation = 0.0,
        offset = (0.0, 0.0),
        flags = None,
        horizon_fade_angle = 5.0,
    ))]
    #[allow(clippy::too_many_arguments)] // PyO3 constructor requires flat kwargs
    fn new(
        size: f32,
        color: (f32, f32, f32, f32),
        halo_color: (f32, f32, f32, f32),
        halo_width: f32,
        priority: i32,
        min_depth: f32,
        max_depth: f32,
        depth_fade: f32,
        min_zoom: f32,
        max_zoom: f32,
        rotation: f32,
        offset: (f32, f32),
        flags: Option<PyLabelFlags>,
        horizon_fade_angle: f32,
    ) -> Self {
        Self {
            size,
            color,
            halo_color,
            halo_width,
            priority,
            min_depth,
            max_depth,
            depth_fade,
            min_zoom,
            max_zoom,
            rotation,
            offset,
            flags: flags.unwrap_or_else(|| PyLabelFlags::new(false, false, false)),
            horizon_fade_angle,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "LabelStyle(size={}, color={:?}, priority={}, halo_width={})",
            self.size, self.color, self.priority, self.halo_width
        )
    }
}

impl From<LabelStyle> for PyLabelStyle {
    fn from(s: LabelStyle) -> Self {
        record_fields! { Self;
            (fields
                size: s.size,
                color: (s.color[0], s.color[1], s.color[2], s.color[3]),
                halo_color: (
                    s.halo_color[0],
                    s.halo_color[1],
                    s.halo_color[2],
                    s.halo_color[3],
                ),
            )
            (from s; halo_width, priority, min_depth, max_depth, depth_fade, min_zoom, max_zoom, rotation)
            (fields
                offset: (s.offset[0], s.offset[1]),
                flags: PyLabelFlags::from(s.flags),
                horizon_fade_angle: s.horizon_fade_angle,
            )
        }
    }
}

impl From<&PyLabelStyle> for LabelStyle {
    fn from(s: &PyLabelStyle) -> Self {
        record_fields! { Self;
            (fields
                size: s.size,
                color: [s.color.0, s.color.1, s.color.2, s.color.3],
                halo_color: [
                    s.halo_color.0,
                    s.halo_color.1,
                    s.halo_color.2,
                    s.halo_color.3,
                ],
            )
            (from s; halo_width, priority, min_depth, max_depth, depth_fade, min_zoom, max_zoom, rotation)
            (fields
                offset: [s.offset.0, s.offset.1],
                flags: LabelFlags::from(&s.flags),
                horizon_fade_angle: s.horizon_fade_angle,
            )
        }
    }
}

/// Overlap resolution for quantized areas: quantized-square units -> px^2.
const AREA_SCALE: f64 = super::optimal::COORD_SCALE * super::optimal::COORD_SCALE;

fn conflict_to_dict(py: Python<'_>, entry: &(u64, u32, i128)) -> PyResult<Py<PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("label_id", entry.0)?;
    d.set_item("candidate_index", entry.1)?;
    d.set_item("overlap_area_px", entry.2 as f64 / AREA_SCALE)?;
    Ok(d.unbind())
}

fn conflicts_to_text(entries: &[(u64, u32, i128)]) -> String {
    crate::util::map_vec(entries.iter(), |(label_id, candidate_index, area_q)| {
        format!(
            "label {} candidate {} (overlap {:.2} px^2)",
            label_id,
            candidate_index,
            *area_q as f64 / AREA_SCALE
        )
    })
        .join(", ")
}

/// Grounded rationale for a bounded-optimal declutter solve.
///
/// Holds the typed decision records emitted by the solver; every rendered
/// line derives solely from these records (never a post-hoc narrative).
#[pyclass(module = "forge3d._forge3d", name = "LabelRationale")]
#[derive(Clone)]
pub struct PyLabelRationale {
    pub(crate) records: Vec<RationaleRecord>,
}

#[pymethods]
impl PyLabelRationale {
    /// Typed decision records as a list of dicts (each with a "kind" key).
    fn records(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        let weight_scale = super::optimal::WEIGHT_SCALE;
        crate::util::map_collect(self.records.iter(), |record| {
            let d = PyDict::new_bound(py);
            match record {
                RationaleRecord::Placed {
                    label_id,
                    candidate_index,
                    weight_q,
                    displaced,
                } => {
                    d.set_item("kind", "placed")?;
                    set_dict_fields!(d; label_id, candidate_index);
                    set_dict_fields!(d; items
                        "weight" => *weight_q as f64 / weight_scale,
                        "displaced" => displaced
                            .iter()
                            .map(|entry| conflict_to_dict(py, entry))
                            .collect::<PyResult<Vec<_>>>()?,
                    );
                }
                RationaleRecord::Dropped {
                    label_id,
                    candidate_index,
                    weight_q,
                    priority_lost,
                    blocking,
                } => {
                    d.set_item("kind", "dropped")?;
                    set_dict_fields!(d; label_id, candidate_index);
                    set_dict_fields!(d; items
                        "weight" => *weight_q as f64 / weight_scale,
                        "priority_lost" => priority_lost,
                        "blocking" => blocking
                            .iter()
                            .map(|entry| conflict_to_dict(py, entry))
                            .collect::<PyResult<Vec<_>>>()?,
                    );
                }
                RationaleRecord::VisibilityFilteredCandidate {
                    label_id,
                    candidate_index,
                } => {
                    d.set_item("kind", "visibility_filtered_candidate")?;
                    set_dict_fields!(d; label_id, candidate_index);
                }
                RationaleRecord::Solver {
                    nodes_explored,
                    certified,
                    budget_exhausted,
                    objective_q,
                    upper_bound_q,
                    gap,
                    gap_tolerance,
                } => {
                    d.set_item("kind", "solver")?;
                    set_dict_fields!(d; nodes_explored, certified, budget_exhausted);
                    d.set_item("objective", *objective_q as f64 / weight_scale)?;
                    d.set_item("upper_bound", *upper_bound_q as f64 / weight_scale)?;
                    set_dict_fields!(d; gap, gap_tolerance);
                }
            }
            Ok(d.unbind())
        })
    }

    /// Human-readable lines derived purely from the recorded decisions.
    fn render(&self) -> Vec<String> {
        self.records
            .iter()
            .map(|record| match record {
                RationaleRecord::Placed {
                    label_id,
                    candidate_index,
                    weight_q,
                    displaced,
                } => {
                    let mut line = format!(
                        "placed label {} at candidate {} (weight {:.3})",
                        label_id,
                        candidate_index,
                        *weight_q as f64 / super::optimal::WEIGHT_SCALE
                    );
                    if !displaced.is_empty() {
                        line.push_str("; displaced ");
                        line.push_str(&conflicts_to_text(displaced));
                    }
                    line
                }
                RationaleRecord::Dropped {
                    label_id,
                    candidate_index,
                    priority_lost,
                    blocking,
                    ..
                } => format!(
                    "dropped label {} candidate {} ({}): blocked by {}",
                    label_id,
                    candidate_index,
                    if *priority_lost { "priority_lost" } else { "collision" },
                    conflicts_to_text(blocking)
                ),
                RationaleRecord::VisibilityFilteredCandidate {
                    label_id,
                    candidate_index,
                } => format!(
                    "label {} candidate {} excluded by the caller-supplied visibility gate",
                    label_id, candidate_index
                ),
                RationaleRecord::Solver {
                    nodes_explored,
                    certified,
                    budget_exhausted,
                    objective_q,
                    upper_bound_q,
                    gap,
                    gap_tolerance,
                } => format!(
                    "solver: {} nodes explored, certified={}, budget_exhausted={}, objective={:.3}, upper_bound={:.3}, gap={:.6} (tolerance {:.6})",
                    nodes_explored,
                    certified,
                    budget_exhausted,
                    *objective_q as f64 / super::optimal::WEIGHT_SCALE,
                    *upper_bound_q as f64 / super::optimal::WEIGHT_SCALE,
                    gap,
                    gap_tolerance
                ),
            })
            .collect()
    }

    fn __len__(&self) -> usize {
        self.records.len()
    }

    fn __repr__(&self) -> String {
        format!("LabelRationale({} records)", self.records.len())
    }
}
