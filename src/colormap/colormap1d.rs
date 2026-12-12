// src/colormap1d.rs
// PyO3 colormap wrapper for height-based 1D lookup tables
// Exists to expose dynamic terrain colormaps to the Python API
// RELEVANT FILES: src/terrain/mod.rs, python/forge3d/__init__.py, tests/test_colormap1d.py, src/session.rs
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::{cmp::Ordering, sync::Arc};

#[pyclass(module = "forge3d._forge3d", name = "Colormap1D")]
#[derive(Clone)]
pub struct Colormap1D {
    pub(crate) gpu_generation: Arc<crate::core::gpu::GpuGeneration>,
    pub(crate) lut: Arc<crate::terrain::ColormapLUT>,
    pub(crate) domain: (f32, f32),
    pub(crate) stops: Vec<(f32, String)>,
}

#[pymethods]
impl Colormap1D {
    /// Create a colormap from color stops.
    ///
    /// Args:
    ///     stops: List of (value, color) tuples, color as "#RRGGBB"
    ///     domain: (min, max) value range
    ///     srgb: Decode stop colors as sRGB when sampling (correct: hex
    ///         colors are display-space). Defaults to False, which keeps the
    ///         legacy behavior of lighting display-space bytes as if they
    ///         were linear — existing goldens pin that output, so the
    ///         correct decode is opt-in until a major release flips it.
    #[staticmethod]
    #[pyo3(signature = (stops, domain, srgb=false))]
    pub fn from_stops(
        _py: Python<'_>,
        stops: Vec<(f32, String)>,
        domain: (f32, f32),
        srgb: bool,
    ) -> PyResult<Self> {
        reject_if! {
            via PyValueError::new_err;
            stops.is_empty() => "stops must not be empty",
            stops.len() < 2 => "stops must contain at least two entries",
            stops.iter().any(|(value, _)| !value.is_finite()) => "stop values must be finite numbers",
            !domain.0.is_finite() || !domain.1.is_finite() => "domain values must be finite",
            domain.0 >= domain.1 => "domain min must be < max",
        }

        let mut stops_sorted = stops.clone();
        stops_sorted.sort_by(|a, b| value_or!(a.0.partial_cmp(&b.0), ordering => Ordering::Equal));

        let colors: Vec<[u8; 4]> = stops_sorted
            .iter()
            .map(|(_, hex)| parse_html_color(hex))
            .collect::<PyResult<_>>()?;

        let resolution = 256usize;
        let lut_data = interpolate_colormap(&stops_sorted, &colors, domain, resolution)?;

        let ctx = crate::core::gpu::try_ctx_generation()?;
        let lut = crate::terrain::ColormapLUT::new_single_palette(
            &ctx.device,
            &ctx.queue,
            &ctx.adapter,
            &lut_data,
            srgb,
        )
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        ctx.check_live()?;

        Ok(Self {
            gpu_generation: ctx,
            lut: Arc::new(lut),
            domain,
            stops: stops_sorted,
        })
    }

    /// Get the domain (min, max).
    #[getter]
    pub fn domain(&self) -> (f32, f32) {
        self.domain
    }

    /// Python repr for debugging.
    fn __repr__(&self) -> String {
        let lut_refs = Arc::strong_count(&self.lut);
        format!(
            "Colormap1D(stops={}, domain=({:.3}, {:.3}), lut_refs={})",
            self.stops.len(),
            self.domain.0,
            self.domain.1,
            lut_refs
        )
    }
}

fn parse_html_color(hex: &str) -> PyResult<[u8; 4]> {
    let trimmed = hex.trim().trim_start_matches('#');
    reject_if!(trimmed.len() != 6 =>
        PyValueError::new_err(format!("HTML color must be #RRGGBB, got: #{}", trimmed)));
    let [r, g, b] = super::hex_rgb_channels(trimmed, 2)
        .map_err(|e| PyValueError::new_err(format!("Invalid hex color: {}", e)))?;
    Ok([r, g, b, 255])
}

fn interpolate_colormap(
    stops: &[(f32, String)],
    colors: &[[u8; 4]],
    domain: (f32, f32),
    resolution: usize,
) -> PyResult<Vec<u8>> {
    reject_if!(colors.len() != stops.len() =>
        PyRuntimeError::new_err("stops and colors must have the same length"));

    let mut data = Vec::with_capacity(resolution * 4);
    for i in 0..resolution {
        let t = i as f32 / (resolution - 1) as f32;
        let value = domain.0 + t * (domain.1 - domain.0);
        let color = interpolate_color_at_value(value, stops, colors);
        data.extend_from_slice(&color);
    }
    Ok(data)
}

fn interpolate_color_at_value(value: f32, stops: &[(f32, String)], colors: &[[u8; 4]]) -> [u8; 4] {
    super::interpolate_color_stops(
        stops,
        value,
        |index| colors[index],
        |left, right, weight| {
            std::array::from_fn(|channel| lerp_u8(left[channel], right[channel], weight))
        },
    )
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let a_f = a as f32;
    let b_f = b as f32;
    (a_f + (b_f - a_f) * t.clamp(0.0, 1.0))
        .round()
        .clamp(0.0, 255.0) as u8
}
