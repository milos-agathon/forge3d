// src/overlay_layer.rs
// PyO3 overlay layer wrapper describing colormap-driven terrain overlays
// Exists to ferry overlay configuration from Python into the renderer core
// RELEVANT FILES: src/colormap1d.rs, src/terrain_render_params.rs, src/terrain_renderer.rs, tests/test_overlay_layer.py
#[cfg(feature = "extension-module")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "extension-module")]
use pyo3::prelude::*;

#[cfg(feature = "extension-module")]
#[derive(Clone)]
pub(crate) enum OverlaySource {
    Colormap {
        colormap: crate::colormap::colormap1d::Colormap1D,
    },
    Raster {
        lut: std::sync::Arc<crate::terrain::ColormapLUT>,
        gpu_generation: std::sync::Arc<crate::core::gpu::GpuGeneration>,
    },
}

#[cfg(feature = "extension-module")]
#[derive(Copy, Clone)]
pub(crate) enum OverlayBlendMode {
    Alpha,
    Add,
    Multiply,
}

#[cfg(feature = "extension-module")]
impl OverlayBlendMode {
    fn as_str(self) -> &'static str {
        match self {
            OverlayBlendMode::Alpha => "Alpha",
            OverlayBlendMode::Add => "Add",
            OverlayBlendMode::Multiply => "Multiply",
        }
    }
}

#[cfg(feature = "extension-module")]
fn parse_blend_mode(value: &str) -> PyResult<OverlayBlendMode> {
    match value.to_lowercase().as_str() {
        "alpha" => Ok(OverlayBlendMode::Alpha),
        "add" | "additive" => Ok(OverlayBlendMode::Add),
        "multiply" | "mul" => Ok(OverlayBlendMode::Multiply),
        other => Err(PyValueError::new_err(format!(
            "Unsupported blend_mode '{}'. Expected 'Alpha', 'Add', or 'Multiply'",
            other
        ))),
    }
}

/// Overlay layer configuration used by the terrain renderer.
#[cfg(feature = "extension-module")]
#[pyclass(module = "forge3d._forge3d", name = "OverlayLayer")]
#[derive(Clone)]
pub struct OverlayLayer {
    source: OverlaySource,
    strength: f32,
    offset: f32,
    domain: (f32, f32),
    blend_mode: OverlayBlendMode,
}

#[cfg(feature = "extension-module")]
#[pymethods]
impl OverlayLayer {
    /// Nearest-cell, display-sRGB RGBA colours in terrain UV space.
    #[staticmethod]
    #[pyo3(signature = (rgba, strength=1.0))]
    pub fn from_raster_rgba(rgba: numpy::PyReadonlyArray3<u8>, strength: f32) -> PyResult<Self> {
        if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
            return Err(PyValueError::new_err(
                "strength must be finite and in [0, 1]",
            ));
        }
        let array = rgba.as_array();
        let shape = array.shape();
        if shape[0] == 0 || shape[1] == 0 || shape[2] != 4 {
            return Err(PyValueError::new_err(
                "rgba must have nonempty shape (height, width, 4)",
            ));
        }
        let ctx = crate::core::gpu::try_ctx_generation()?;
        let width =
            u32::try_from(shape[1]).map_err(|_| PyValueError::new_err("rgba width exceeds u32"))?;
        let height = u32::try_from(shape[0])
            .map_err(|_| PyValueError::new_err("rgba height exceeds u32"))?;
        let data: Vec<u8> = array.iter().copied().collect();
        let lut = crate::terrain::ColormapLUT::new_raster_rgba(
            &ctx.device,
            &ctx.queue,
            width,
            height,
            &data,
        )
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        ctx.check_live()?;
        Ok(Self::from_raster_lut(lut, strength, ctx))
    }

    /// MapScene's categorical cells and display palette. Index 0 is nodata.
    #[staticmethod]
    #[pyo3(signature = (classes, palette, strength=1.0, *, mip_levels=None, streamed=false, temporal=false, previous=None))]
    fn _from_categorical_ids(
        classes: numpy::PyReadonlyArray2<u32>,
        palette: numpy::PyReadonlyArray2<u8>,
        strength: f32,
        mip_levels: Option<Vec<numpy::PyReadonlyArray2<u32>>>,
        streamed: bool,
        temporal: bool,
        previous: Option<PyRef<'_, crate::AovFrame>>,
    ) -> PyResult<Self> {
        use crate::core::resource_tracker::tracked_host_allocation;
        use crate::terrain::categorical_raster::{
            CategoricalHistory, CategoricalRaster, CATEGORICAL_HISTORY_VALID,
        };
        use pyo3::exceptions::PyRuntimeError;
        use sha2::{Digest, Sha256};

        if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
            return Err(PyValueError::new_err("strength must be finite and in [0, 1]"));
        }
        if (!temporal && previous.is_some()) || (temporal && streamed) {
            return Err(PyValueError::new_err(
                "categorical history requires temporal sampling of a resident raster",
            ));
        }
        if let Some(frame) = &previous {
            frame.check_gpu_generation()?;
        }
        let ctx = crate::core::gpu::try_ctx_generation()?;
        let palette = palette.as_array();
        let (entries, channels) = palette.dim();
        let limit = ctx.device.limits().max_texture_dimension_2d as usize;
        if channels != 4 || entries < 2 || entries > limit * limit
            || (temporal && entries > CATEGORICAL_HISTORY_VALID as usize)
            || palette.row(0).iter().any(|&channel| channel != 0)
        {
            return Err(PyValueError::new_err(
                "categorical palette must fit a device RGBA texture and start with transparent nodata",
            ));
        }
        let width = entries.min(limit);
        let height = entries.div_ceil(width);
        let byte_count = width * height * 4;
        let _memory = tracked_host_allocation(byte_count as u64, "terrain.categorical.palette")
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let mut colors = Vec::with_capacity(byte_count);
        colors.extend(palette.iter().copied());
        colors.resize(byte_count, 0);

        let mut content_hash = Sha256::new();
        content_hash.update(&colors);
        let levels = mip_levels.as_ref().map(|levels| {
            levels.iter().map(|level| level.as_array()).collect::<Vec<_>>()
        });
        let mut categorical = if streamed {
            CategoricalRaster::streamed(classes.as_array(), levels.as_deref(), entries, &mut content_hash)
        } else {
            CategoricalRaster::upload(
                &ctx.device, &ctx.queue, classes.as_array(), levels.as_deref(), entries, &mut content_hash,
            )
        }.map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let mut lut = crate::terrain::ColormapLUT::new_raster_rgba(
            &ctx.device, &ctx.queue, width as u32, height as u32, &colors,
        ).map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        lut.content_hash = content_hash.finalize().into();
        if temporal {
            categorical.history = Some(CategoricalHistory {
                previous: previous
                    .and_then(|frame| frame.categorical_history(&ctx.device, lut.content_hash)),
            });
        }
        lut.categorical = Some(categorical);
        ctx.check_live()?;
        Ok(Self::from_raster_lut(lut, strength, ctx))
    }

    /// Create an overlay sourced from a 1D colormap.
    #[staticmethod]
    #[pyo3(signature = (colormap, strength=1.0, offset=0.0, blend_mode="Alpha", domain=(0.0, 1.0)))]
    pub fn from_colormap1d(
        colormap: &crate::colormap::colormap1d::Colormap1D,
        strength: f32,
        offset: f32,
        blend_mode: &str,
        domain: (f32, f32),
    ) -> PyResult<Self> {
        if !strength.is_finite() || strength < 0.0 {
            return Err(PyValueError::new_err("strength must be finite and >= 0"));
        }
        if !offset.is_finite() {
            return Err(PyValueError::new_err("offset must be a finite value"));
        }
        if !domain.0.is_finite() || !domain.1.is_finite() {
            return Err(PyValueError::new_err("domain values must be finite floats"));
        }
        if domain.0 >= domain.1 {
            return Err(PyValueError::new_err("domain min must be < max"));
        }

        let blend = parse_blend_mode(blend_mode)?;
        colormap.gpu_generation.check_handle()?;

        Ok(Self {
            source: OverlaySource::Colormap {
                colormap: colormap.clone(),
            },
            strength,
            offset,
            domain,
            blend_mode: blend,
        })
    }

    /// Overlay strength multiplier.
    #[getter]
    pub fn strength(&self) -> f32 {
        self.strength
    }

    /// Overlay value offset applied before sampling.
    #[getter]
    pub fn offset(&self) -> f32 {
        self.offset
    }

    /// Overlay blend mode.
    #[getter]
    pub fn blend_mode(&self) -> &'static str {
        self.blend_mode.as_str()
    }

    /// Domain used when sampling the source colormap.
    #[getter]
    pub fn domain(&self) -> (f32, f32) {
        self.domain
    }

    /// Kind of overlay source.
    #[getter]
    pub fn kind(&self) -> &'static str {
        match &self.source {
            OverlaySource::Colormap { .. } => "Colormap1D",
            OverlaySource::Raster { lut, .. } if lut.categorical.is_some() => "CategoricalRaster",
            OverlaySource::Raster { .. } => "RasterRGBA",
        }
    }

    /// Return the backing colormap if available.
    #[getter]
    pub fn colormap(&self) -> Option<crate::colormap::colormap1d::Colormap1D> {
        match &self.source {
            OverlaySource::Colormap { colormap } => Some(colormap.clone()),
            OverlaySource::Raster { .. } => None,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "OverlayLayer(kind='{}', strength={:.3}, offset={:.3}, blend_mode='{}')",
            self.kind(),
            self.strength,
            self.offset,
            self.blend_mode.as_str()
        )
    }
}

#[cfg(feature = "extension-module")]
impl OverlayLayer {
    pub(crate) fn from_raster_lut(
        lut: crate::terrain::ColormapLUT,
        strength: f32,
        gpu_generation: std::sync::Arc<crate::core::gpu::GpuGeneration>,
    ) -> Self {
        Self {
            source: OverlaySource::Raster {
                lut: std::sync::Arc::new(lut),
                gpu_generation,
            },
            strength,
            offset: 0.0,
            domain: (0.0, 1.0),
            blend_mode: OverlayBlendMode::Alpha,
        }
    }

    pub(crate) fn check_gpu_generation(&self) -> crate::core::error::RenderResult<()> {
        match &self.source {
            OverlaySource::Colormap { colormap } => colormap.gpu_generation.check_handle(),
            OverlaySource::Raster { gpu_generation, .. } => gpu_generation.check_handle(),
        }
    }

    pub fn strength_value(&self) -> f32 {
        self.strength
    }

    pub fn domain_tuple(&self) -> (f32, f32) {
        self.domain
    }

    pub fn colormap_clone(&self) -> Option<crate::colormap::colormap1d::Colormap1D> {
        match &self.source {
            OverlaySource::Colormap { colormap } => Some(colormap.clone()),
            OverlaySource::Raster { .. } => None,
        }
    }

    pub(crate) fn raster_lut(&self) -> Option<std::sync::Arc<crate::terrain::ColormapLUT>> {
        match &self.source {
            OverlaySource::Raster { lut, .. } => Some(lut.clone()),
            _ => None,
        }
    }
}
