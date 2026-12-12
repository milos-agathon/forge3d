//! P3: PyO3 bindings for COG streaming.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::{collections::HashMap, path::PathBuf, sync::Arc};

use super::cog_reader::CogHeightReader;

/// Python wrapper for COG dataset.
#[pyclass(module = "forge3d._forge3d", name = "CogDataset")]
pub struct PyCogDataset {
    reader: Arc<CogHeightReader>,
    _runtime: Arc<tokio::runtime::Runtime>,
    url: String,
}

impl PyCogDataset {
    pub(crate) fn reader(&self) -> Arc<CogHeightReader> {
        self.reader.clone()
    }
}

#[pymethods]
impl PyCogDataset {
    /// Open a COG dataset from a URL.
    ///
    /// Args:
    ///     url: HTTP(S) URL or file:// path to COG file
    ///     cache_size_mb: Tile cache memory budget in MB (default: 256)
    ///     cache_dir: Optional on-disk range cache directory
    ///     cache_budget_mb: Byte/disk range cache budget in MB (default: cache_size_mb)
    #[new]
    #[pyo3(signature = (url, cache_size_mb=256, cache_dir=None, cache_budget_mb=None))]
    pub fn new(
        url: &str,
        cache_size_mb: u32,
        cache_dir: Option<String>,
        cache_budget_mb: Option<u32>,
    ) -> PyResult<Self> {
        // A driven worker is required because the bounded height-loader calls
        // `Handle::block_on` from its own worker threads. A current-thread
        // runtime would leave reqwest/range I/O futures without an executor
        // once construction returned.
        let runtime = Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .thread_name("forge3d-cog-io")
                .enable_all()
                .build()
                .map_err(crate::core::error::runtime_context("Failed to create tokio runtime"))?,
        );
        let reader_runtime = runtime.clone();
        let reader = runtime
            .block_on(async {
                CogHeightReader::new_with_runtime_and_cache_options(
                    url,
                    cache_size_mb,
                    reader_runtime,
                    cache_dir.map(PathBuf::from),
                    cache_budget_mb.unwrap_or(cache_size_mb),
                )
                .await
            })
            .map_err(|e| {
                PyRuntimeError::new_err(format!("Failed to open COG {url:?}: {e:?}"))
            })?;

        Ok(Self {
            reader: Arc::new(reader),
            _runtime: runtime,
            url: url.to_string(),
        })
    }

    /// Get geographic bounds (minx, miny, maxx, maxy).
    #[getter]
    pub fn bounds(&self) -> (f64, f64, f64, f64) {
        self.reader.bounds()
    }

    /// Get number of overview levels.
    #[getter]
    pub fn overview_count(&self) -> usize {
        self.reader.overview_count()
    }

    /// Get the URL of this dataset.
    #[getter]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Read a single tile at specified coordinates and LOD.
    ///
    /// Args:
    ///     x: Tile X coordinate
    ///     y: Tile Y coordinate  
    ///     lod: Level of detail (0 = full resolution)
    ///
    /// Returns:
    ///     2D numpy array of float32 heights
    #[pyo3(signature = (x, y, lod=0))]
    pub fn read_tile<'py>(
        &self,
        py: Python<'py>,
        x: u32,
        y: u32,
        lod: u32,
    ) -> PyResult<pyo3::Bound<'py, numpy::PyArray2<f32>>> {
        let heights = self
            ._runtime
            .block_on(self.reader.read_tile_async(x, y, lod))
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to read tile: {:?}", e)))?;

        let header = self.reader.header();
        let ifd = header
            .select_ifd_for_lod(lod)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to select IFD: {:?}", e)))?;
        let tile_width = ifd.tile_width as usize;
        let tile_height = ifd.tile_height as usize;

        let expected_len = tile_width * tile_height;
        reject_if!(heights.len() != expected_len =>
            PyRuntimeError::new_err(format!(
                "Unexpected tile size: got {}, expected {}",
                heights.len(),
                expected_len
            )));

        let arr =
            numpy::PyArray2::from_vec2_bound(py, &vec_to_2d(&heights, tile_height, tile_width))
                .map_err(crate::core::error::runtime_context("Failed to create numpy array"))?;

        Ok(arr)
    }

    /// Read one normalized ORBIS quadtree tile through the production COG
    /// window/overview path.
    #[pyo3(signature = (lod, x, y, width, height))]
    pub fn read_height_tile<'py>(
        &self,
        py: Python<'py>,
        lod: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> PyResult<pyo3::Bound<'py, numpy::PyArray2<f32>>> {
        let values = self
            .reader
            .read_height_tile(super::cog_reader::HeightTileRequest {
                tile_id: crate::terrain::tiling::TileId::new(lod, x, y),
                output_width: width,
                output_height: height,
            })
            .map_err(|error| {
                PyRuntimeError::new_err(format!("Failed to read COG height window: {error:?}"))
            })?;
        numpy::PyArray2::from_vec2_bound(
            py,
            &vec_to_2d(&values, height as usize, width as usize),
        )
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// Read the coverage plane paired with `read_height_tile`. A value of 255
    /// means the sample comes from the COG; zero means the renderer must keep
    /// the overview fallback at that sample.
    #[pyo3(signature = (lod, x, y, width, height))]
    pub fn read_height_tile_coverage<'py>(
        &self,
        py: Python<'py>,
        lod: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> PyResult<pyo3::Bound<'py, numpy::PyArray2<u8>>> {
        let covered = self
            ._runtime
            .block_on(self.reader.read_height_tile_covered_async(
                super::cog_reader::HeightTileRequest {
                    tile_id: crate::terrain::tiling::TileId::new(lod, x, y),
                    output_width: width,
                    output_height: height,
                },
            ))
            .map_err(|error| {
                PyRuntimeError::new_err(format!("Failed to read COG coverage window: {error:?}"))
            })?;
        let rows =
            crate::util::map_vec(covered.coverage.chunks_exact(width as usize), |row| row.to_vec());
        numpy::PyArray2::from_vec2_bound(py, &rows).map_err(crate::core::error::runtime_error)
    }

    /// Get cache statistics.
    pub fn stats(&self) -> HashMap<String, f64> {
        let stats = self.reader.cache_stats();
        let mut map = HashMap::new();
        for (key, value) in [
            ("cache_hits", stats.hits as f64),
            ("cache_misses", stats.misses as f64),
            ("cache_evictions", stats.evictions as f64),
            ("memory_used_bytes", stats.memory_used_bytes as f64),
            ("memory_budget_bytes", stats.memory_budget_bytes as f64),
            ("byte_cache_used_bytes", stats.byte_cache_used_bytes as f64),
            (
                "byte_cache_budget_bytes",
                stats.byte_cache_budget_bytes as f64,
            ),
            ("disk_cache_used_bytes", stats.disk_cache_used_bytes as f64),
            (
                "disk_cache_budget_bytes",
                stats.disk_cache_budget_bytes as f64,
            ),
        ] {
            map.insert(key.to_string(), value);
        }

        let total = stats.hits + stats.misses;
        let hit_rate = select_value!(total > 0 =>
            stats.hits as f64 / total as f64 * 100.0; otherwise 0.0);
        map.insert("hit_rate_percent".to_string(), hit_rate);

        map
    }

    /// Get information about a specific IFD/overview level.
    #[pyo3(signature = (level=0))]
    pub fn ifd_info(&self, level: u32) -> PyResult<HashMap<String, u32>> {
        let header = self.reader.header();
        let ifd = header
            .ifds
            .get(level as usize)
            .ok_or_else(|| PyRuntimeError::new_err(format!("IFD level {} not found", level)))?;

        let mut map = HashMap::new();
        for (key, value) in [
            ("width", ifd.width),
            ("height", ifd.height),
            ("tile_width", ifd.tile_width),
            ("tile_height", ifd.tile_height),
            ("tiles_across", ifd.tiles_across),
            ("tiles_down", ifd.tiles_down),
            ("bits_per_sample", ifd.bits_per_sample as u32),
            ("compression", ifd.compression as u32),
        ] {
            map.insert(key.to_string(), value);
        }
        map.insert("tile_count".to_string(), ifd.tile_count() as u32);

        Ok(map)
    }
}

/// Convert flat Vec to 2D Vec for numpy.
fn vec_to_2d(data: &[f32], rows: usize, cols: usize) -> Vec<Vec<f32>> {
    let mut result = Vec::with_capacity(rows);
    for row in 0..rows {
        let start = row * cols;
        let end = (start + cols).min(data.len());
        apply_if!(start < data.len() =>
            result.push(data[start..end].to_vec()); otherwise result.push(vec![0.0; cols]));
    }
    result
}

/// Register COG streaming bindings with the Python module.
pub fn register_cog_bindings(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
    m.add_class::<PyCogDataset>()?;
    Ok(())
}
