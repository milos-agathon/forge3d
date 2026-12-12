// src/py_functions/splat.rs
// SPLAT-FUSED Python seam: Gaussian splat loading and the fused
// splat + LiDAR + terrain ReSTIR render (HybridPathTracer::render_fused),
// plus the hard-proxy path-traced reference the acceptance tests score
// against. The typed public surface lives in python/forge3d/splat.py.
// RELEVANT FILES: src/splat/mod.rs, src/splat/fusion.rs,
//                 src/path_tracing/hybrid_compute/render_fused.rs,
//                 python/forge3d/splat.py

use super::super::*;
use std::sync::Arc;

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};

use crate::path_tracing::fused_reference::{
    render_fused_reference, FusedReferenceDesc, ReceiverClass,
};
use crate::path_tracing::hybrid_compute::{
    load_fused_env, AlbedoSampling, FusedEnvMap, FusedRenderDesc, FusedRenderOutput,
    FusedTerrainDesc, HybridPathTracer, MinMaxPrecision,
};
use crate::splat::{bvh::Aabb, inverse_covariance, GaussianSplatCloud, ShRest};
use crate::splat::fusion::{
    FusedScene, FusionParams, MediaParams, PagingPolicy, PagingStats, ShadingParams,
};
use crate::splat::kernel::{ray_gaussian, splat_transmittance};
use crate::splat::stream::{
    srgb_byte_to_linear, write_splat_page_store, write_synthetic_point_field, CopcPageSource,
    PageSource, PageStoreFile, PageStoreSummary, PointArraySource, PointCloudFrame,
    SplatCloudSource, SyntheticFieldDesc,
};

/// Anisotropic 3D Gaussian splat cloud (structure of arrays) with the packed
/// inverse covariance of every splat precomputed.
#[pyclass(module = "forge3d._forge3d", name = "GaussianSplatCloud")]
pub struct PyGaussianSplatCloud {
    pub(crate) inner: Arc<GaussianSplatCloud>,
}

fn rows<const N: usize>(array: &PyReadonlyArray2<'_, f32>, name: &str) -> PyResult<Vec<[f32; N]>> {
    let view = array.as_array();
    reject_if!(view.shape()[1] != N =>
        PyValueError::new_err(format!("{name} must have shape (N, {N}), got {:?}", view.shape())));
    Ok(crate::util::map_collect(view.rows().into_iter(), |row| std::array::from_fn(|k| row[k])))
}

fn array2<'py, const N: usize>(
    py: Python<'py>,
    values: &[[f32; N]],
) -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
    let flat: Vec<f32> = values.iter().flatten().copied().collect();
    PyArray1::from_vec_bound(py, flat).reshape([values.len(), N])
}

#[pymethods]
impl PyGaussianSplatCloud {
    /// Build a cloud from attribute arrays: positions (N, 3), per-axis sigmas
    /// (N, 3), rotation quaternions (N, 4) as (w, x, y, z), opacities (N,) in
    /// [0, 1], DC SH coefficients (N, 3) and optional higher SH bands
    /// (N, K, 3) with K = 3, 8 or 15.
    #[staticmethod]
    #[pyo3(signature = (positions, scales, rotations, opacities, sh0, sh_rest = None))]
    fn from_arrays(
        positions: PyReadonlyArray2<'_, f32>,
        scales: PyReadonlyArray2<'_, f32>,
        rotations: PyReadonlyArray2<'_, f32>,
        opacities: PyReadonlyArray1<'_, f32>,
        sh0: PyReadonlyArray2<'_, f32>,
        sh_rest: Option<PyReadonlyArray3<'_, f32>>,
    ) -> PyResult<Self> {
        let rest = match sh_rest {
            None => None,
            Some(array) => {
                let view = array.as_array();
                let degree = match (view.shape()[1], view.shape()[2]) {
                    (3, 3) => 1,
                    (8, 3) => 2,
                    (15, 3) => 3,
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "sh_rest must have shape (N, 3|8|15, 3), got {:?}",
                            view.shape()
                        )))
                    }
                };
                let flat: Vec<f32> = view.iter().copied().collect();
                Some(ShRest {
                    degree,
                    coeffs: flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
                })
            }
        };
        let cloud = GaussianSplatCloud::from_parts(
            rows::<3>(&positions, "positions")?,
            rows::<3>(&scales, "scales")?,
            rows::<4>(&rotations, "rotations")?,
            opacities.as_array().iter().copied().collect(),
            rows::<3>(&sh0, "sh0")?,
            rest,
        )?;
        Ok(Self {
            inner: Arc::new(cloud),
        })
    }

    /// Number of splats.
    #[getter]
    fn count(&self) -> usize {
        self.inner.len()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Stored spherical-harmonic degree (0 = DC only).
    #[getter]
    fn sh_degree(&self) -> u32 {
        self.inner.sh_degree()
    }

    /// Host bytes the cloud keeps resident (registered with the memory tracker).
    #[getter]
    fn byte_size(&self) -> usize {
        self.inner.byte_size()
    }

    /// ((min_x, min_y, min_z), (max_x, max_y, max_z)) of the 3-sigma proxies.
    #[getter]
    fn bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        self.inner.bounds()
    }

    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
        array2(py, &self.inner.positions)
    }

    /// Per-axis standard deviations (already exponentiated).
    #[getter]
    fn scales<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
        array2(py, &self.inner.scales)
    }

    /// Unit quaternions (w, x, y, z).
    #[getter]
    fn rotations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
        array2(py, &self.inner.rotations)
    }

    #[getter]
    fn opacities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice_bound(py, &self.inner.opacities)
    }

    /// DC spherical-harmonic coefficients.
    #[getter]
    fn sh0<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
        array2(py, &self.inner.sh0)
    }

    /// Packed upper-triangular inverse covariance (xx, xy, xz, yy, yz, zz).
    #[getter]
    fn inverse_covariance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        array2(py, self.inner.inv_cov())
    }

    /// Linear colour of splat `index` seen along unit `direction`.
    fn color(&self, index: usize, direction: [f32; 3]) -> PyResult<[f32; 3]> {
        reject_if!(index >= self.inner.len() =>
            pyo3::exceptions::PyIndexError::new_err(format!(
                "splat index {index} out of range for {} splats",
                self.inner.len()
            )));
        Ok(self.inner.color(index, direction))
    }

    /// Write the cloud as a binary 3DGS `.ply`.
    fn save(&self, path: &str) -> PyResult<()> {
        Ok(crate::splat::save_gaussian_splats(path, &self.inner)?)
    }

    /// Copy of the cloud under a similarity transform: uniform `scale`,
    /// unit-quaternion `rotation` (w, x, y, z), `translation`.
    fn transformed(&self, scale: f32, rotation: [f32; 4], translation: [f32; 3]) -> PyResult<Self> {
        reject_if!(!(scale.is_finite() && scale > 0.0) =>
            PyValueError::new_err(format!("scale must be finite and > 0, got {scale}")));
        let norm = rotation.iter().map(|v| v * v).sum::<f32>().sqrt();
        reject_if! {
            via PyValueError::new_err;
            !(norm.is_finite() && norm > 1e-12) =>
                "rotation must be a finite, non-zero quaternion (w, x, y, z)",
            translation.iter().any(|v| !v.is_finite()) => "translation must be finite",
        }
        Ok(Self {
            inner: Arc::new(self.inner.transformed(scale, rotation, translation)?),
        })
    }

    /// Write the cloud as an out-of-core page store; returns its summary.
    #[pyo3(signature = (path, page_capacity = 4096))]
    fn write_page_store(
        &self,
        py: Python<'_>,
        path: &str,
        page_capacity: u32,
    ) -> PyResult<Py<PyDict>> {
        summary_dict(
            py,
            write_splat_page_store(path, &self.inner, page_capacity)?,
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "GaussianSplatCloud(count={}, sh_degree={})",
            self.inner.len(),
            self.inner.sh_degree()
        )
    }
}

fn summary_dict(py: Python<'_>, summary: PageStoreSummary) -> PyResult<Py<PyDict>> {
    let d = PyDict::new_bound(py);
    set_dict_fields!(d, summary; page_count, logical_primitives, payload_bytes, file_bytes);
    Ok(d.into())
}

/// Load a 3D Gaussian Splatting `.ply` (`x y z`, `scale_0..2`, `rot_0..3`,
/// `opacity`, `f_dc_0..2`, `f_rest_*`).
#[pyfunction]
pub(crate) fn load_gaussian_splats(path: &str) -> PyResult<PyGaussianSplatCloud> {
    Ok(PyGaussianSplatCloud {
        inner: Arc::new(crate::splat::load_gaussian_splats(path)?),
    })
}

/// Build an out-of-core splat page store from a `.ply` that never has to fit
/// in memory (external bucketed sort bounded by `memory_budget_bytes`).
#[pyfunction]
#[pyo3(signature = (ply_path, out_path, page_capacity = 4096, memory_budget_bytes = 268_435_456))]
pub(crate) fn build_splat_page_store(
    py: Python<'_>,
    ply_path: &str,
    out_path: &str,
    page_capacity: u32,
    memory_budget_bytes: u64,
) -> PyResult<Py<PyDict>> {
    let summary = py.allow_threads(|| {
        crate::splat::stream::build_splat_page_store_from_ply(
            ply_path,
            out_path,
            page_capacity,
            memory_budget_bytes,
        )
    })?;
    summary_dict(py, summary)
}

py_signature! { raw
/// Write a tiled point field whose index aliases a few on-disk payload pages
/// across a large grid (a billion-primitive index for out-of-core tests).
#[pyfunction]
#[pyo3(name = "write_synthetic_point_field")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_synthetic_point_field_py(
    #[python] py: Python<'_>,
    path: [&str],
    *,
    page_capacity: [u32] = [4096],
    template_pages: [u32] = [16],
    grid: [(u32, u32)] = [(496, 496)],
    cell_size: [f32] = [16.0],
    origin: [(f32, f32, f32)] = [(0.0, 0.0, 0.0)],
    thickness: [f32] = [1.5],
    hole: [(f32, f32, f32, f32)] = [(0.0, 0.0, 0.0, 0.0)],
    seed: [u32] = [0],
) -> PyResult<Py<PyDict>> {
    let desc = SyntheticFieldDesc {
        page_capacity,
        template_pages,
        grid,
        cell_size,
        origin: [origin.0, origin.1, origin.2],
        thickness,
        hole: [hole.0, hole.1, hole.2, hole.3],
        seed,
    };
    let summary = py.allow_threads(|| write_synthetic_point_field(path, &desc))?;
    summary_dict(py, summary)
}
}

py_signature! { raw
/// The analytic ray / anisotropic-Gaussian intersection (CPU mirror of
/// gaussian_intersect.wgsl) for one splat.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn splat_ray_gaussian(
    #[python] py: Python<'_>,
    origin: [[f32; 3]],
    direction: [[f32; 3]],
    center: [[f32; 3]],
    scale: [[f32; 3]],
    rotation: [[f32; 4]],
    opacity: [f32],
    *,
    tmin: [f32] = [0.0],
    tmax: [f32] = [f32::INFINITY],
    kappa: [f32] = [4.0],
) -> PyResult<Py<PyDict>> {
    let norm = direction.iter().map(|v| v * v).sum::<f32>().sqrt();
    let qnorm = rotation.iter().map(|v| v * v).sum::<f32>().sqrt();
    if !(norm.is_finite() && norm > 0.0) || !(qnorm.is_finite() && qnorm > 0.0) {
        return Err(PyValueError::new_err(
            "direction and rotation must be finite and non-zero",
        ));
    }
    if scale.iter().any(|s| !(s.is_finite() && *s > 0.0)) {
        return Err(PyValueError::new_err("scale must be finite and > 0"));
    }
    let hit = ray_gaussian(
        origin,
        direction.map(|v| v / norm),
        tmin,
        tmax,
        center,
        inverse_covariance(scale, rotation.map(|v| v / qnorm)),
        opacity,
    );
    let d = PyDict::new_bound(py);
    set_dict_fields!(d, hit; t_star, g_star, a, response, t_hit);
    d.set_item("transmittance", splat_transmittance(hit.response, kappa))?;
    Ok(d.into())
}
}

/// The camera, sun, exposure and seed that produced one view's pixels.
///
/// A certificate that does not name these cannot tell two renders apart:
/// the same scene at another size, with the sun somewhere else, or from
/// another seed produces different pixels under the same signed inputs.
/// The single-view path records them without a prefix; a sequence prefixes
/// each view's own set with its index, because its views differ.
fn record_view_inputs(prefix: &str, view: &SequenceView) {
    let vec3 = |v: [f32; 3]| format!("{:.6},{:.6},{:.6}", v[0], v[1], v[2]);
    for (key, value) in [
        ("cam_origin", vec3(view.cam_origin)),
        ("cam_look_at", vec3(view.cam_look_at)),
        ("cam_up", vec3(view.cam_up)),
        ("fov_y_deg", view.fov_y_deg.to_string()),
        ("sun_azimuth_deg", view.sun_azimuth_deg.to_string()),
        ("sun_elevation_deg", view.sun_elevation_deg.to_string()),
        ("sun_intensity", view.sun_intensity.to_string()),
        ("sun_color", vec3(view.sun_color)),
        ("exposure", view.exposure.to_string()),
        ("seed", view.seed.to_string()),
    ] {
        crate::core::certificate::record_input(format!("fused.{prefix}{key}"), value);
    }
}

fn fused_tile(width: Option<u32>, height: Option<u32>) -> PyResult<Option<(u32, u32)>> {
    match (width, height) {
        (None, None) => Ok(None),
        (Some(width), Some(height)) => Ok(Some((width, height))),
        _ => Err(PyValueError::new_err(
            "tile_width and tile_height must be given together",
        )),
    }
}

struct FusedFrameSettings<'a> {
    size: (u32, u32),
    samples: (u32, u32),
    tile: Option<(u32, u32)>,
    sky: (f32, f32, f32),
    env_map: Option<&'a str>,
    env_rotation_deg: f32,
    aovs: bool,
}

impl FusedFrameSettings<'_> {
    fn load_environment(&self) -> PyResult<Option<Arc<FusedEnvMap>>> {
        // Report a bad HDRI before building the scene or touching the GPU.
        self.env_map
            .map(|path| load_fused_env(path, self.env_rotation_deg))
            .transpose()
            .map_err(Into::into)
    }

    fn describe<'scene>(
        &self,
        inputs: &'scene SceneInputs,
        view: &SequenceView,
        env_map: &Option<Arc<FusedEnvMap>>,
    ) -> FusedRenderDesc<'scene> {
        let (width, height) = self.size;
        let (spp, frames) = self.samples;
        let (sky_turbidity, sky_ground_albedo, sky_intensity) = self.sky;
        record_fields! { FusedRenderDesc;
            (fields
                scene: &inputs.scene,
                terrain: inputs.terrain.clone(),
            )
            (from view;
                cam_origin, cam_look_at, cam_up, fov_y_deg, exposure, sun_azimuth_deg,
                sun_elevation_deg, sun_intensity, sun_color,
            )
            (fields
                sky_turbidity,
                sky_ground_albedo,
                sky_intensity,
                env_map: env_map.clone(),
                width,
                height,
                seed: view.seed,
                spp,
                frames,
            )
            (from self; tile, aovs)
        }
    }

    fn begin_capture(
        &self,
        entry_point: &str,
        scene: &FusedScene,
        policy: &str,
        brdf: &str,
        sequence_views: Option<usize>,
    ) -> PyResult<crate::core::certificate::RenderCaptureGuard> {
        use crate::core::certificate::{begin_render_capture, record_input, record_model};

        let capture = begin_render_capture(entry_point);
        // Keep the first GPU touch fallible and before the long-running section.
        crate::core::gpu::try_ctx()?;
        record_model(
            "splat_fusion.unified_occlusion",
            "shadow_transmittance = T_splat * T_lidar * T_terrain; analytic ray/Gaussian response \
             T = exp(-kappa * alpha * exp(-g*/2)); stochastic alpha acceptance on scattering rays",
        );
        let env_identity = match self.env_map {
            Some(path) => fused_env_identity(path)?,
            None => "hosek-wilkie".to_string(),
        };
        let params = scene.params();
        let (width, height) = self.size;
        let (spp, frames) = self.samples;
        let (sky_turbidity, sky_ground_albedo, sky_intensity) = self.sky;
        for (key, value) in [
            ("fused.page_count", scene.page_count().to_string()),
            (
                "fused.logical_primitives",
                scene.logical_primitive_count().to_string(),
            ),
            ("fused.paging_policy", policy.to_string()),
            ("fused.kappa", params.kappa.to_string()),
            ("fused.lidar_radius", params.lidar_radius.to_string()),
            ("fused.lidar_opacity", params.lidar_opacity.to_string()),
            ("fused.lidar_surfels", params.lidar_surfels.to_string()),
            ("fused.spp", spp.to_string()),
            ("fused.frames", frames.to_string()),
            ("fused.brdf", brdf.to_string()),
            ("fused.env_map", env_identity),
            ("fused.env_rotation_deg", self.env_rotation_deg.to_string()),
            ("fused.fog_density", params.media.density.to_string()),
            (
                "fused.fog_height_falloff",
                params.media.height_falloff.to_string(),
            ),
            ("fused.width", width.to_string()),
            ("fused.height", height.to_string()),
            (
                "fused.tile",
                self.tile
                    .map_or_else(|| "none".to_string(), |(w, h)| format!("{w}x{h}")),
            ),
            ("fused.sky_turbidity", sky_turbidity.to_string()),
            ("fused.sky_ground_albedo", sky_ground_albedo.to_string()),
            ("fused.sky_intensity", sky_intensity.to_string()),
        ] {
            record_input(key, value);
        }
        apply_if!(let Some(count) = sequence_views => record_input("fused.views", count.to_string()));
        Ok(capture)
    }
}

/// Identity of the HDRI a fused render used, for the signed certificate.
///
/// The certificate has to be comparable across machines, so it records the
/// file's BASENAME together with the SHA256 of its bytes:
///
///   * the absolute path would leak the machine's directory layout into the
///     signed payload, and
///   * the path alone would not distinguish two different files that share a
///     name — the content hash does.
fn fused_env_identity(path: &str) -> PyResult<String> {
    let bytes = std::fs::read(path)
        .map_err(|err| PyValueError::new_err(format!("cannot read env_map {path}: {err}")))?;
    let digest = crate::core::provenance::sha256(&bytes);
    let name = std::path::Path::new(path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "env.hdr".to_string());
    Ok(format!(
        "{name}#{}",
        crate::core::provenance::to_hex(&digest)
    ))
}

fn brdf_index(name: &str) -> PyResult<u32> {
    Ok(match name {
        "lambert" => 0,
        "phong" => 1,
        "blinn_phong" => 2,
        "oren_nayar" => 3,
        "cook_torrance_ggx" | "ggx" => 4,
        "cook_torrance_beckmann" | "beckmann" => 5,
        "disney" | "disney_principled" => 6,
        "ashikhmin_shirley" => 7,
        "ward" => 8,
        "toon" => 9,
        "minnaert" => 10,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown brdf {other:?}; expected lambert, phong, blinn_phong, oren_nayar, \
                 cook_torrance_ggx, cook_torrance_beckmann, disney, ashikhmin_shirley, ward, \
                 toon or minnaert"
            )))
        }
    })
}

/// Inputs shared by the fused render and its reference.
struct SceneInputs {
    scene: FusedScene,
    terrain: Option<Arc<FusedTerrainDesc>>,
}

#[allow(clippy::too_many_arguments)]
fn build_scene(
    splats: Option<PyRef<'_, PyGaussianSplatCloud>>,
    splat_page_size: Option<u32>,
    splat_stores: Vec<String>,
    pointclouds: Vec<(String, (f64, f64, f64), bool)>,
    point_positions: Option<PyReadonlyArray2<'_, f32>>,
    point_colors: Option<PyReadonlyArray2<'_, u8>>,
    heights: Option<PyReadonlyArray2<'_, f32>>,
    spacing: (f32, f32),
    exaggeration: f32,
    terrain_albedo: (f32, f32, f32),
    terrain_albedo_map: Option<PyReadonlyArray3<'_, u8>>,
    terrain_albedo_sampling: &str,
    params: FusionParams,
) -> PyResult<SceneInputs> {
    let albedo_sampling = match terrain_albedo_sampling {
        "bilinear" => AlbedoSampling::Bilinear,
        "nearest" => AlbedoSampling::Nearest,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown terrain albedo_sampling {other:?}; expected 'bilinear' or 'nearest'"
            )))
        }
    };
    params.validate()?;
    let mut sources: Vec<Arc<dyn PageSource>> = Vec::new();
    if let Some(cloud) = splats {
        let page_size = splat_page_size.unwrap_or(params.page_capacity);
        reject_if!(page_size == 0 || page_size > params.page_capacity =>
            PyValueError::new_err(format!(
                "splat_page_size must be in 1..={} (the page capacity), got {page_size}",
                params.page_capacity
            )));
        apply_if!(!cloud.inner.is_empty() =>
            sources.push(Arc::new(SplatCloudSource::new(cloud.inner.clone(), page_size as usize,))));
    }
    for path in splat_stores {
        let store = PageStoreFile::open(&path)?;
        reject_if!(store.kind() != crate::splat::stream::PageKind::Splat =>
            PyValueError::new_err(format!(
                "{path} is a point page store, not a splat page store; pass it as a pointcloud"
            )));
        sources.push(Arc::new(store));
    }
    for (path, origin, z_up) in pointclouds {
        // A forge3d page store announces itself by magic; anything else is
        // opened as COPC.
        let mut magic = [0u8; 8];
        let is_store = std::fs::File::open(&path)
            .and_then(|mut file| std::io::Read::read_exact(&mut file, &mut magic))
            .map(|()| &magic == b"F3DPGST1")
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{path}: {e}")))?;
        if is_store {
            let store = PageStoreFile::open(&path)?;
            reject_if!(store.kind() != crate::splat::stream::PageKind::Points =>
                PyValueError::new_err(format!(
                    "{path} is a splat page store, not a point page store; pass it as splats"
                )));
            sources.push(Arc::new(store));
        } else {
            sources.push(Arc::new(CopcPageSource::open(
                &path,
                PointCloudFrame {
                    origin: [origin.0, origin.1, origin.2],
                    z_up,
                },
                params.page_capacity,
            )?));
        }
    }
    // In-memory point arrays: world-space y-up positions with optional sRGB
    // byte colours (the terrain albedo map convention), paged like any other
    // point source. No file, no origin transform — the caller owns the frame.
    reject_if!(point_colors.is_some() && point_positions.is_none() =>
        PyValueError::new_err("point_colors was given without point_positions"));
    if let Some(array) = point_positions {
        let positions = rows::<3>(&array, "point_positions")?;
        reject_if! {
            via PyValueError::new_err;
            positions.is_empty() => "point_positions must contain at least one (N, 3) row",
            positions.iter().any(|p| p.iter().any(|v| !v.is_finite())) =>
                "point_positions must be finite world coordinates",
        }
        let colors = match point_colors {
            None => None,
            Some(map) => {
                let view = map.as_array();
                reject_if!(view.shape() != [positions.len(), 3] =>
                    PyValueError::new_err(format!(
                        "point_colors shape {:?} must be ({}, 3)",
                        view.shape(),
                        positions.len()
                    )));
                let mut colors = Vec::with_capacity(positions.len());
                push_each!(colors, for r in 0..view.shape()[0] => [
                    srgb_byte_to_linear(view[[r, 0]]),
                    srgb_byte_to_linear(view[[r, 1]]),
                    srgb_byte_to_linear(view[[r, 2]]),
                ]);
                Some(colors)
            }
        };
        sources.push(Arc::new(PointArraySource::new(
            positions,
            colors,
            params.page_capacity as usize,
        )));
    }
    reject_if!(heights.is_none() && terrain_albedo_map.is_some() =>
        PyValueError::new_err("terrain albedo_map was given without terrain heights"));
    let terrain = match heights {
        None => None,
        Some(array) => {
            let view = array.as_array();
            let (rows, cols) = (view.shape()[0], view.shape()[1]);
            let albedo_map = match terrain_albedo_map {
                None => None,
                Some(map) => {
                    let map = map.as_array();
                    let shape = map.shape();
                    if shape[0] != rows || shape[1] != cols || !(shape[2] == 3 || shape[2] == 4) {
                        return Err(PyValueError::new_err(format!(
                            "terrain albedo_map shape {shape:?} must be ({rows}, {cols}, 3|4)"
                        )));
                    }
                    let mut rgba = Vec::with_capacity(rows * cols * 4);
                    for (r, c) in crate::util::grid_indices(0..rows, 0..cols) {
                        push_each! { rgba, for ch in 0..3 => map[[r, c, ch]] }
                        rgba.push(if shape[2] == 4 { map[[r, c, 3]] } else { 255 });
                    }
                    Some(rgba)
                }
            };
            Some(Arc::new(FusedTerrainDesc {
                heights: view.iter().copied().collect(),
                width: cols as u32,
                height: rows as u32,
                spacing,
                exaggeration,
                albedo: [terrain_albedo.0, terrain_albedo.1, terrain_albedo.2],
                minmax_precision: MinMaxPrecision::F16Conservative,
                albedo_map,
                albedo_sampling,
            }))
        }
    };
    if sources.is_empty() && terrain.is_none() {
        return Err(PyValueError::new_err(
            "fused render has no inputs: pass at least one of splats, pointcloud, \
             point_positions or terrain",
        ));
    }
    Ok(SceneInputs {
        scene: FusedScene::new(sources, params)?,
        terrain,
    })
}

fn paging_dict(py: Python<'_>, paging: &PagingStats) -> PyResult<Py<PyDict>> {
    let d = PyDict::new_bound(py);
    set_dict_fields!(d, paging; miss_events, services);
    set_dict_fields!(d, paging.residency; loads, evictions, resident_pages, peak_resident_pages);
    set_dict_fields!(d, paging; deferred_pages, pool_bytes, index_bytes);
    Ok(d.into())
}

fn set_frame_array<T: numpy::Element>(
    output: &Bound<'_, PyDict>,
    name: &str,
    values: Vec<T>,
    shape: impl numpy::ndarray::IntoDimension,
) -> PyResult<()> {
    output.set_item(
        name,
        PyArray1::from_vec_bound(output.py(), values).reshape(shape)?,
    )
}

fn output_dict(py: Python<'_>, out: FusedRenderOutput) -> PyResult<Py<PyDict>> {
    let (h, w) = (out.height as usize, out.width as usize);
    let d = PyDict::new_bound(py);
    set_frame_array(&d, "rgba", out.rgba, [h, w, 4])?;
    set_frame_array(&d, "radiance", out.radiance, [h, w, 3])?;
    // Without AOVs (`aovs=False`) the render reads back only the beauty.
    let has_aovs = !out.hit_kind.is_empty();
    d.set_item("aovs", has_aovs)?;
    if has_aovs {
        try_each!((name, values) in [
            ("albedo", out.albedo),
            ("normal", out.normal),
            ("direct", out.direct),
            ("position", out.position),
        ] => set_frame_array(&d, name, values, [h, w, 3]));
        set_frame_array(&d, "transmittance", out.transmittance, [h, w, 4])?;
        try_each!((name, values) in [
            ("depth", out.depth),
            ("sun_cosine", out.sun_cosine),
            ("self_bias", out.self_bias),
            ("reservoir_visibility", out.reservoir_visibility),
        ] => set_frame_array(&d, name, values, [h, w]));
        set_frame_array(&d, "hit_kind", out.hit_kind, [h, w])?;
    }
    set_dict_fields!(d, out;
        tiles, frames, restarts, stale_frames, variance, logical_primitives, page_count,
        tlas_node_count, terrain_bytes, terrain_minmax_f16, reservoir_valid_count
    );
    d.set_item("paging", paging_dict(py, &out.paging)?)?;
    set_dict_fields!(d, out;
        peak_host_visible_bytes, peak_device_local_bytes, peak_total_bytes,
        tracker_peak_host_visible_bytes, tracker_limit_bytes
    );
    Ok(d.into())
}

/// The fused integrator's parameters from the binding's keyword arguments.
#[allow(clippy::too_many_arguments)]
fn fusion_params(
    kappa: f32,
    lidar_radius: f32,
    lidar_opacity: f32,
    ibl_occlusion_distance: f32,
    sun_angular_radius_deg: f32,
    splat_self_bias_sigmas: f32,
    lidar_self_bias_radii: f32,
    terrain_smooth_normals: bool,
    lidar_surfels: bool,
    brdf: &str,
    roughness: f32,
    metallic: f32,
    fog_density: f32,
    fog_height_falloff: f32,
    page_capacity: u32,
    splat_slots: u32,
    point_slots: u32,
    policy: &str,
    loader_threads: usize,
) -> PyResult<FusionParams> {
    let policy = match policy {
        "exact" => PagingPolicy::Exact,
        "progressive" => PagingPolicy::Progressive,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown paging policy {other:?}; expected 'exact' or 'progressive'"
            )))
        }
    };
    Ok(FusionParams {
        kappa,
        lidar_radius,
        lidar_opacity,
        transmittance_epsilon: FusionParams::default().transmittance_epsilon,
        ibl_occlusion_distance,
        sun_angular_radius_deg,
        restir_defensive: FusionParams::default().restir_defensive,
        splat_self_bias_sigmas,
        lidar_self_bias_radii,
        terrain_smooth_normals,
        lidar_surfels,
        shading: ShadingParams {
            brdf: brdf_index(brdf)?,
            metallic,
            roughness,
            ..ShadingParams::default()
        },
        media: MediaParams {
            density: fog_density,
            height_falloff: fog_height_falloff,
            phase_g: 0.0,
        },
        page_capacity,
        splat_slots,
        point_slots,
        policy,
        loader_threads,
    })
}

/// One view of a fused sequence (camera, sun, exposure, seed).
struct SequenceView {
    cam_origin: [f32; 3],
    cam_look_at: [f32; 3],
    cam_up: [f32; 3],
    fov_y_deg: f32,
    sun_azimuth_deg: f32,
    sun_elevation_deg: f32,
    sun_intensity: f32,
    sun_color: [f32; 3],
    exposure: f32,
    seed: u32,
}

const SEQUENCE_VIEW_KEYS: [&str; 10] = [
    "cam_origin",
    "cam_look_at",
    "cam_up",
    "fov_y_deg",
    "sun_azimuth_deg",
    "sun_elevation_deg",
    "sun_intensity",
    "sun_color",
    "exposure",
    "seed",
];

fn sequence_view(index: usize, view: &Bound<'_, PyDict>) -> PyResult<SequenceView> {
    for key in view.keys() {
        let key: String = key.extract()?;
        reject_if!(!SEQUENCE_VIEW_KEYS.contains(&key.as_str()) =>
            PyValueError::new_err(format!(
                "unknown view key {key:?} in view {index}; expected {SEQUENCE_VIEW_KEYS:?}"
            )));
    }
    let triple = |key: &str, default: Option<[f32; 3]>| -> PyResult<[f32; 3]> {
        match view.get_item(key)? {
            Some(value) => {
                let (a, b, c): (f32, f32, f32) = value.extract()?;
                Ok([a, b, c])
            }
            None => default
                .ok_or_else(|| PyValueError::new_err(format!("view {index} requires {key:?}"))),
        }
    };
    let scalar = |key: &str, default: f32| -> PyResult<f32> {
        match view.get_item(key)? {
            Some(value) => value.extract(),
            None => Ok(default),
        }
    };
    Ok(SequenceView {
        cam_origin: triple("cam_origin", None)?,
        cam_look_at: triple("cam_look_at", None)?,
        cam_up: triple("cam_up", Some([0.0, 1.0, 0.0]))?,
        fov_y_deg: scalar("fov_y_deg", 45.0)?,
        sun_azimuth_deg: scalar("sun_azimuth_deg", 135.0)?,
        sun_elevation_deg: scalar("sun_elevation_deg", 45.0)?,
        sun_intensity: scalar("sun_intensity", 2.5)?,
        sun_color: triple("sun_color", Some([1.0, 0.97, 0.92]))?,
        exposure: scalar("exposure", 1.0)?,
        seed: match view.get_item("seed")? {
            Some(value) => value.extract()?,
            None => 0,
        },
    })
}

// PyO3 and Rust expose the same ordered arguments. A single-frame request also
// takes camera and light arguments that a sequence supplies in each view.
// Pass raw type and default tokens to PyO3 so it can recognize Option and
// preserve the default values in the Python text signatures.
macro_rules! fused_render_bindings {
    (
        sources $sources:tt sampling $sampling:tt integration $integration:tt
        prepare $prepare:tt
        $(
            $(#[$doc:meta])* fn $name:ident($py:ident) -> $output:ty;
            inputs $inputs:tt camera $camera:tt light $light:tt
            validate $validate:tt render $render:tt
        )+
    ) => {
        $(fused_render_bindings! {
            @binding $(#[$doc])* $name($py) -> $output;
            [$inputs $sources $camera $sampling $light $integration]
            $validate $prepare $render
        })+
    };
    (
        @binding $(#[$doc:meta])* $name:ident($py:ident) -> $output:ty;
        [$( [$( ($arg:ident: $($ty:tt)+) $(= [$($default:tt)+])?, )*] )+]
        { $($validate:tt)* } { $($prepare:tt)* } { $($render:tt)* }
    ) => {
        $(#[$doc])*
        #[pyfunction]
        #[pyo3(signature = (*, $($( $arg $(= $($default)+)?, )*)+))]
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $name($py: Python<'_>, $($( $arg: $($ty)+, )*)+) -> $output {
            $($validate)*
            $($prepare)*
            $($render)*
        }
    };
}

fused_render_bindings! {
    sources [
        (splats: Option<PyRef<'_, PyGaussianSplatCloud>>) = [None],
        (splat_stores: Vec<String>) = [Vec::new()],
        (pointclouds: Vec<(String, (f64, f64, f64), bool)>) = [Vec::new()],
        (point_positions: Option<PyReadonlyArray2<'_, f32>>) = [None],
        (point_colors: Option<PyReadonlyArray2<'_, u8>>) = [None],
        (heights: Option<PyReadonlyArray2<'_, f32>>) = [None],
        (spacing: (f32, f32)) = [(1.0, 1.0)],
        (exaggeration: f32) = [1.0],
        (terrain_albedo: (f32, f32, f32)) = [(0.5, 0.5, 0.5)],
        (terrain_albedo_map: Option<PyReadonlyArray3<'_, u8>>) = [None],
        (terrain_albedo_sampling: &str) = ["bilinear"],
    ]
    sampling [
        (spp: u32) = [2],
        (frames: u32) = [32],
    ]
    integration [
        (sky_turbidity: f32) = [2.5],
        (sky_ground_albedo: f32) = [0.2],
        (sky_intensity: f32) = [0.35],
        (env_map: Option<&str>) = [None],
        (env_rotation_deg: f32) = [0.0],
        (kappa: f32) = [4.0],
        (lidar_radius: f32) = [0.2],
        (lidar_opacity: f32) = [1.0],
        (ibl_occlusion_distance: f32) = [12.0],
        (sun_angular_radius_deg: f32) = [0.2665],
        (splat_self_bias_sigmas: f32) = [2.0],
        (lidar_self_bias_radii: f32) = [1.0],
        (terrain_smooth_normals: bool) = [true],
        (lidar_surfels: bool) = [true],
        (brdf: &str) = ["lambert"],
        (roughness: f32) = [0.6],
        (metallic: f32) = [0.0],
        (fog_density: f32) = [0.0],
        (fog_height_falloff: f32) = [0.0],
        (page_capacity: u32) = [4096],
        (splat_page_size: Option<u32>) = [None],
        (splat_slots: u32) = [96],
        (point_slots: u32) = [96],
        (policy: &str) = ["exact"],
        (loader_threads: usize) = [2],
        (tile_width: Option<u32>) = [None],
        (tile_height: Option<u32>) = [None],
        (aovs: bool) = [true],
        (certificate: Option<Bound<'_, PyAny>>) = [None],
        (cache: Option<Bound<'_, PyAny>>) = [None],
    ]
    prepare {
        let settings = FusedFrameSettings {
            size: (width, height),
            samples: (spp, frames),
            tile,
            sky: (sky_turbidity, sky_ground_albedo, sky_intensity),
            env_map,
            env_rotation_deg,
            aovs,
        };
        let env = settings.load_environment()?;
        let params = fusion_params(
            kappa,
            lidar_radius,
            lidar_opacity,
            ibl_occlusion_distance,
            sun_angular_radius_deg,
            splat_self_bias_sigmas,
            lidar_self_bias_radii,
            terrain_smooth_normals,
            lidar_surfels,
            brdf,
            roughness,
            metallic,
            fog_density,
            fog_height_falloff,
            page_capacity,
            splat_slots,
            point_slots,
            policy,
            loader_threads,
        )?;
        let inputs = build_scene(
            splats,
            splat_page_size,
            splat_stores,
            pointclouds,
            point_positions,
            point_colors,
            heights,
            spacing,
            exaggeration,
            terrain_albedo,
            terrain_albedo_map,
            terrain_albedo_sampling,
            params,
        )?;
    }

    /// Render Gaussian splats, LiDAR/COPC points and a terrain heightfield with
    /// the fused ReSTIR integrator. Low-level seam; see `forge3d.splat.render_fused`.
    fn render_fused(py) -> PyResult<Py<PyDict>>;
    inputs [
        (cam_origin: (f32, f32, f32)),
        (cam_look_at: (f32, f32, f32)),
        (width: u32),
        (height: u32),
    ]
    camera [
        (cam_up: (f32, f32, f32)) = [(0.0, 1.0, 0.0)],
        (fov_y_deg: f32) = [45.0],
    ]
    light [
        (seed: u32) = [0],
        (exposure: f32) = [1.0],
        (sun_azimuth_deg: f32) = [135.0],
        (sun_elevation_deg: f32) = [45.0],
        (sun_intensity: f32) = [2.5],
        (sun_color: (f32, f32, f32)) = [(1.0, 0.97, 0.92)],
    ]
    validate {
        let tile = fused_tile(tile_width, tile_height)?;
        // Accepted for the ANAMNESIS render contract; the fused integrator has no
        // render-graph cache (its paged scene is streamed per view).
        let _ = cache;
    }
    render {
        let certificate_capture =
            settings.begin_capture("render_fused", &inputs.scene, policy, brdf, None)?;
        let view = SequenceView {
            cam_origin: [cam_origin.0, cam_origin.1, cam_origin.2],
            cam_look_at: [cam_look_at.0, cam_look_at.1, cam_look_at.2],
            cam_up: [cam_up.0, cam_up.1, cam_up.2],
            fov_y_deg,
            sun_azimuth_deg,
            sun_elevation_deg,
            sun_intensity,
            sun_color: [sun_color.0, sun_color.1, sun_color.2],
            exposure,
            seed,
        };
        record_view_inputs("", &view);
        let out = py.allow_threads(|| {
            let tracer = HybridPathTracer::new_fused()?;
            tracer.render_fused(&settings.describe(&inputs, &view, &env))
        })?;
        let dict = output_dict(py, out)?;
        // The hybrid_pt.* passes are recorded inside the fused tracer.
        certificate_capture.finish();
        crate::core::certificate::emit_certificate_for_kwarg(py, certificate.as_ref())?;
        Ok(dict)
    }

    /// Render several views of one fused scene through a single residency pool
    /// (pages streamed for one view stay resident for the next; LRU eviction).
    /// Each view is a dict with `cam_origin`, `cam_look_at` and optional
    /// `cam_up`, `fov_y_deg`, `sun_azimuth_deg`, `sun_elevation_deg`,
    /// `sun_intensity`, `sun_color`, `exposure`, `seed`. Low-level seam; see
    /// `forge3d.splat.render_fused_sequence`.
    fn render_fused_sequence(py) -> PyResult<Py<pyo3::types::PyList>>;
    inputs [
        (views: Vec<Bound<'_, PyDict>>),
        (width: u32) = [512],
        (height: u32) = [512],
    ]
    camera []
    light []
    validate {
        // Accepted for the ANAMNESIS render contract; the fused integrator has no
        // render-graph cache.
        let _ = cache;
        if views.is_empty() {
            return Err(PyValueError::new_err(
                "render_fused_sequence requires at least one view",
            ));
        }
        let views = views
            .iter()
            .enumerate()
            .map(|(index, view)| sequence_view(index, view))
            .collect::<PyResult<Vec<_>>>()?;
        let tile = fused_tile(tile_width, tile_height)?;
    }
    render {
        let certificate_capture = settings.begin_capture(
            "render_fused_sequence",
            &inputs.scene,
            policy,
            brdf,
            Some(views.len()),
        )?;
        // Each view has its own camera, sun, exposure and seed, so each gets its
        // own set: a sequence's views differ from each other, and a certificate
        // that named only the first could not tell them apart.
        for (index, view) in views.iter().enumerate() {
            record_view_inputs(&format!("view{index}."), view);
        }
        let outputs = py.allow_threads(|| {
            let descs: Vec<_> = views
                .iter()
                .map(|view| settings.describe(&inputs, view, &env))
                .collect();
            HybridPathTracer::new_fused()?.render_fused_sequence(&descs)
        })?;
        let list = pyo3::types::PyList::empty_bound(py);
        for out in outputs {
            list.append(output_dict(py, out)?)?;
        }
        certificate_capture.finish();
        crate::core::certificate::emit_certificate_for_kwarg(py, certificate.as_ref())?;
        Ok(list.into())
    }
}

py_signature! { raw
/// Render the hard-proxy path-traced occlusion reference of a fused scene
/// with the AEQUITAS wavefront tracer and classify every pixel.
///
/// Returns `radiance`, `albedo`, `normal` (H, W, 3), `depth` (H, W),
/// `receiver_class` (H, W) uint8 using the fused hit kinds (0 miss, 3
/// terrain, 4 splat, 5 LiDAR) and `shadow` (H, W) int8 (-1 unclassified,
/// 0 lit, 1 shadowed).
#[pyfunction]
#[pyo3(name = "render_fused_reference")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_fused_reference_py(
    #[python] py: Python<'_>,
    *,
    cam_origin: [(f32, f32, f32)],
    cam_look_at: [(f32, f32, f32)],
    width: [u32],
    height: [u32],
    region: [((f32, f32, f32), (f32, f32, f32))],
    splats: [Option<PyRef<'_, PyGaussianSplatCloud>>] = [None],
    splat_stores: [Vec<String>] = [Vec::new()],
    pointclouds: [Vec<(String, (f64, f64, f64), bool)>] = [Vec::new()],
    heights: [Option<PyReadonlyArray2<'_, f32>>] = [None],
    spacing: [(f32, f32)] = [(1.0, 1.0)],
    exaggeration: [f32] = [1.0],
    terrain_albedo_map: [Option<PyReadonlyArray3<'_, u8>>] = [None],
    terrain_albedo_sampling: [&str] = ["bilinear"],
    cam_up: [(f32, f32, f32)] = [(0.0, 1.0, 0.0)],
    fov_y_deg: [f32] = [45.0],
    frames: [u32] = [64],
    seed: [u32] = [0],
    sun_azimuth_deg: [f32] = [135.0],
    sun_elevation_deg: [f32] = [45.0],
    sun_intensity: [f32] = [2.5],
    sun_color: [(f32, f32, f32)] = [(1.0, 0.97, 0.92)],
    kappa: [f32] = [4.0],
    lidar_radius: [f32] = [0.2],
    lidar_opacity: [f32] = [1.0],
    page_capacity: [u32] = [4096],
    splat_page_size: [Option<u32>] = [None],
    min_sun_cosine: [f32] = [0.15],
    lidar_surfels: [bool] = [true],
    certificate: [Option<Bound<'_, PyAny>>] = [None],
    cache: [Option<Bound<'_, PyAny>>] = [None],
) -> PyResult<Py<PyDict>> {
    // Accepted for the ANAMNESIS render contract; the reference trace has no
    // render-graph cache.
    let _ = cache;
    let params = FusionParams {
        kappa,
        lidar_radius,
        lidar_opacity,
        page_capacity,
        lidar_surfels,
        ..FusionParams::default()
    };
    let inputs = build_scene(
        splats,
        splat_page_size,
        splat_stores,
        pointclouds,
        None,
        None,
        heights,
        spacing,
        exaggeration,
        (0.5, 0.5, 0.5),
        terrain_albedo_map,
        terrain_albedo_sampling,
        params,
    )?;
    let certificate_capture =
        crate::core::certificate::begin_render_capture("render_fused_reference");
    let ctx = crate::core::gpu::try_ctx()?;
    crate::core::certificate::record_model(
        "splat_fusion.hard_proxy_reference",
        "splats as half-transmittance iso-ellipsoid meshes, LiDAR sphelets as icosahedra of the \
         half-coverage radius, terrain as a triangle mesh; AEQUITAS wavefront path tracer",
    );
    for (key, value) in [
        (
            "fused_reference.logical_primitives",
            inputs.scene.logical_primitive_count().to_string(),
        ),
        ("fused_reference.kappa", kappa.to_string()),
        ("fused_reference.lidar_radius", lidar_radius.to_string()),
        ("fused_reference.seed", seed.to_string()),
        ("fused_reference.frames", frames.to_string()),
    ] {
        crate::core::certificate::record_input(key, value);
    }
    let (lo, hi) = region;
    let out = py.allow_threads(|| {
        render_fused_reference(
            &ctx.device,
            &ctx.queue,
            &FusedReferenceDesc {
                scene: &inputs.scene,
                terrain: inputs.terrain.as_deref(),
                region: Aabb::new([lo.0, lo.1, lo.2], [hi.0, hi.1, hi.2]),
                cam_origin: [cam_origin.0, cam_origin.1, cam_origin.2],
                cam_look_at: [cam_look_at.0, cam_look_at.1, cam_look_at.2],
                cam_up: [cam_up.0, cam_up.1, cam_up.2],
                fov_y_deg,
                sun_azimuth_deg,
                sun_elevation_deg,
                sun_intensity,
                sun_color: [sun_color.0, sun_color.1, sun_color.2],
                width,
                height,
                spp_frames: frames,
                seed,
            },
        )
    })?;
    let (az, el) = (sun_azimuth_deg.to_radians(), sun_elevation_deg.to_radians());
    let toward_sun = [az.cos() * el.cos(), el.sin(), az.sin() * el.cos()];
    let pixels = out.depth.len();
    let classes: Vec<u8> = (0..pixels)
        .map(|i| match out.class(i) {
            ReceiverClass::Miss => 0,
            ReceiverClass::Terrain => 3,
            ReceiverClass::Splat => 4,
            ReceiverClass::Lidar => 5,
        })
        .collect();
    let shadow: Vec<i8> = out
        .shadow_mask(toward_sun, min_sun_cosine)
        .into_iter()
        .map(|mask| match mask {
            None => -1,
            Some(false) => 0,
            Some(true) => 1,
        })
        .collect();
    let (h, w) = (height as usize, width as usize);
    let d = PyDict::new_bound(py);
    for (name, values) in [
        ("radiance", out.radiance),
        ("albedo", out.albedo),
        ("normal", out.normal),
    ] {
        set_frame_array(&d, name, values, [h, w, 3])?;
    }
    set_frame_array(&d, "depth", out.depth, [h, w])?;
    set_frame_array(&d, "receiver_class", classes, [h, w])?;
    set_frame_array(&d, "shadow", shadow, [h, w])?;
    set_dict_fields!(d, out; terrain_triangles, splat_proxies, lidar_proxies);
    // fused_reference.path_trace is recorded inside the reference tracer.
    certificate_capture.finish();
    crate::core::certificate::emit_certificate_for_kwarg(py, certificate.as_ref())?;
    Ok(d.into())
}
}
