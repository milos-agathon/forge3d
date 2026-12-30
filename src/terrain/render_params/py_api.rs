use crate::core::error::{OrError as _, value_error};
use super::*;

// Keep one row per input so a rejected point cannot shift the colors of
// subsequent points. The caller clips on the depth column before drawing.
fn projected_rows(values: &[Option<[f64; 3]>]) -> ndarray::Array2<f64> {
    ndarray::Array2::from_shape_fn((values.len(), 3), |(i, j)| {
        values[i].map_or(f64::NAN, |point| point[j])
    })
}

#[test]
fn projected_rows_keep_clipped_slots_and_screen_precision() {
    let x = 1.0 + f64::EPSILON;
    let rows = projected_rows(&[None, Some([x, 7.0, 0.25])]);
    assert_eq!(rows.dim(), (2, 3));
    assert!(rows.row(0).iter().all(|v| v.is_nan()));
    assert_eq!(rows.row(1).to_vec(), [x, 7.0, 0.25]);
    assert_eq!(projected_rows(&[]).dim(), (0, 3));
}

#[pymethods]
impl TerrainRenderParams {
    #[new]
    #[pyo3(signature = (params))]
    pub fn new(py: Python<'_>, params: Bound<'_, PyAny>) -> PyResult<Self> {
        Self::from_python_params(py, params)
    }

    /// Project terrain UV, raw height and an elevation offset through the exact
    /// camera and height transform used by the mesh/flat-clipmap terrain pass.
    #[pyo3(signature = (points, shared_frame=false))]
    pub fn project_terrain_points(
        &self,
        points: Vec<[f64; 4]>,
        shared_frame: bool,
    ) -> PyResult<Vec<Option<[f64; 3]>>> {
        let (view, proj) = self.projection_matrices(shared_frame);
        points
            .into_iter()
            .map(|point| {
                reject_if!(!point.iter().all(|value| value.is_finite()) =>
                    PyValueError::new_err("terrain projection requires finite UV/height/offset"));
                Ok(self.project_point(point, view, proj).map(|mut projected| {
                    // Compare final device depth in the same f32 representation
                    // as the GPU/proxy depth buffer. World/camera math and screen
                    // positions above retain f64 precision.
                    projected[2] = f64::from(projected[2] as f32);
                    projected
                }))
            })
            .collect()
    }

    /// Internal NumPy transport for the same projection, including f32 depth.
    #[pyo3(signature = (points, shared_frame=false))]
    fn _project_terrain_point_array<'py>(
        &self,
        py: Python<'py>,
        points: numpy::PyReadonlyArray2<'py, f64>,
        shared_frame: bool,
    ) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        use numpy::IntoPyArray;
        let rows = points.as_array();
        reject_if!(rows.ncols() != 4 =>
            PyValueError::new_err("terrain projection requires an Nx4 array"));
        let batch = rows
            .outer_iter()
            .map(|r| [r[0], r[1], r[2], r[3]])
            .collect();
        let values = self.project_terrain_points(batch, shared_frame)?;
        Ok(projected_rows(&values).into_pyarray_bound(py))
    }

    /// Rasterize the DEM triangles once without crossing Python for every cell.
    #[pyo3(signature = (heightmap, size_px, nodata_height_below=None, occluders=None, shared_frame=false))]
    pub fn project_terrain_depth<'py>(
        &self,
        py: Python<'py>,
        heightmap: numpy::PyReadonlyArray2<'py, f32>,
        size_px: (usize, usize),
        nodata_height_below: Option<f32>,
        occluders: Option<Vec<[[f64; 3]; 3]>>,
        shared_frame: bool,
    ) -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
        let dem = heightmap.as_array();
        let (rows, cols) = dem.dim();
        let (width, height) = size_px;
        if rows < 2 || cols < 2 || width == 0 || height == 0 || !dem.iter().all(|v| v.is_finite()) {
            return Err(PyValueError::new_err(
                "depth projection requires a finite 2D terrain and positive viewport",
            ));
        }
        let count = width.checked_mul(height).or_value_error("depth viewport overflow")?;
        let (view, proj) = self.projection_matrices(shared_frame);
        // The production procedural mesh samples a bilinear DEM on a 512
        // vertex grid, with the (0,0)-(1,1) diagonal. A DEM-cell triangle
        // approximation is not coplanar with that mesh. Use the production
        // sampling/tessellation for shared-frame cartographic visibility.
        let (raster_rows, raster_cols) = select_value!(shared_frame =>
            (512, 512); otherwise (rows, cols));
        let sample = |row: usize, col: usize| -> f64 {
            let x = col as f64 / (raster_cols - 1) as f64 * (cols - 1) as f64;
            let y = row as f64 / (raster_rows - 1) as f64 * (rows - 1) as f64;
            let x0 = x.floor() as usize;
            let y0 = y.floor() as usize;
            let x1 = (x0 + 1).min(cols - 1);
            let y1 = (y0 + 1).min(rows - 1);
            let (tx, ty) = (x - x0 as f64, y - y0 as f64);
            if let Some(limit) = nodata_height_below {
                let taps = [
                    (dem[[y0, x0]], (1.0 - tx) * (1.0 - ty)),
                    (dem[[y0, x1]], tx * (1.0 - ty)),
                    (dem[[y1, x0]], (1.0 - tx) * ty),
                    (dem[[y1, x1]], tx * ty),
                ];
                if taps.iter().any(|(h, _)| *h < limit) {
                    let (sum, support) = taps
                        .into_iter()
                        .filter(|(h, _)| *h >= limit)
                        .fold((0.0, 0.0), |(sum, w), (h, v)| {
                            (sum + f64::from(h) * v, w + v)
                        });
                    return select_value!(support >= 0.5 => sum / support; otherwise f64::NAN);
                }
            }
            let top = f64::from(dem[[y0, x0]]) * (1.0 - tx) + f64::from(dem[[y0, x1]]) * tx;
            let bottom = f64::from(dem[[y1, x0]]) * (1.0 - tx) + f64::from(dem[[y1, x1]]) * tx;
            top * (1.0 - ty) + bottom * ty
        };
        // Only two projected rows are live, independent of DEM size.
        let mut previous = Vec::with_capacity(raster_cols);
        let mut current = Vec::with_capacity(raster_cols);
        let mut depth = vec![1.0f32; count];
        for row in 0..raster_rows {
            current.clear();
            for col in 0..raster_cols {
                let value = self.project_point(
                    [
                        col as f64 / (raster_cols - 1) as f64,
                        row as f64 / (raster_rows - 1) as f64,
                        sample(row, col),
                        0.0,
                    ],
                    view,
                    proj,
                );
                current.push(value.map(|p| {
                    [
                        p[0] * width as f64 / f64::from(self.size_px.0),
                        p[1] * height as f64 / f64::from(self.size_px.1),
                        p[2],
                    ]
                }));
            }
            if row > 0 {
                for col in 0..raster_cols - 1 {
                    let triangles = if shared_frame {
                        [
                            [(row - 1, col), (row - 1, col + 1), (row, col + 1)],
                            [(row - 1, col), (row, col + 1), (row, col)],
                        ]
                    } else {
                        [
                            [(row - 1, col), (row - 1, col + 1), (row, col)],
                            [(row - 1, col + 1), (row, col + 1), (row, col)],
                        ]
                    };
                    for indices in triangles {
                        let triangle =
                            indices.map(|(y, x)| if y == row { current[x] } else { previous[x] });
                        apply_if!(let [Some(a), Some(b), Some(c)] = triangle =>
                            super::projection::raster_triangle(&mut depth, width, height, [a, b, c]));
                    }
                }
            }
            std::mem::swap(&mut previous, &mut current);
        }
        for triangle in occluders.unwrap_or_default() {
            reject_if!(!triangle.iter().flatten().all(|v| v.is_finite()) =>
                PyValueError::new_err("occluder triangles must be finite world positions"));
            let triangle = triangle.map(|point| {
                let clip = proj * view * glam::DVec3::from_array(point).extend(1.0);
                return_if!(clip.w <= 0.0 => None);
                let ndc = clip.truncate() / clip.w;
                Some([
                    (ndc.x + 1.0) * width as f64 * 0.5,
                    (1.0 - ndc.y) * height as f64 * 0.5,
                    ndc.z,
                ])
            });
            apply_if!(let [Some(a), Some(b), Some(c)] = triangle =>
                super::projection::raster_triangle(&mut depth, width, height, [a, b, c]));
        }
        use numpy::IntoPyArray;
        let array = ndarray::Array2::from_shape_vec((height, width), depth).map_err(value_error)?;
        Ok(array.into_pyarray_bound(py))
    }

    /// Recover the visible terrain UV at each depth pixel using the same camera.
    #[pyo3(signature = (depth, shared_frame=false))]
    pub fn unproject_terrain_depth<'py>(
        &self,
        py: Python<'py>,
        depth: numpy::PyReadonlyArray2<'py, f32>,
        shared_frame: bool,
    ) -> PyResult<Bound<'py, numpy::PyArray3<f32>>> {
        let depth = depth.as_array();
        let (height, width) = depth.dim();
        reject_if! {
            width == 0
                || height == 0
                || !depth
                    .iter()
                    .all(|z| z.is_finite() && (0.0..=1.0).contains(z)) => PyValueError::new_err(
                "unprojection requires finite normalized device depth",
            ),
        }
        let (view, proj) = self.projection_matrices(shared_frame);
        let inverse = (proj * view).inverse();
        let mut uv = ndarray::Array3::from_elem((height, width, 2), f32::NAN);
        for (row, col) in crate::util::grid_indices(0..height, 0..width) {
            let z = depth[[row, col]];
            continue_if!(z == 1.0);
            let world = inverse
                * glam::DVec4::new(
                    (col as f64 + 0.5) * 2.0 / width as f64 - 1.0,
                    1.0 - (row as f64 + 0.5) * 2.0 / height as f64,
                    f64::from(z),
                    1.0,
                );
            if world.is_finite() && world.w != 0.0 {
                // These are final normalized texture UVs for screen pixels,
                // not absolute or terrain-local world-coordinate storage.
                uv[[row, col, 0]] =
                    (world.x / world.w / f64::from(self.terrain_span) + 0.5) as f32;
                uv[[row, col, 1]] =
                    (world.y / world.w / f64::from(self.terrain_span) + 0.5) as f32;
            }
        }
        use numpy::IntoPyArray;
        Ok(uv.into_pyarray_bound(py))
    }

    #[getter]
    pub fn vt_store(&self) -> Option<String> {
        self.vt_store_path.clone()
    }

    #[getter]
    pub fn height_curve_lut(&self) -> Option<Vec<f32>> {
        self.height_curve_lut
            .as_ref()
            .map(|lut| lut.as_ref().clone())
    }

    #[getter]
    pub fn media<'py>(&self, py: Python<'py>) -> PyResult<Option<Py<PyAny>>> {
        self.media
            .as_ref()
            .map(|medium| {
                let wrapper = py
                    .import_bound("forge3d.media")?
                    .getattr("Medium")?
                    .call_method1("_from_native", (medium.clone_ref(py),))?;
                Ok(wrapper.unbind())
            })
            .transpose()
    }

    #[getter]
    pub fn material_map_paths(&self) -> std::collections::BTreeMap<String, String> {
        let mut paths = std::collections::BTreeMap::new();
        apply_if! {
            let Some(path) = self.decoded.materials.albedo_path.as_ref() =>
                paths.insert("albedo".to_string(), path.clone()),
            let Some(path) = self.decoded.materials.normal_path.as_ref() =>
                paths.insert("normal".to_string(), path.clone()),
            let Some(path) = self.decoded.materials.roughness_path.as_ref() =>
                paths.insert("roughness".to_string(), path.clone()),
            let Some(path) = self.decoded.materials.mask_path.as_ref() =>
                paths.insert("mask".to_string(), path.clone()),
        }
        paths
    }

    #[getter]
    fn _albedo_linear_light(&self) -> bool {
        self.decoded.materials.albedo_linear_light
    }

    pub fn screen_space_settings(&self, py: Python<'_>) -> PyResult<PyObject> {
        let settings = &self.decoded.screen_space;
        let dict = pyo3::types::PyDict::new_bound(py);
        set_dict_fields!(dict, settings;
            enabled, ssao_enabled, ssao_radius, ssao_intensity, ssgi_enabled, ssgi_intensity,
            ssr_enabled, ssr_intensity, taa_enabled, temporal_alpha
        );
        Ok(dict.into_py(py))
    }

    fn __repr__(&self) -> String {
        format!(
            "TerrainRenderParams(size_px=({},{}) , overlays={}, msaa_samples={})",
            self.size_px.0,
            self.size_px.1,
            self.overlays.len(),
            self.msaa_samples
        )
    }
}

macro_rules! terrain_parameter_getters {
    (
        values { $($(#[$attr:meta])* $name:ident: $ty:ty $(=> $method:ident())?,)+ }
        python_objects { $($object:ident),+ $(,)? }
    ) => {
        #[pymethods]
        impl TerrainRenderParams {
            $(
                $(#[$attr])*
                #[getter]
                pub fn $name(&self) -> $ty {
                    self.$name$(.$method())?
                }
            )+
            $(
                #[getter]
                pub fn $object<'py>(&self, py: Python<'py>) -> Py<PyAny> {
                    self.$object.clone_ref(py)
                }
            )+
        }
    };
}

terrain_parameter_getters! {
    values {
        size_px: (u32, u32),
        render_scale: f32,
        msaa_samples: u32,
        z_scale: f32,
        cam_target: [f32; 3],
        cam_radius: f32,
        cam_phi_deg: f32,
        cam_theta_deg: f32,
        cam_gamma_deg: f32,
        fov_y_deg: f32,
        clip: (f32, f32),
        exposure: f32,
        gamma: f32,
        colormap_strength: f32,
        hue_variation_strength: f32,
        material_slope_bias: f32,
        nodata_height_below: Option<f32>,
        /// P5: Get AO weight (0.0 = no AO, 1.0 = full AO)
        ao_weight: f32,
        height_curve_strength: f32,
        height_curve_power: f32,
        /// P5-L: Lambert contrast parameter [0,1] for gradient enhancement
        lambert_contrast: f32,
        /// P6.1: Use Rgba8UnormSrgb for colormap texture (correct color space sampling)
        colormap_srgb: bool,
        /// P6.1: Use exact linear_to_srgb() instead of pow-gamma for output encoding
        output_srgb_eotf: bool,
        prefetch_horizon_ms: f32,
        vt_upload_budget_bytes: u64,
        /// P7: Debug mode for projection probes (0=normal, 40=view-depth, 41=NDC depth, 42=view-pos XYZ)
        debug_mode: u32,
        /// M1: Accumulation AA sample count (1 = no AA, 16/64/256 typical for offline)
        aa_samples: u32,
        /// M1: Accumulation AA seed for deterministic jitter (None = default sequence)
        aa_seed: Option<u64>,
        terrain_data_revision: Option<u64>,
        albedo_mode: &str => as_str(),
        material_layer_centers: Option<Vec<f32>> => clone(),
        height_curve_mode: &str => as_str(),
        /// Camera mode; `mesh:zup:dem` opts into DEM-driven procedural grid density.
        camera_mode: &str => as_str(),
        culling: &str => as_str(),
        shading: &str => as_str(),
        terrain_shading_model: &str => as_str(),
        overlays: Vec<Py<crate::core::overlay_layer::OverlayLayer>> => clone(),
    }
    python_objects {
        light, ibl, shadows, triplanar, pom, lod, sampling, clamp, python_object,
    }
}
