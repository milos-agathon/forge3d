use crate::core::error::{runtime_error, detailed_context, OrError as _, runtime_context};
use super::super::*;
use crate::core::resource_tracker::TrackedTexture;

#[pyclass(module = "forge3d._forge3d", name = "AovFrame")]
pub struct AovFrame {
    gpu_generation: Option<Arc<crate::core::gpu::GpuGeneration>>,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    albedo_texture: Option<crate::core::resource_tracker::TrackedTexture>,
    normal_texture: Option<crate::core::resource_tracker::TrackedTexture>,
    depth_texture: Option<crate::core::resource_tracker::TrackedTexture>,
    transmittance_texture: Option<crate::core::resource_tracker::TrackedTexture>,
    in_scatter_texture: Option<crate::core::resource_tracker::TrackedTexture>,
    cloud_shadow_texture: Option<crate::core::resource_tracker::TrackedTexture>,
    optical_depth_texture: Option<crate::core::resource_tracker::TrackedTexture>,
    media_diagnostics_json: Option<String>,
    /// VERITAS: per-pixel VT source-id map (R32Uint, 0 == SOURCE_ID_NONE).
    /// Registry/ledger accounting is owned by the `TrackedTexture` wrapper.
    source_id_texture: Option<crate::core::resource_tracker::TrackedTexture>,
    visibility_depth: Option<[crate::core::resource_tracker::TrackedTexture; 2]>,
    interactive_surface_kind: Option<crate::core::resource_tracker::TrackedTexture>,
    building_ids: Option<crate::core::resource_tracker::TrackedTexture>,
    class_indices: Option<Arc<crate::core::resource_tracker::TrackedTexture>>,
    class_history_source: Option<[u8; 32]>,
    width: u32,
    height: u32,
}

#[cfg(feature = "images")]
fn build_terrain_exr_channels(
    beauty: &[f32],
    albedo: Option<&[f32]>,
    normal: Option<&[f32]>,
    depth: Option<&[f32]>,
    media: [Option<&[f32]>; 4],
) -> anyhow::Result<Vec<exr_write::ExrChannelData>> {
    let mut channels = exr_write::rgba_channels::<4>("beauty", beauty)?;
    for (name, values) in [("albedo", albedo), ("normal", normal)] {
        apply_if!(let Some(rgba) = values =>
            channels.extend(exr_write::rgba_channels::<3>(name, rgba)?));
    }
    apply_if!(let Some(values) = depth =>
        channels.extend(exr_write::scalar_channels("depth", values)?));
    for (name, values) in [
        "transmittance",
        "in_scatter",
        "cloud_shadow",
        "optical_depth",
    ]
    .into_iter()
    .zip(media)
    {
        apply_if!(let Some(rgba) = values =>
            channels.extend(exr_write::rgba_channels::<3>(name, rgba)?));
    }

    Ok(channels)
}

impl AovFrame {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        albedo_texture: Option<crate::core::resource_tracker::TrackedTexture>,
        normal_texture: Option<crate::core::resource_tracker::TrackedTexture>,
        depth_texture: Option<crate::core::resource_tracker::TrackedTexture>,
        transmittance_texture: Option<crate::core::resource_tracker::TrackedTexture>,
        in_scatter_texture: Option<crate::core::resource_tracker::TrackedTexture>,
        cloud_shadow_texture: Option<crate::core::resource_tracker::TrackedTexture>,
        optical_depth_texture: Option<crate::core::resource_tracker::TrackedTexture>,
        media_diagnostics_json: Option<String>,
        source_id_texture: Option<crate::core::resource_tracker::TrackedTexture>,
        width: u32,
        height: u32,
    ) -> Self {
        Self {
            gpu_generation: None,
            device,
            queue,
            albedo_texture,
            normal_texture,
            depth_texture,
            transmittance_texture,
            in_scatter_texture,
            cloud_shadow_texture,
            optical_depth_texture,
            media_diagnostics_json,
            source_id_texture,
            visibility_depth: None,
            interactive_surface_kind: None,
            building_ids: None,
            class_indices: None,
            class_history_source: None,
            width,
            height,
        }
    }

    frame_access!();

    pub(crate) fn with_visibility_depth(
        mut self,
        depth: Option<[crate::core::resource_tracker::TrackedTexture; 2]>,
    ) -> Self {
        self.visibility_depth = depth;
        self
    }

    pub(crate) fn with_building_ids(mut self, ids: Option<TrackedTexture>) -> Self {
        self.building_ids = ids;
        self
    }

    pub(crate) fn with_interactive_surface_kind(mut self, kind: TrackedTexture) -> Self {
        self.interactive_surface_kind = Some(kind);
        self
    }

    pub(crate) fn with_class_indices(mut self, history_source: Option<[u8; 32]>) -> Self {
        self.class_indices = self.source_id_texture.take().map(Arc::new);
        self.class_history_source = history_source;
        self
    }

    pub(crate) fn categorical_history(
        &self,
        device: &Arc<wgpu::Device>,
        source: [u8; 32],
    ) -> Option<Arc<crate::core::resource_tracker::TrackedTexture>> {
        return_if!(Arc::ptr_eq(&self.device, device) && self.class_history_source == Some(source) =>
            self.class_indices.clone());
        None
    }

    fn read_texture_rgba_f32(&self, texture: &wgpu::Texture) -> anyhow::Result<Vec<f32>> {
        self.check_gpu_generation()?;
        self.read_hdr(texture, wgpu::TextureFormat::Rgba16Float)
        .map_err(anyhow::Error::msg)
    }

    fn read_depth_data(&self) -> anyhow::Result<Vec<f32>> {
        let rgba = self.read_rgba_aov(self.depth_texture.as_ref(), "Depth")?;
        Ok(rgba.chunks_exact(4).map(|px| px[0]).collect())
    }

    fn read_rgba_aov(
        &self,
        texture: Option<&crate::core::resource_tracker::TrackedTexture>,
        name: &str,
    ) -> anyhow::Result<Vec<f32>> {
        self.read_texture_rgba_f32(
            texture.ok_or_else(|| anyhow::anyhow!("{name} AOV not available"))?,
        )
    }

    pub(crate) fn rgba_to_rgb_array(&self, rgba: &[f32]) -> anyhow::Result<ndarray::Array3<f32>> {
        let mut rgb = Vec::with_capacity((self.width * self.height * 3) as usize);
        extend_slices!(rgb, for px in rgba.chunks_exact(4) => &px[..3]);
        ndarray::Array3::from_shape_vec((self.height as usize, self.width as usize, 3), rgb)
            .or_failure("failed to reshape RGBA buffer into RGB array")
    }

    pub(crate) fn read_all_media_rgb(&self) -> anyhow::Result<[ndarray::Array3<f32>; 4]> {
        let read = |texture, name| {
            self.read_rgba_aov(texture, name)
                .and_then(|rgba| self.rgba_to_rgb_array(&rgba))
        };
        Ok([
            read(self.transmittance_texture.as_ref(), "Transmittance")?,
            read(self.in_scatter_texture.as_ref(), "In-scatter")?,
            read(self.cloud_shadow_texture.as_ref(), "Cloud-shadow")?,
            read(self.optical_depth_texture.as_ref(), "Optical-depth")?,
        ])
    }

    /// Read the actual integrated GPU multiple-scatter luminance (alpha).
    pub(crate) fn read_in_scatter_multiple_luminance(&self) -> anyhow::Result<ndarray::Array2<f32>> {
        let rgba = self.read_rgba_aov(self.in_scatter_texture.as_ref(), "In-scatter")?;
        let values: Vec<f32> = rgba.chunks_exact(4).map(|pixel| pixel[3]).collect();
        anyhow::ensure!(values.iter().all(|v| v.is_finite() && *v >= 0.0),
            "multiple-scatter GPU readback must be finite and nonnegative");
        ndarray::Array2::from_shape_vec((self.height as usize, self.width as usize), values)
            .or_failure("failed to reshape multiple-scatter luminance")
    }

    pub(crate) fn media_diagnostics_value(&self) -> anyhow::Result<serde_json::Value> {
        serde_json::from_str(
            self.media_diagnostics_json.as_deref().or_failure("media diagnostics are unavailable")?,
        )
        .map_err(anyhow::Error::from)
    }

    fn encode_rgb_png(&self, rgb: impl Iterator<Item = [f32; 3]>) -> Vec<u8> {
        let mut bytes = Vec::with_capacity((self.width * self.height * 4) as usize);
        for [r, g, b] in rgb {
            bytes.push((r.clamp(0.0, 1.0) * 255.0).round() as u8);
            bytes.push((g.clamp(0.0, 1.0) * 255.0).round() as u8);
            bytes.push((b.clamp(0.0, 1.0) * 255.0).round() as u8);
            bytes.push(255);
        }
        bytes
    }

    fn write_png_bytes(&self, path: &str, data: &[u8]) -> PyResult<()> {
        image_write::write_png_rgba8(Path::new(path), data, self.width, self.height)
            .map_err(detailed_context("failed to write PNG"))
    }

    fn rgb_array<'py>(
        &self,
        py: Python<'py>,
        texture: Option<&crate::core::resource_tracker::TrackedTexture>,
        name: &str,
    ) -> PyResult<&'py numpy::PyArray3<f32>> {
        self.check_gpu_generation()?;
        let rgba = py
            .allow_threads(|| self.read_rgba_aov(texture, name))
            .map_err(detailed_context("readback failed"))?;
        let arr = self.rgba_to_rgb_array(&rgba).map_err(detailed_context("reshape failed"))?;
        Ok(arr.into_pyarray_bound(py).into_gil_ref())
    }

    fn save_rgb(&self, path: &str, texture: Option<&TrackedTexture>, name: &str) -> PyResult<()> {
        self.check_gpu_generation()?;
        let rgba = self
            .read_rgba_aov(texture, name).map_err(detailed_context("readback failed"))?;
        let png = self.encode_rgb_png(rgba.chunks_exact(4).map(|px| [px[0], px[1], px[2]]));
        self.write_png_bytes(path, &png)
    }
}

macro_rules! aov_presence {
    ($($getter:ident => $texture:ident),+ $(,)?) => {
        #[pymethods]
        impl AovFrame {
            $(
                #[getter]
                fn $getter(&self) -> bool {
                    self.$texture.is_some()
                }
            )+
        }
    };
}

aov_presence! {
    has_albedo => albedo_texture,
    has_normal => normal_texture,
    has_depth => depth_texture,
    has_transmittance => transmittance_texture,
    has_in_scatter => in_scatter_texture,
    has_cloud_shadow => cloud_shadow_texture,
    has_optical_depth => optical_depth_texture,
    has_source_id => source_id_texture,
}

#[pymethods]
impl AovFrame {
    #[new]
    fn py_new() -> PyResult<Self> {
        Err(PyRuntimeError::new_err(
            "AovFrame objects are constructed internally by forge3d",
        ))
    }

    #[getter]
    fn size(&self) -> (u32, u32) {
        self.dimensions()
    }

    #[getter]
    fn media_diagnostics(&self, py: Python<'_>) -> PyResult<Option<PyObject>> {
        self.media_diagnostics_json
            .as_ref()
            .map(|value| {
                py.import_bound("json")?
                    .call_method1("loads", (value,))
                    .map(Into::into)
            })
            .transpose()
    }

    /// Internal same-frame terrain and scene device depths, before/after scatter.
    fn _visibility_depth<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, numpy::PyArray2<f32>>,
        Bound<'py, numpy::PyArray2<f32>>,
    )> {
        self.check_gpu_generation()?;
        let textures = self.visibility_depth.as_ref()
            .or_runtime_error("Visibility requires single-sample, unscaled AOV rendering")?;
        let mut arrays = Vec::new();
        for texture in textures {
            let bytes = py
                .allow_threads(|| {
                    crate::core::texture_readback::read_texture_sync(
                        &self.device,
                        &self.queue,
                        texture,
                        self.width,
                        self.height,
                        wgpu::TextureFormat::Depth32Float,
                        "terrain.visibility.readback",
                    )
                }).map_err(runtime_error)?;
            let data = crate::util::map_collect(bytes.chunks_exact(4), |b| {
                f32::from_le_bytes(b.try_into().unwrap())
            });
            let array =
                ndarray::Array2::from_shape_vec((self.height as usize, self.width as usize), data)
                    .map_err(runtime_error)?;
            arrays.push(array.into_pyarray_bound(py));
        }
        let scene = arrays.pop().unwrap();
        Ok((arrays.pop().unwrap(), scene))
    }

    /// Shared G-buffer ownership: 0 background, 1 terrain, 2 scatter.
    fn _interactive_surface_kind<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, numpy::PyArray2<u8>>>> {
        self.check_gpu_generation()?;
        let_or!(Some(texture) = self.interactive_surface_kind.as_ref() => return Ok(None));
        let data = py
            .allow_threads(|| {
                crate::core::texture_readback::read_texture_sync(
                    &self.device,
                    &self.queue,
                    texture,
                    self.width,
                    self.height,
                    wgpu::TextureFormat::R8Uint,
                    "concordia.export.surface_kind.readback",
                )
            }).map_err(runtime_error)?;
        let array = ndarray::Array2::from_shape_vec((self.height as usize, self.width as usize), data)
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        Ok(Some(array.into_pyarray_bound(py)))
    }

    /// Co-written categorical palette indices, with zero for nodata/background.
    fn _class_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<u32>>> {
        self.check_gpu_generation()?;
        let texture = self.class_indices.as_ref()
            .or_runtime_error("Categorical identity is unavailable for this frame")?;
        if self.class_history_source.is_some() {
            let mut data = self.read_identity_data(py, texture)?;
            for index in &mut data {
                *index &= !crate::terrain::categorical_raster::CATEGORICAL_HISTORY_VALID;
            }
            return self.identity_array(py, data);
        }
        self.read_identity_texture(py, texture)
    }

    /// Digest the exact packed input to a later categorical history pass.
    fn _class_history_sha256(&self, py: Python<'_>) -> PyResult<String> {
        use sha2::{Digest, Sha256};

        self.check_gpu_generation()?;
        let (texture, source) = self.class_indices.as_ref().zip(self.class_history_source)
            .or_runtime_error("Categorical history is unavailable for this frame")?;
        let data = self.read_identity_data(py, texture)?;
        let mut digest = Sha256::new();
        digest.update(self.width.to_le_bytes());
        digest.update(self.height.to_le_bytes());
        digest.update(source);
        for value in data {
            digest.update(value.to_le_bytes());
        }
        Ok(format!("{:x}", digest.finalize()))
    }

    /// C01 internal co-written batch IDs: 0 terrain/sky, batch index + 1 otherwise.
    fn _building_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray2<u32>>> {
        self.check_gpu_generation()?;
        let texture = self.building_ids.as_ref()
            .or_runtime_error("Building identity was not requested for this frame")?;
        self.read_identity_texture(py, texture)
    }
}

impl AovFrame {
    fn read_identity_texture<'py>(
        &self,
        py: Python<'py>,
        texture: &wgpu::Texture,
    ) -> PyResult<Bound<'py, numpy::PyArray2<u32>>> {
        self.identity_array(py, self.read_identity_data(py, texture)?)
    }

    fn read_identity_data(&self, py: Python<'_>, texture: &wgpu::Texture) -> PyResult<Vec<u32>> {
        py
            .allow_threads(|| {
                crate::core::hdr::read_r32uint_texture(
                    &self.device,
                    &self.queue,
                    texture,
                    self.width,
                    self.height,
                )
            }).map_err(runtime_error)
    }

    fn identity_array<'py>(
        &self,
        py: Python<'py>,
        data: Vec<u32>,
    ) -> PyResult<Bound<'py, numpy::PyArray2<u32>>> {
        let array =
            ndarray::Array2::from_shape_vec((self.height as usize, self.width as usize), data)
                .map_err(runtime_error)?;
        Ok(array.into_pyarray_bound(py))
    }
}

#[pymethods]
impl AovFrame {
    /// VERITAS: per-pixel VT source-id map as a `(H, W)` uint32 array.
    /// `0` is `SOURCE_ID_NONE` (no attribution); nonzero values are the
    /// stable ids recorded in the provenance manifest's `source_table`.
    fn source_id<'py>(&self, py: Python<'py>) -> PyResult<&'py numpy::PyArray2<u32>> {
        self.check_gpu_generation()?;
        let texture = self.source_id_texture.as_ref().or_runtime_error(
            "Source-id AOV not available (enable AovSettings.source_id before rendering)",
        )?;
        let data = py
            .allow_threads(|| {
                crate::core::hdr::read_r32uint_texture(
                    &self.device,
                    &self.queue,
                    texture,
                    self.width,
                    self.height,
                )
            }).map_err(runtime_context("readback failed"))?;
        let arr =
            ndarray::Array2::from_shape_vec((self.height as usize, self.width as usize), data)
                .or_runtime_error("failed to reshape source-id buffer into numpy array")?;
        Ok(arr.into_pyarray_bound(py).into_gil_ref())
    }

    fn albedo<'py>(&self, py: Python<'py>) -> PyResult<&'py numpy::PyArray3<f32>> {
        self.rgb_array(py, self.albedo_texture.as_ref(), "Albedo")
    }

    fn normal<'py>(&self, py: Python<'py>) -> PyResult<&'py numpy::PyArray3<f32>> {
        self.rgb_array(py, self.normal_texture.as_ref(), "Normal")
    }

    fn depth<'py>(&self, py: Python<'py>) -> PyResult<&'py numpy::PyArray2<f32>> {
        self.check_gpu_generation()?;
        let data = py
            .allow_threads(|| self.read_depth_data()).map_err(detailed_context("readback failed"))?;
        let arr =
            ndarray::Array2::from_shape_vec((self.height as usize, self.width as usize), data)
                .or_runtime_error("failed to reshape depth buffer into numpy array")?;
        Ok(arr.into_pyarray_bound(py).into_gil_ref())
    }

    fn transmittance<'py>(&self, py: Python<'py>) -> PyResult<&'py numpy::PyArray3<f32>> {
        self.rgb_array(py, self.transmittance_texture.as_ref(), "Transmittance")
    }

    fn in_scatter<'py>(&self, py: Python<'py>) -> PyResult<&'py numpy::PyArray3<f32>> {
        self.rgb_array(py, self.in_scatter_texture.as_ref(), "In-scatter")
    }

    fn cloud_shadow<'py>(&self, py: Python<'py>) -> PyResult<&'py numpy::PyArray3<f32>> {
        self.rgb_array(py, self.cloud_shadow_texture.as_ref(), "Cloud-shadow")
    }

    fn optical_depth<'py>(&self, py: Python<'py>) -> PyResult<&'py numpy::PyArray3<f32>> {
        self.rgb_array(py, self.optical_depth_texture.as_ref(), "Optical-depth")
    }

    fn save_albedo(&self, path: &str) -> PyResult<()> {
        self.save_rgb(path, self.albedo_texture.as_ref(), "Albedo")
    }

    fn save_normal(&self, path: &str) -> PyResult<()> {
        self.check_gpu_generation()?;
        let rgba = self
            .read_rgba_aov(self.normal_texture.as_ref(), "Normal")
            .map_err(detailed_context("readback failed"))?;
        let png = self.encode_rgb_png(
            rgba.chunks_exact(4)
                .map(|px| [px[0] * 0.5 + 0.5, px[1] * 0.5 + 0.5, px[2] * 0.5 + 0.5]),
        );
        self.write_png_bytes(path, &png)
    }

    fn save_depth(&self, path: &str) -> PyResult<()> {
        self.check_gpu_generation()?;
        let depth = self.read_depth_data().map_err(detailed_context("readback failed"))?;
        let png = self.encode_rgb_png(depth.iter().copied().map(|value| [value, value, value]));
        self.write_png_bytes(path, &png)
    }

    fn save_transmittance(&self, path: &str) -> PyResult<()> {
        self.save_rgb(path, self.transmittance_texture.as_ref(), "Transmittance")
    }

    fn save_in_scatter(&self, path: &str) -> PyResult<()> {
        self.save_rgb(path, self.in_scatter_texture.as_ref(), "In-scatter")
    }

    fn save_cloud_shadow(&self, path: &str) -> PyResult<()> {
        self.save_rgb(path, self.cloud_shadow_texture.as_ref(), "Cloud-shadow")
    }

    fn save_optical_depth(&self, path: &str) -> PyResult<()> {
        self.save_rgb(path, self.optical_depth_texture.as_ref(), "Optical-depth")
    }

    fn save_all(&self, output_dir: &str, base_name: &str) -> PyResult<()> {
        self.check_gpu_generation()?;
        let dir = Path::new(output_dir);
        std::fs::create_dir_all(dir).map_err(runtime_context("failed to create directory"))?;

        type Save = fn(&AovFrame, &str) -> PyResult<()>;
        let surfaces: [(&str, bool, Save); 3] = [
            ("albedo", self.has_albedo(), Self::save_albedo),
            ("normal", self.has_normal(), Self::save_normal),
            ("depth", self.has_depth(), Self::save_depth),
        ];
        for (name, present, save) in surfaces {
            if present {
                let path = dir.join(format!("{base_name}_{name}.png"));
                save(self, path.to_str().unwrap())?;
            }
        }
        let media: [(&str, bool, Save); 4] = [
            ("transmittance", self.has_transmittance(), Self::save_transmittance),
            ("in_scatter", self.has_in_scatter(), Self::save_in_scatter),
            ("cloud_shadow", self.has_cloud_shadow(), Self::save_cloud_shadow),
            ("optical_depth", self.has_optical_depth(), Self::save_optical_depth),
        ];
        for (name, present, save) in media {
            if present {
                let path = dir.join(format!("{base_name}_{name}.png"));
                let path = path.to_str()
                    .or_runtime_error("media AOV output path must be valid UTF-8")?;
                save(self, path)?;
            }
        }
        Ok(())
    }

    #[cfg(feature = "images")]
    fn save_exr(&self, path: &str, beauty_frame: &crate::Frame) -> PyResult<()> {
        self.check_gpu_generation()?;
        beauty_frame.check_gpu_generation()?;
        reject_if!(beauty_frame.dimensions() != (self.width, self.height) =>
            PyValueError::new_err(format!(
                "beauty frame size {:?} does not match AOV size {:?}",
                beauty_frame.dimensions(),
                (self.width, self.height)
            )));

        let beauty = beauty_frame.read_rgba_f32()
            .map_err(detailed_context("beauty readback failed"))?;

        let read_rgba = |texture: Option<&crate::core::resource_tracker::TrackedTexture>,
                          name: &str|
         -> PyResult<Option<Vec<f32>>> {
            texture
                .map(|texture| {
                    self.read_texture_rgba_f32(texture).map_err(|err| {
                        PyRuntimeError::new_err(format!("{name} readback failed: {err:#}"))
                    })
                })
                .transpose()
        };
        let albedo = read_rgba(self.albedo_texture.as_ref(), "albedo")?;
        let normal = read_rgba(self.normal_texture.as_ref(), "normal")?;
        let depth = self
            .depth_texture
            .as_ref()
            .map(|_| {
                self.read_depth_data().map_err(detailed_context("depth readback failed"))
            })
            .transpose()?;
        let transmittance = read_rgba(self.transmittance_texture.as_ref(), "transmittance")?;
        let in_scatter = read_rgba(self.in_scatter_texture.as_ref(), "in_scatter")?;
        let cloud_shadow = read_rgba(self.cloud_shadow_texture.as_ref(), "cloud_shadow")?;
        let optical_depth = read_rgba(self.optical_depth_texture.as_ref(), "optical_depth")?;
        let channels = build_terrain_exr_channels(
            &beauty,
            albedo.as_deref(),
            normal.as_deref(),
            depth.as_deref(),
            [
                transmittance.as_deref(),
                in_scatter.as_deref(),
                cloud_shadow.as_deref(),
                optical_depth.as_deref(),
            ],
        ).map_err(detailed_context("EXR channel build failed"))?;

        exr_write::write_exr_f32_channels(Path::new(path), self.width, self.height, channels)
            .map_err(detailed_context("failed to write EXR"))?;
        Ok(())
    }

    #[cfg(not(feature = "images"))]
    fn save_exr(&self, _path: &str, _beauty_frame: &crate::Frame) -> PyResult<()> {
        Err(PyRuntimeError::new_err(
            "saving EXR files requires the 'images' feature",
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "AovFrame(width={}, height={}, albedo={}, normal={}, depth={}, transmittance={}, in_scatter={}, cloud_shadow={}, optical_depth={}, source_id={})",
            self.width,
            self.height,
            self.albedo_texture.is_some(),
            self.normal_texture.is_some(),
            self.depth_texture.is_some(),
            self.transmittance_texture.is_some(),
            self.in_scatter_texture.is_some(),
            self.cloud_shadow_texture.is_some(),
            self.optical_depth_texture.is_some(),
            self.source_id_texture.is_some()
        )
    }
}

#[cfg(all(test, feature = "images"))]
mod tests {
    use super::*;
    use exr::prelude::{read_first_flat_layer_from_file, FlatSamples};
    use std::collections::BTreeMap;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_path(name: &str) -> std::path::PathBuf {
        let mut path = std::env::temp_dir();
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before unix epoch")
            .as_nanos();
        path.push(format!(
            "forge3d_{name}_{}_{}.exr",
            std::process::id(),
            nonce
        ));
        path
    }

    fn flat_f32_channels(path: &Path) -> (usize, usize, BTreeMap<String, Vec<f32>>) {
        let image = read_first_flat_layer_from_file(path).expect("round-trip EXR should load");
        let width = image.layer_data.size.width();
        let height = image.layer_data.size.height();
        let channels = image
            .layer_data
            .channel_data
            .list
            .into_iter()
            .map(|channel| {
                let samples = match channel.sample_data {
                    FlatSamples::F32(samples) => samples,
                    other => panic!("expected f32 samples, got {other:?}"),
                };
                (channel.name.to_string(), samples)
            })
            .collect();
        (width, height, channels)
    }

    #[test]
    fn terrain_exr_channel_round_trip_preserves_names_and_values() {
        let beauty = vec![
            0.1, 0.2, 0.3, 1.0, 0.4, 0.5, 0.6, 0.75, 0.7, 0.8, 0.9, 0.5, 1.0, 0.0, 0.25, 0.125,
        ];
        let albedo = vec![
            0.9, 0.1, 0.2, 0.0, 0.8, 0.2, 0.3, 0.0, 0.7, 0.3, 0.4, 0.0, 0.6, 0.4, 0.5, 0.0,
        ];
        let normal = vec![
            0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0,
        ];
        let depth = vec![0.1, 0.3, 0.6, 0.9];

        let channels = build_terrain_exr_channels(
            &beauty,
            Some(&albedo),
            Some(&normal),
            Some(&depth),
            [None; 4],
        )
        .expect("channel assembly should succeed");
        let expected_channels: BTreeMap<String, Vec<f32>> = channels
            .iter()
            .map(|channel| (channel.name.clone(), channel.data.clone()))
            .collect();

        let path = unique_temp_path("terrain_aov_channels");
        exr_write::write_exr_f32_channels(&path, 2, 2, channels).expect("EXR write should succeed");

        let (width, height, actual_channels) = flat_f32_channels(&path);
        std::fs::remove_file(&path).ok();

        assert_eq!((width, height), (2, 2));
        assert_eq!(actual_channels, expected_channels);
    }
}
