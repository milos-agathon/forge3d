use crate::core::gpu_types::{DeviceSetup as _, QueueUpload as _};
use std::{collections::hash_map::DefaultHasher, hash::{Hash, Hasher}};

use super::*;
use crate::core::texture_layout::pad_material_map_rows;
use crate::core::resource_tracker::{tracked_uniform_buffer, TrackedBuffer, TrackedTexture};

fn material_map_image(
    path: &str,
    snapshots: Option<&std::collections::BTreeMap<String, Vec<u8>>>,
) -> Result<image::DynamicImage> {
    // Cached renders decode exactly the bytes used for their key.
    match snapshots {
        Some(snapshots) => {
            let bytes = snapshots.get(path)
                .ok_or_else(|| anyhow!("Missing terrain material snapshot '{path}'"))?;
            let format = image::ImageFormat::from_path(path)?;
            Ok(image::load_from_memory_with_format(bytes, format)?)
        }
        None => Ok(image::open(path)?),
    }
}

pub(in crate::terrain::renderer) struct UploadedHeightInputs {
    pub(in crate::terrain::renderer) width: u32,
    pub(in crate::terrain::renderer) height: u32,
    pub(in crate::terrain::renderer) heightmap_data: Vec<f32>,
    pub(in crate::terrain::renderer) terrain_data_hash: u64,
    pub(in crate::terrain::renderer) heightmap_texture: Arc<TrackedTexture>,
    pub(in crate::terrain::renderer) heightmap_view: wgpu::TextureView,
    pub(in crate::terrain::renderer) _water_mask_texture: Option<Arc<TrackedTexture>>,
    pub(in crate::terrain::renderer) water_mask_view_uploaded: Option<wgpu::TextureView>,
    pub(in crate::terrain::renderer) water_mask_max: f32,
}

pub(in crate::terrain::renderer) struct MaterialMapResources {
    _normal_texture: TrackedTexture,
    normal_view: wgpu::TextureView,
    _roughness_texture: TrackedTexture,
    roughness_view: wgpu::TextureView,
    _albedo_texture: TrackedTexture,
    albedo_view: wgpu::TextureView,
    _mask_texture: TrackedTexture,
    mask_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

pub(in crate::terrain::renderer) struct PreparedMaterials {
    pub(in crate::terrain::renderer) gpu_materials:
        Arc<crate::render::material_set::GpuMaterialSet>,
    pub(in crate::terrain::renderer) shading_buffer: TrackedBuffer,
    pub(in crate::terrain::renderer) shading_uniforms: Vec<f32>,
    pub(in crate::terrain::renderer) overlay_buffer: TrackedBuffer,
    pub(in crate::terrain::renderer) overlay_binding: OverlayBinding,
    pub(in crate::terrain::renderer) fallback_colormap_view: Option<wgpu::TextureView>,
    pub(in crate::terrain::renderer) material_maps: MaterialMapResources,
    pub(in crate::terrain::renderer) terrain_trace_albedo: [f32; 3],
    _detail_normal_texture: Option<TrackedTexture>,
    pub(in crate::terrain::renderer) detail_normal_view: Option<wgpu::TextureView>,
}

impl PreparedMaterials {
    field_getters! {
        pub(in crate::terrain::renderer) fn material_view(&self) -> &wgpu::TextureView = &gpu_materials.view;

        pub(in crate::terrain::renderer) fn material_sampler(&self) -> &wgpu::Sampler = &gpu_materials.sampler;
    }

    pub(in crate::terrain::renderer) fn colormap_view(&self) -> &wgpu::TextureView {
        select_value!(let Some(lut) = self.overlay_binding.lut.as_ref() =>
            &lut.view; otherwise self.fallback_colormap_view.as_ref().unwrap())
    }

    pub(in crate::terrain::renderer) fn colormap_sampler(&self) -> &wgpu::Sampler {
        select_value!(let Some(lut) = self.overlay_binding.lut.as_ref() =>
            &lut.sampler; otherwise &self.gpu_materials.sampler)
    }

    pub(in crate::terrain::renderer) fn categorical_view(&self) -> Option<&wgpu::TextureView> {
        self.overlay_binding.lut.as_ref()?.categorical.as_ref()?.view()
    }

    pub(in crate::terrain::renderer) fn has_categorical(&self) -> bool {
        self.overlay_binding.lut.as_ref().is_some_and(|lut| lut.categorical.is_some())
    }

    field_getters! {
        pub(in crate::terrain::renderer) fn material_normal_view(&self) -> &wgpu::TextureView = &material_maps.normal_view;

        pub(in crate::terrain::renderer) fn material_roughness_view(&self) -> &wgpu::TextureView = &material_maps.roughness_view;

        pub(in crate::terrain::renderer) fn material_albedo_view(&self) -> &wgpu::TextureView = &material_maps.albedo_view;

        pub(in crate::terrain::renderer) fn material_mask_view(&self) -> &wgpu::TextureView = &material_maps.mask_view;

        pub(in crate::terrain::renderer) fn material_map_sampler(&self) -> &wgpu::Sampler = &material_maps.sampler;
    }
}

impl TerrainScene {
    pub(in crate::terrain::renderer) fn prepare_height_inputs(
        &mut self,
        heightmap: PyReadonlyArray2<f32>,
        water_mask: Option<PyReadonlyArray2<f32>>,
        params: &crate::terrain::render_params::TerrainRenderParams,
    ) -> Result<UploadedHeightInputs> {
        let heightmap_array = heightmap.as_array();
        reject_if! {
            params.water_optics.physical
                && water_mask.is_some()
                && !is_mesh_camera_mode(&params.camera_mode) => anyhow!(
                "physical water optics currently requires a mesh camera"
            ),
        }
        if params.water_optics.physical {
            if let Some(mask) = water_mask.as_ref() {
                let mask_array = mask.as_array();
                reject_if! {
                    mask_array.shape() != heightmap_array.shape()
                        || mask_array
                            .iter()
                            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v)) =>
                        anyhow!("physical water mask must be finite, in [0, 1], and match heightmap"),
                }
            }
        }
        let (height, width) = (heightmap_array.shape()[0], heightmap_array.shape()[1]);
        reject_if!(width == 0 || height == 0 => anyhow!("Heightmap dimensions must be > 0"));
        if params.water_optics.physical {
            reject_if!(for (name, shape) in [
                (
                    "height",
                    params
                        .water_optics
                        .surface_height
                        .as_ref()
                        .map(|r| (r.len(), r[0].len())),
                ),
                (
                    "normals",
                    params
                        .water_optics
                        .surface_normals
                        .as_ref()
                        .map(|r| (r.len(), r[0].len())),
                ),
            ]; shape.is_some_and(|s| s != (height, width)) =>
                    anyhow!("water {name} grid must match heightmap ({height}, {width})"));
        }

        let heightmap_data: Vec<_> = heightmap_array.iter().map(|&v| {
            if v.is_finite() && !params.nodata_height_below.is_some_and(|lo| v < lo) { v } else { f32::NAN }
        }).collect();
        reject_if!(!heightmap_data.iter().any(|v| v.is_finite()) =>
            anyhow!("terrain has no finite heights above the nodata threshold"));
        let terrain_data_hash = if let Some(revision) = params.terrain_data_revision {
            // Caller-managed revisions let probe preparation skip per-sample hashing.

            let mut hasher = DefaultHasher::new();
            (width as u32, height as u32).hash(&mut hasher);
            revision.hash(&mut hasher);
            if let Some(threshold) = params.nodata_height_below { threshold.to_bits().hash(&mut hasher); }
            hasher.finish()
        } else {
            let mut hasher = DefaultHasher::new();
            (width as u32, height as u32).hash(&mut hasher);
            for height in &heightmap_data {
                height.to_bits().hash(&mut hasher);
            }
            hasher.finish()
        };
        let heightmap_texture = Arc::new(self.upload_heightmap_texture(
            width as u32,
            height as u32,
            &heightmap_data,
        )?);
        let heightmap_view = heightmap_texture.default_view();
        if self.coarse_ao_required(params) {
            self.compute_coarse_ao_from_heightmap(width as u32, height as u32, &heightmap_data)?;
        } else {
            // Release a previous render's AO rather than retaining stale samples.
            // The existing white fallback remains bound when coarse AO is unused.
            assign_fields!(self; value None => coarse_ao_view, coarse_ao_texture);
        }

        let mut water_mask_max = 0.0;
        let (water_mask_texture, water_mask_view_uploaded) = if let Some(mask) = water_mask {
            let mask_array = mask.as_array();
            if mask_array.shape() == heightmap_array.shape() {
                let mut mask_bytes = Vec::with_capacity(width * height);
                let mut water_count = 0usize;
                let mut has_gradient = false;
                for value in mask_array.iter() {
                    let v = value.clamp(0.0, 1.0);
                    if v > 0.0 {
                        water_count += 1;
                        apply_if!(v > 0.01 && v < 0.99 => has_gradient = true)
                    }
                    mask_bytes.push((v * 255.0) as u8);
                }
                log::info!(
                    target: "terrain.water",
                    "Uploading water mask: {}x{}, {} water pixels ({:.2}%), distance_encoded={}",
                    width, height, water_count,
                    100.0 * water_count as f64 / (width * height) as f64,
                    has_gradient
                );
                let tex = if params.water_optics.physical {
                    let mask_values: Vec<f32> =
                        mask_bytes.iter().map(|v| f32::from(*v) / 255.0).collect();
                    self.upload_water_surface(width as u32, height as u32, params, &mask_values)?
                        .0
                } else {
                    self.upload_water_mask_texture(width as u32, height as u32, &mask_bytes)?
                };
                water_mask_max = f32::from(mask_bytes.iter().copied().max().unwrap_or(0)) / 255.0;
                let view = tex.default_view();
                (Some(Arc::new(tex)), Some(view))
            } else {
                log::warn!(
                    target: "terrain.water",
                    "Water mask shape {:?} does not match heightmap shape {:?}; using fallback",
                    mask_array.shape(),
                    heightmap_array.shape()
                );
                (None, None)
            }
        } else {
            (None, None)
        };

        let inputs = UploadedHeightInputs {
            width: width as u32,
            height: height as u32,
            heightmap_data,
            terrain_data_hash,
            heightmap_texture,
            heightmap_view,
            _water_mask_texture: water_mask_texture,
            water_mask_view_uploaded,
            water_mask_max,
        };
        self.prepare_geometry(params, &inputs)?;
        Ok(inputs)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::terrain::renderer) fn prepare_frame_materials(
        &mut self,
        material_set: &crate::render::material_set::MaterialSet,
        env_maps: &crate::lighting::ibl_wrapper::IBL,
        params: &crate::terrain::render_params::TerrainRenderParams,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
        height_inputs: &UploadedHeightInputs,
        world_span: f32,
        hdr_output: bool,
        snapshots: Option<&std::collections::BTreeMap<String, Vec<u8>>>,
    ) -> Result<PreparedMaterials> {
        use crate::terrain::renderer::probes::{prepare_probes, prepare_reflection_probes};
        let dimensions = (height_inputs.width, height_inputs.height);
        prepare_probes(
            self,
            &decoded.probes,
            world_span,
            &height_inputs.heightmap_data,
            dimensions,
            params.z_scale,
            height_inputs.terrain_data_hash,
        )?;
        prepare_reflection_probes(
            self,
            &decoded.reflection_probes,
            material_set,
            env_maps,
            params,
            decoded,
            world_span,
            &height_inputs.heightmap_data,
            dimensions,
            params.z_scale,
            height_inputs.terrain_data_hash,
        )?;
        self.prepare_material_context_with_mode(material_set, params, decoded, hdr_output, snapshots)
    }

    fn prepare_material_context_with_mode(
        &self,
        material_set: &crate::render::material_set::MaterialSet,
        params: &crate::terrain::render_params::TerrainRenderParams,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
        offline_hdr_output: bool,
        snapshots: Option<&std::collections::BTreeMap<String, Vec<u8>>>,
    ) -> Result<PreparedMaterials> {
        let gpu_materials = if params.terrain_shading_model == "lambert_physical" {
            material_set.gpu_physical(&self.device, &self.queue)
        } else {
            material_set.gpu(&self.device, &self.queue)
        }
        .map_err(|err| {
            PyRuntimeError::new_err(format!("Failed to prepare material textures: {err:#}"))
        })?;
        let material_maps = self.prepare_material_map_resources(&decoded.materials, snapshots)?;
        let detail_map = option_if!(
            decoded.detail.enabled && decoded.detail.detail_strength > 0.0 =>
                self.upload_material_map_texture(
                    decoded.detail.detail_normal_path.as_deref(),
                    [128, 128, 255, 255],
                    "terrain.detail_normal",
                    wgpu::TextureFormat::Rgba8Unorm,
                    snapshots,
                )
                .map_err(|err| anyhow!("detail_normal_path: {err:#}"))?,
        );
        let (detail_normal_texture, detail_normal_view) = match detail_map {
            Some((texture, view)) => (Some(texture), Some(view)),
            None => (None, None),
        };

        let shading_uniforms =
            self.build_shading_uniforms(material_set, gpu_materials.as_ref(), params, decoded)?;
        let shading_buffer = tracked_uniform_buffer(
            self.device.as_ref(),
            "terrain.shading_buffer",
            bytemuck::cast_slice(&shading_uniforms),
        )?;

        let overlay_binding = self.extract_overlay_binding(params, offline_hdr_output)?;
        self.log_color_debug(params, &overlay_binding);

        let overlay_buffer =
            self.device.as_ref().tracked_uniform("terrain.overlay_buffer", &overlay_binding.uniform)?;

        let fallback_colormap_view = option_if!(
            overlay_binding.lut.is_none() => gpu_materials
                .texture
                .create_view(&wgpu::TextureViewDescriptor {
                    label: Some("terrain.fallback.colormap.view"),
                    format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    mip_level_count: Some(1),
                    array_layer_count: Some(1),
                    ..Default::default()
                }),
        );

        Ok(PreparedMaterials {
            gpu_materials,
            shading_buffer,
            shading_uniforms,
            overlay_buffer,
            overlay_binding,
            fallback_colormap_view,
            material_maps,
            terrain_trace_albedo: material_set
                .materials()
                .first()
                .map_or([1.0; 3], |material| {
                    [0, 1, 2].map(|i| material.base_color[i])
                }),
            _detail_normal_texture: detail_normal_texture,
            detail_normal_view,
        })
    }

    fn prepare_material_map_resources(
        &self,
        materials: &crate::terrain::render_params::MaterialLayerSettingsNative,
        snapshots: Option<&std::collections::BTreeMap<String, Vec<u8>>>,
    ) -> Result<MaterialMapResources> {
        let albedo_format = crate::core::color_composite::rgba_output_format(materials.albedo_linear_light);
        let (albedo_texture, albedo_view) = self.upload_material_map_texture(
            materials.albedo_path.as_deref(),
            [0, 0, 0, 0],
            "terrain.material_maps.albedo",
            albedo_format,
            snapshots,
        )?;
        let (normal_texture, normal_view) = self.upload_material_map_texture(
            materials.normal_path.as_deref(),
            [128, 128, 255, 255],
            "terrain.material_maps.normal",
            wgpu::TextureFormat::Rgba8Unorm,
            snapshots,
        )?;
        let (roughness_texture, roughness_view) = self.upload_material_map_texture(
            materials.roughness_path.as_deref(),
            [255, 255, 255, 255],
            "terrain.material_maps.roughness",
            wgpu::TextureFormat::Rgba8Unorm,
            snapshots,
        )?;
        let (mask_texture, mask_view) = self.upload_material_map_texture(
            materials.mask_path.as_deref(),
            [255, 255, 255, 255],
            "terrain.material_maps.mask",
            wgpu::TextureFormat::Rgba8Unorm,
            snapshots,
        )?;
        let sampler = self.device.deterministic_sampler(
            "terrain.material_maps.sampler", wgpu::FilterMode::Linear, wgpu::FilterMode::Nearest,
        );
        Ok(MaterialMapResources {
            _albedo_texture: albedo_texture,
            albedo_view,
            _normal_texture: normal_texture,
            normal_view,
            _roughness_texture: roughness_texture,
            roughness_view,
            _mask_texture: mask_texture,
            mask_view,
            sampler,
        })
    }

    fn upload_material_map_texture(
        &self,
        path: Option<&str>,
        fallback_rgba: [u8; 4],
        label: &'static str,
        format: wgpu::TextureFormat,
        snapshots: Option<&std::collections::BTreeMap<String, Vec<u8>>>,
    ) -> Result<(TrackedTexture, wgpu::TextureView)> {
        let (width, height, pixels) = if let Some(path) = path {
            let image = material_map_image(path, snapshots)
                .map_err(|err| anyhow!("Failed to load terrain material map '{}': {err}", path))?;
            let mut rgba = image.to_rgba8();
            if label == "terrain.detail_normal" {
                for p in rgba.pixels_mut() {
                    p[3] = if p.0[..3] == [0,0,0] { 0 } else { 255 };
                }
            } else if label == "terrain.material_maps.albedo" {
                for p in rgba.pixels_mut() {
                    if p[3] == 0 { p.0 = [0;4]; }
                }
            }
            let (width, height) = rgba.dimensions();
            reject_if!(width == 0 || height == 0 =>
                anyhow!("Terrain material map '{}' has zero dimensions", path));
            (width, height, rgba.into_raw())
        } else {
            (1, 1, fallback_rgba.to_vec())
        };

        let texture = self.device.as_ref().tracked_sampled_upload(label, [width, height], format)?;
        let (padded, padded_bpr) = if format == wgpu::TextureFormat::Rgba16Float {
            use crate::core::color_composite::LinearPremultiplied;
            let linear: Vec<_> = crate::util::map_collect(pixels.chunks_exact(4), |pixel| {
                LinearPremultiplied::from_srgb8(pixel).rgba16f_bits()
            });
            pad_material_map_rows(width, height, bytemuck::cast_slice(&linear), 8)
        } else {
            pad_material_map_rows(width, height, &pixels, 4)
        };
        self.queue.write_image_2d(&texture, &padded, padded_bpr, width, height);
        let view = texture.create_view(&crate::core::gpu_types::descriptor::formatted_2d_view(
            label, format,
        ));
        Ok((texture, view))
    }

    pub(in crate::terrain::renderer) fn prepare_ibl_bind_group(
        &self,
        env_maps: &crate::lighting::ibl_wrapper::IBL,
    ) -> Result<wgpu::BindGroup> {
        use crate::core::gpu_types::binding;
        let ibl_resources = env_maps.ensure_gpu_resources(&self.device, &self.queue, &self.adapter)?;
        let (sin_theta, cos_theta) = env_maps.rotation_rad().sin_cos();
        let ibl_uniforms = IblUniforms {
            intensity: env_maps.intensity.max(0.0),
            sin_theta,
            cos_theta,
            specular_mip_count: ibl_resources.specular_mip_count.max(1) as f32,
        };
        let ibl_uniform_buffer =
            self.device.as_ref().tracked_uniform("terrain.ibl_uniform_buffer", &ibl_uniforms)?;

        Ok(self.device.bind_group("terrain_pbr_pom.ibl_bind_group", &self.ibl_bind_group_layout, &[
            binding::texture(0, ibl_resources.specular_view.as_ref()),
            binding::texture(1, ibl_resources.irradiance_view.as_ref()),
            binding::sampler(2, ibl_resources.sampler.as_ref()),
            binding::texture(3, ibl_resources.brdf_view.as_ref()),
            binding::resource(4, ibl_uniform_buffer.as_entire_binding()),
        ]))
    }
}


#[cfg(test)]
mod snapshot_tests {
    #[test]
    fn material_map_decode_uses_owned_snapshot_without_reopening_source() {
        let path = "missing-source.png";
        let pixels = image::RgbaImage::from_pixel(1, 1, image::Rgba([10, 20, 30, 255]));
        let mut bytes = std::io::Cursor::new(Vec::new());
        pixels.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        let snapshots = [(path.to_string(), bytes.into_inner())].into_iter().collect();
        let decoded = super::material_map_image(path, Some(&snapshots)).unwrap();
        assert_eq!(decoded.to_rgba8(), pixels);
        assert!(super::material_map_image("absent.png", Some(&snapshots)).is_err());
    }
}
