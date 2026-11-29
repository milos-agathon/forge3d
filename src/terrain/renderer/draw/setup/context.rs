use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use super::*;
use crate::core::resource_tracker::{
    tracked_create_buffer_init, tracked_create_texture, TrackedBuffer, TrackedTexture,
};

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

fn premultiplied_drape_texels(bytes: &[u8], max_dimension: u32) -> Result<(u32, u32, &[u8])> {
    let (header, texels) = bytes
        .split_at_checked(8)
        .ok_or_else(|| anyhow!("Missing RGBA16F drape dimensions"))?;
    let width = u32::from_le_bytes(header[..4].try_into().unwrap());
    let height = u32::from_le_bytes(header[4..].try_into().unwrap());
    if width == 0 || height == 0 || width > max_dimension || height > max_dimension {
        return Err(anyhow!("Invalid RGBA16F drape dimensions {width}x{height}"));
    }
    let texel_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|count| count.checked_mul(8));
    if texel_bytes != Some(texels.len()) {
        return Err(anyhow!("Invalid RGBA16F drape payload length"));
    }
    // Nonnegative finite binary16 encodings have the same order as their
    // values. This also rejects negative channels, infinities and NaNs.
    for pixel in texels.chunks_exact(8) {
        let alpha = u16::from_le_bytes([pixel[6], pixel[7]]);
        if alpha > half::f16::ONE.to_bits()
            || pixel[..6]
                .chunks_exact(2)
                .any(|channel| u16::from_le_bytes([channel[0], channel[1]]) > alpha)
        {
            return Err(anyhow!("Expected normalized linear premultiplied RGBA16F drape texels"));
        }
    }
    Ok((width, height, texels))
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
    pub(in crate::terrain::renderer) fn material_view(&self) -> &wgpu::TextureView {
        &self.gpu_materials.view
    }

    pub(in crate::terrain::renderer) fn material_sampler(&self) -> &wgpu::Sampler {
        &self.gpu_materials.sampler
    }

    pub(in crate::terrain::renderer) fn colormap_view(&self) -> &wgpu::TextureView {
        if let Some(lut) = self.overlay_binding.lut.as_ref() {
            &lut.view
        } else {
            self.fallback_colormap_view.as_ref().unwrap()
        }
    }

    pub(in crate::terrain::renderer) fn colormap_sampler(&self) -> &wgpu::Sampler {
        if let Some(lut) = self.overlay_binding.lut.as_ref() {
            &lut.sampler
        } else {
            &self.gpu_materials.sampler
        }
    }

    pub(in crate::terrain::renderer) fn categorical_view(&self) -> Option<&wgpu::TextureView> {
        self.overlay_binding.lut.as_ref()?.categorical.as_ref()?.view()
    }

    pub(in crate::terrain::renderer) fn has_categorical(&self) -> bool {
        self.overlay_binding.lut.as_ref().is_some_and(|lut| lut.categorical.is_some())
    }

    pub(in crate::terrain::renderer) fn material_normal_view(&self) -> &wgpu::TextureView {
        &self.material_maps.normal_view
    }

    pub(in crate::terrain::renderer) fn material_roughness_view(&self) -> &wgpu::TextureView {
        &self.material_maps.roughness_view
    }

    pub(in crate::terrain::renderer) fn material_albedo_view(&self) -> &wgpu::TextureView {
        &self.material_maps.albedo_view
    }

    pub(in crate::terrain::renderer) fn material_mask_view(&self) -> &wgpu::TextureView {
        &self.material_maps.mask_view
    }

    pub(in crate::terrain::renderer) fn material_map_sampler(&self) -> &wgpu::Sampler {
        &self.material_maps.sampler
    }
}

impl TerrainScene {
    pub(in crate::terrain::renderer) fn upload_height_inputs(
        &mut self,
        heightmap: PyReadonlyArray2<f32>,
        water_mask: Option<PyReadonlyArray2<f32>>,
        params: &crate::terrain::render_params::TerrainRenderParams,
    ) -> Result<UploadedHeightInputs> {
        let heightmap_array = heightmap.as_array();
        if params.water_optics.physical
            && water_mask.is_some()
            && !is_mesh_camera_mode(&params.camera_mode)
        {
            return Err(anyhow!(
                "physical water optics currently requires a mesh camera"
            ));
        }
        if params.water_optics.physical {
            if let Some(mask) = water_mask.as_ref() {
                let mask_array = mask.as_array();
                if mask_array.shape() != heightmap_array.shape()
                    || mask_array
                        .iter()
                        .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
                {
                    return Err(anyhow!(
                        "physical water mask must be finite, in [0, 1], and match heightmap"
                    ));
                }
            }
        }
        let (height, width) = (heightmap_array.shape()[0], heightmap_array.shape()[1]);
        if width == 0 || height == 0 {
            return Err(anyhow!("Heightmap dimensions must be > 0"));
        }
        if params.water_optics.physical {
            for (name, shape) in [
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
            ] {
                if shape.is_some_and(|s| s != (height, width)) {
                    return Err(anyhow!(
                        "water {name} grid must match heightmap ({height}, {width})"
                    ));
                }
            }
        }

        let heightmap_data: Vec<_> = heightmap_array.iter().map(|&v| {
            if v.is_finite() && !params.nodata_height_below.is_some_and(|lo| v < lo) { v } else { f32::NAN }
        }).collect();
        if !heightmap_data.iter().any(|v| v.is_finite()) {
            return Err(anyhow!("terrain has no finite heights above the nodata threshold"));
        }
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
        let heightmap_view = heightmap_texture.create_view(&wgpu::TextureViewDescriptor::default());
        if self.coarse_ao_required(params) {
            self.compute_coarse_ao_from_heightmap(width as u32, height as u32, &heightmap_data)?;
        } else {
            // Release a previous render's AO rather than retaining stale samples.
            // The existing white fallback remains bound when coarse AO is unused.
            self.coarse_ao_view = None;
            self.coarse_ao_texture = None;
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
                        if v > 0.01 && v < 0.99 {
                            has_gradient = true;
                        }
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
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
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

        Ok(UploadedHeightInputs {
            width: width as u32,
            height: height as u32,
            heightmap_data,
            terrain_data_hash,
            heightmap_texture,
            heightmap_view,
            _water_mask_texture: water_mask_texture,
            water_mask_view_uploaded,
            water_mask_max,
        })
    }

    pub(in crate::terrain::renderer) fn prepare_material_context_with_mode(
        &self,
        material_set: &crate::render::material_set::MaterialSet,
        params: &crate::terrain::render_params::TerrainRenderParams,
        decoded: &crate::terrain::render_params::DecodedTerrainSettings,
        offline_hdr_output: bool,
        snapshots: Option<&std::collections::BTreeMap<String, Vec<u8>>>,
    ) -> Result<PreparedMaterials> {
        let gpu_materials = if params.terrain_shading_model == "lambert_physical" {
            material_set.gpu_physical(self.device.as_ref(), self.queue.as_ref())
        } else {
            material_set.gpu(self.device.as_ref(), self.queue.as_ref())
        }
        .map_err(|err| {
            PyRuntimeError::new_err(format!("Failed to prepare material textures: {err:#}"))
        })?;
        let material_maps = self.prepare_material_map_resources(&decoded.materials, snapshots)?;
        let detail_map = if decoded.detail.enabled && decoded.detail.detail_strength > 0.0 {
            Some(
                self.upload_material_map_texture(
                    decoded.detail.detail_normal_path.as_deref(),
                    [128, 128, 255, 255],
                    "terrain.detail_normal",
                    wgpu::TextureFormat::Rgba8Unorm,
                    snapshots,
                )
                .map_err(|err| anyhow!("detail_normal_path: {err:#}"))?,
            )
        } else {
            None
        };
        let (detail_normal_texture, detail_normal_view) = match detail_map {
            Some((texture, view)) => (Some(texture), Some(view)),
            None => (None, None),
        };

        let shading_uniforms =
            self.build_shading_uniforms(material_set, gpu_materials.as_ref(), params, decoded)?;
        let shading_buffer = tracked_create_buffer_init(
            self.device.as_ref(),
            &wgpu::util::BufferInitDescriptor {
                label: Some("terrain.shading_buffer"),
                contents: bytemuck::cast_slice(&shading_uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        )?;

        let overlay_binding = self.extract_overlay_binding(params, offline_hdr_output);
        self.log_color_debug(params, &overlay_binding);

        let overlay_buffer = tracked_create_buffer_init(
            self.device.as_ref(),
            &wgpu::util::BufferInitDescriptor {
                label: Some("terrain.overlay_buffer"),
                contents: bytemuck::bytes_of(&overlay_binding.uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        )?;

        let fallback_colormap_view = if overlay_binding.lut.is_none() {
            Some(
                gpu_materials
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor {
                        label: Some("terrain.fallback.colormap.view"),
                        format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        aspect: wgpu::TextureAspect::All,
                        base_mip_level: 0,
                        mip_level_count: Some(1),
                        base_array_layer: 0,
                        array_layer_count: Some(1),
                    }),
            )
        } else {
            None
        };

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
                    [
                        material.base_color[0],
                        material.base_color[1],
                        material.base_color[2],
                    ]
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
        let albedo_format = if materials.albedo_linear_light {
            wgpu::TextureFormat::Rgba16Float
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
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
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("terrain.material_maps.sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: crate::core::gpu::deterministic_filter_mode(wgpu::FilterMode::Linear),
            min_filter: crate::core::gpu::deterministic_filter_mode(wgpu::FilterMode::Linear),
            mipmap_filter: crate::core::gpu::deterministic_filter_mode(wgpu::FilterMode::Nearest),
            ..Default::default()
        });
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
        if let Some(path) = path.filter(|path| {
            format == wgpu::TextureFormat::Rgba16Float && path.ends_with(".rgba16f")
        }) {
            let owned;
            let bytes = match snapshots {
                Some(maps) => maps
                    .get(path)
                    .ok_or_else(|| anyhow!("Missing terrain material snapshot '{path}'"))?,
                None => {
                    owned = std::fs::read(path)?;
                    &owned
                }
            };
            let (width, height, texels) =
                premultiplied_drape_texels(bytes, self.device.limits().max_texture_dimension_2d)?;
            return self.upload_material_map_texels(width, height, texels, label, format);
        }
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
            if width == 0 || height == 0 {
                return Err(anyhow!(
                    "Terrain material map '{}' has zero dimensions",
                    path
                ));
            }
            (width, height, rgba.into_raw())
        } else {
            (1, 1, fallback_rgba.to_vec())
        };

        if format == wgpu::TextureFormat::Rgba16Float {
            use crate::core::color_composite::LinearPremultiplied;
            let linear: Vec<_> = pixels
                .chunks_exact(4)
                .map(|pixel| LinearPremultiplied::from_srgb8(pixel).rgba16f_bits())
                .collect();
            self.upload_material_map_texels(
                width,
                height,
                bytemuck::cast_slice(&linear),
                label,
                format,
            )
        } else {
            self.upload_material_map_texels(width, height, &pixels, label, format)
        }
    }

    fn upload_material_map_texels(
        &self,
        width: u32,
        height: u32,
        pixels: &[u8],
        label: &'static str,
        format: wgpu::TextureFormat,
    ) -> Result<(TrackedTexture, wgpu::TextureView)> {
        let texture = tracked_create_texture(
            self.device.as_ref(),
            &wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
        )?;
        let pixel_bytes = if format == wgpu::TextureFormat::Rgba16Float {
            8
        } else {
            4
        };
        let (padded, padded_bpr) = pad_material_map_rows(width, height, pixels, pixel_bytes);
        self.queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &padded,
            wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            format: Some(format),
            dimension: Some(wgpu::TextureViewDimension::D2),
            ..Default::default()
        });
        Ok((texture, view))
    }

    pub(in crate::terrain::renderer) fn prepare_ibl_bind_group(
        &self,
        env_maps: &crate::lighting::ibl_wrapper::IBL,
    ) -> Result<wgpu::BindGroup> {
        let ibl_resources = env_maps.ensure_gpu_resources(&self.device, &self.queue)?;
        let (sin_theta, cos_theta) = env_maps.rotation_rad().sin_cos();
        let specular_mip_count = u8::try_from(ibl_resources.specular_mip_count.max(1))?;
        let ibl_uniforms = IblUniforms {
            intensity: env_maps.intensity.max(0.0),
            sin_theta,
            cos_theta,
            specular_mip_count: f32::from(specular_mip_count),
        };
        let ibl_uniform_buffer = tracked_create_buffer_init(
            self.device.as_ref(),
            &wgpu::util::BufferInitDescriptor {
                label: Some("terrain.ibl_uniform_buffer"),
                contents: bytemuck::bytes_of(&ibl_uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        )?;

        Ok(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain_pbr_pom.ibl_bind_group"),
            layout: &self.ibl_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        ibl_resources.specular_view.as_ref(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        ibl_resources.irradiance_view.as_ref(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(ibl_resources.sampler.as_ref()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(ibl_resources.brdf_view.as_ref()),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ibl_uniform_buffer.as_entire_binding(),
                },
            ],
        }))
    }
}

fn pad_material_map_rows(width: u32, height: u32, pixels: &[u8], pixel_bytes: usize) -> (Vec<u8>, u32) {
    let row_bytes = width as usize * pixel_bytes;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
    let padded_row_bytes = ((row_bytes + align - 1) / align) * align;
    if padded_row_bytes == row_bytes {
        return (pixels.to_vec(), row_bytes as u32);
    }
    let mut padded = vec![0u8; padded_row_bytes * height as usize];
    for row in 0..height as usize {
        let src = row * row_bytes;
        let dst = row * padded_row_bytes;
        padded[dst..dst + row_bytes].copy_from_slice(&pixels[src..src + row_bytes]);
    }
    (padded, padded_row_bytes as u32)
}

#[cfg(test)]
mod snapshot_tests {
    #[test]
    fn validates_premultiplied_drape_upload_payload() {
        use super::premultiplied_drape_texels;

        let opacity = half::f16::from_f32(0.001).to_le_bytes();
        let mut encoded = [0; 16];
        encoded[..4].copy_from_slice(&1u32.to_le_bytes());
        encoded[4..8].copy_from_slice(&1u32.to_le_bytes());
        for channel in encoded[8..].chunks_exact_mut(2) {
            channel.copy_from_slice(&opacity);
        }
        assert_eq!(
            premultiplied_drape_texels(&encoded, 1).unwrap(),
            (1, 1, &encoded[8..])
        );
        assert!(premultiplied_drape_texels(&encoded[..6], 1).is_err());
        assert!(premultiplied_drape_texels(&encoded[..15], 1).is_err());
        assert!(premultiplied_drape_texels(&encoded, 0).is_err());
        encoded[8..10].copy_from_slice(&half::f16::ONE.to_le_bytes());
        assert!(premultiplied_drape_texels(&encoded, 1).is_err());
        encoded[8..10].copy_from_slice(&half::f16::NAN.to_le_bytes());
        assert!(premultiplied_drape_texels(&encoded, 1).is_err());
    }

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
