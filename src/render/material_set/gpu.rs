#[cfg(feature = "extension-module")]
use anyhow::Result;
#[cfg(feature = "extension-module")]
use image::{DynamicImage, GenericImageView};
#[cfg(feature = "extension-module")]
use log::{info, warn};
#[cfg(feature = "extension-module")]
use sha2::{Digest, Sha256};
#[cfg(feature = "extension-module")]
use std::sync::{Arc, Mutex, Weak};
#[cfg(feature = "extension-module")]
use wgpu::{
    AddressMode, Extent3d, FilterMode, ImageDataLayout, Origin3d, SamplerDescriptor,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor,
    TextureViewDimension,
};

use super::gpu_helpers::{
    compute_mip_level_count, downgrade_tier, estimate_rgba8_mip_chain, pad_rgba_rows,
    prepare_layer_mips,
};
use super::MaterialSet;
use crate::core::resource_tracker::{tracked_create_texture, TrackedTexture};

#[cfg(feature = "extension-module")]
pub(crate) const MAX_LAYERS: usize = 4;

#[cfg(feature = "extension-module")]
pub(crate) struct GpuMaterialSet {
    device: Weak<wgpu::Device>,
    prepared: Arc<PreparedMaterialSet>,
    pub(crate) texture: TrackedTexture,
    pub(crate) view: wgpu::TextureView,
    pub(crate) sampler: wgpu::Sampler,
    pub(crate) layer_count: u32,
    pub(crate) layer_centers: [f32; MAX_LAYERS],
    pub(crate) anamnesis_key: [u8; 32],
}



fn material_texture_descriptor<'a>(width: u32, height: u32, layers: u32, mip_level_count: u32) -> TextureDescriptor<'a> {
    TextureDescriptor {
        label: Some("terrain.materials.albedo"),
        size: Extent3d { width, height, depth_or_array_layers: layers.max(1) },
        mip_level_count,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    }
}

/// Owned CPU mip pixels and the digest of their exact padded upload bytes.
/// Preparation allocates no GPU resources and never admits a cache hit.
pub(crate) struct PreparedMaterialSet {
    target_width: u32,
    target_height: u32,
    layer_count: usize,
    mip_level_count: u32,
    layer_pixels: Vec<Vec<Vec<u8>>>,
    identity: Sha256,
}

impl PreparedMaterialSet {
    fn new(
        materials: &[crate::core::material::PbrMaterial],
        texture_paths: &[Option<String>],
        encode_untextured_linear: bool,
    ) -> Self {
        let mut layer_count = materials.len();
        if layer_count == 0 {
            layer_count = 1;
        }
        if layer_count > MAX_LAYERS {
            warn!(
                "MaterialSet has {} materials; only the first {} will be used for terrain rendering",
                layer_count, MAX_LAYERS
            );
            layer_count = MAX_LAYERS;
        }

        let mut images: Vec<Option<DynamicImage>> = Vec::with_capacity(layer_count);
        for idx in 0..layer_count {
            let path_opt = texture_paths.get(idx).and_then(|p| p.as_ref());
            let image = match path_opt {
                Some(path) => match image::open(path) {
                    Ok(img) => Some(img),
                    Err(err) => {
                        warn!(
                            "Failed to load terrain material texture '{}': {}",
                            path, err
                        );
                        None
                    }
                },
                None => None,
            };
            images.push(image);
        }

        let canonical_size = images
            .iter()
            .find_map(|img| img.as_ref().map(GenericImageView::dimensions));
        let (mut target_width, mut target_height) = canonical_size.unwrap_or((512, 512));

        let (max_dimension, mut selected_tier) = GpuMaterialSet::calculate_max_texture_dimension(layer_count);
        let original_size = (target_width, target_height);
        if target_width > max_dimension || target_height > max_dimension {
            target_width = target_width.min(max_dimension);
            target_height = target_height.min(max_dimension);
            warn!(
                "Material textures exceed memory budget: {}x{} -> {}x{} (max dim: {}, tier {:?})",
                original_size.0,
                original_size.1,
                target_width,
                target_height,
                max_dimension,
                selected_tier
            );
        }

        let mut resolved_width = target_width.max(1);
        let mut resolved_height = target_height.max(1);
        let layer_count_u32 = layer_count as u32;
        let mut mip_level_count = compute_mip_level_count(resolved_width, resolved_height);
        let mut final_bytes;

        loop {
            let estimated =
                estimate_rgba8_mip_chain(resolved_width, resolved_height, layer_count_u32);
            if estimated <= crate::util::memory_budget::MEMORY_BUDGET_CONSERVATIVE
                || (resolved_width <= 256 && resolved_height <= 256)
            {
                final_bytes = estimated;
                break;
            }

            let prev = (resolved_width, resolved_height);
            resolved_width = (resolved_width / 2).max(256);
            resolved_height = (resolved_height / 2).max(256);
            if prev == (resolved_width, resolved_height) {
                final_bytes = estimated;
                break;
            }

            selected_tier = downgrade_tier(selected_tier);
            mip_level_count = compute_mip_level_count(resolved_width, resolved_height);
        }

        if final_bytes > crate::util::memory_budget::MEMORY_BUDGET_CAP
            && (resolved_width > 256 || resolved_height > 256)
        {
            warn!(
                "Material textures still exceed budget ({:.2} MiB); forcing Low tier fallback.",
                final_bytes as f32 / (1024.0 * 1024.0)
            );
            resolved_width = 256;
            resolved_height = 256;
            selected_tier = crate::util::memory_budget::TextureQualityTier::Low;
            mip_level_count = compute_mip_level_count(resolved_width, resolved_height);
        }

        if (resolved_width, resolved_height) != original_size {
            info!(
                "Material textures resolved to {}x{} (tier {:?}) from {}x{}",
                resolved_width, resolved_height, selected_tier, original_size.0, original_size.1
            );
        }

        final_bytes = estimate_rgba8_mip_chain(resolved_width, resolved_height, layer_count_u32);
        let mut usage_report = crate::util::memory_budget::MemoryUsageReport::default();
        usage_report.material_textures = final_bytes;
        usage_report.log_summary(&format!("Materials::{:?}", selected_tier));

        target_width = resolved_width;
        target_height = resolved_height;

        let mut layer_pixels: Vec<Vec<Vec<u8>>> = Vec::with_capacity(layer_count);
        for idx in 0..layer_count {
            let image_opt = images.get_mut(idx).and_then(|slot| slot.take());
            let mip_chain = prepare_layer_mips(
                image_opt,
                &materials[idx],
                target_width,
                target_height,
                mip_level_count,
                encode_untextured_linear,
            );
            layer_pixels.push(mip_chain);
        }

        let texture_descriptor = material_texture_descriptor(target_width, target_height, layer_count_u32, mip_level_count);
        let mut identity = Sha256::new();
        identity.update(b"forge3d.terrain.material-gpu/v1\0");
        let descriptor_bytes = format!("{texture_descriptor:?}").into_bytes();
        identity.update((descriptor_bytes.len() as u64).to_le_bytes());
        identity.update(descriptor_bytes);

        for (layer_idx, mip_chain) in layer_pixels.iter_mut().enumerate() {
            let mut mip_width = target_width;
            let mut mip_height = target_height;
            for (mip_level, pixels) in mip_chain.iter_mut().enumerate() {
                let width = mip_width.max(1);
                let height = mip_height.max(1);
                let (padded, padded_bpr) = pad_rgba_rows(width, height, pixels);
                // Record the exact bytes submitted, after resolution/mip
                // selection and deterministic row padding, without retaining
                // a second CPU copy of the texture.
                identity.update((layer_idx as u32).to_le_bytes());
                identity.update((mip_level as u32).to_le_bytes());
                identity.update(width.to_le_bytes());
                identity.update(height.to_le_bytes());
                identity.update(padded_bpr.to_le_bytes());
                identity.update((padded.len() as u64).to_le_bytes());
                identity.update(&padded);
                *pixels = padded;
                if mip_width > 1 {
                    mip_width /= 2;
                }
                if mip_height > 1 {
                    mip_height /= 2;
                }
            }
        }

        Self { target_width, target_height, layer_count, mip_level_count, layer_pixels, identity }
    }
}

#[cfg(feature = "extension-module")]
impl MaterialSet {
    /// Prepare the same owned pixels while the ordinary device initializes.
    pub(crate) fn prepare_material_upload(&self) -> Option<PreparedMaterialSet> {
        let empty = self.gpu_cache.lock().unwrap_or_else(|error| error.into_inner()).is_none();
        empty.then(|| PreparedMaterialSet::new(&self.materials, &self._texture_paths, false))
    }

    pub(crate) fn upload_prepared_material(
        &self, device: &Arc<wgpu::Device>, queue: &wgpu::Queue, prepared: PreparedMaterialSet,
    ) -> Result<()> {
        Self::gpu_for_device(&self.gpu_cache, device, queue, || prepared).map(|_| ())
    }

    pub(crate) fn gpu(
        &self,
        device: &Arc<wgpu::Device>,
        queue: &wgpu::Queue,
    ) -> Result<Arc<GpuMaterialSet>> {
        Self::gpu_for_device(&self.gpu_cache, device, queue, || {
            PreparedMaterialSet::new(&self.materials, &self._texture_paths, false)
        })
    }

    /// Physical terrain encodes untextured linear reflectance into the sRGB
    /// texture, so it keeps a separate upload from the stylized path.
    pub(crate) fn gpu_physical(
        &self,
        device: &Arc<wgpu::Device>,
        queue: &wgpu::Queue,
    ) -> Result<Arc<GpuMaterialSet>> {
        Self::gpu_for_device(&self.physical_gpu_cache, device, queue, || {
            PreparedMaterialSet::new(&self.materials, &self._texture_paths, true)
        })
    }

    fn gpu_for_device(
        cache: &Mutex<Option<Arc<GpuMaterialSet>>>,
        device: &Arc<wgpu::Device>,
        queue: &wgpu::Queue,
        prepare: impl FnOnce() -> PreparedMaterialSet,
    ) -> Result<Arc<GpuMaterialSet>> {
        let mut cache = cache.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(gpu) = cache.as_ref() {
            if gpu.device.ptr_eq(&Arc::downgrade(device)) {
                return Ok(gpu.clone());
            }
        }
        let prepared = cache.as_ref().map_or_else(
            || Arc::new(prepare()),
            |gpu| gpu.prepared.clone(),
        );
        let gpu = Arc::new(GpuMaterialSet::new(device, queue, prepared)?);
        *cache = Some(gpu.clone());
        Ok(gpu)
    }
}

#[cfg(feature = "extension-module")]
impl GpuMaterialSet {
    fn new(
        device: &Arc<wgpu::Device>,
        queue: &wgpu::Queue,
        prepared: Arc<PreparedMaterialSet>,
    ) -> Result<Self> {
        let target_width = prepared.target_width;
        let target_height = prepared.target_height;
        let layer_count = prepared.layer_count;
        let mip_level_count = prepared.mip_level_count;
        let mut identity = prepared.identity.clone();
        let layer_count_u32 = layer_count as u32;
        let texture_descriptor = material_texture_descriptor(target_width, target_height, layer_count_u32, mip_level_count);
        let texture = tracked_create_texture(device, &texture_descriptor)?;
        for (layer_idx, mip_chain) in prepared.layer_pixels.iter().enumerate() {
            let mut mip_width = target_width;
            let mut mip_height = target_height;
            for (mip_level, pixels) in mip_chain.iter().enumerate() {
                let width = mip_width.max(1);
                let height = mip_height.max(1);
                let padded_bpr = crate::core::gpu::align_copy_bpr(width * 4);
                queue.write_texture(
                    wgpu::ImageCopyTexture {
                        texture: &texture,
                        mip_level: mip_level as u32,
                        origin: Origin3d {
                            x: 0,
                            y: 0,
                            z: layer_idx as u32,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    pixels,
                    ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_bpr),
                        rows_per_image: Some(height),
                    },
                    Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
                if mip_width > 1 {
                    mip_width /= 2;
                }
                if mip_height > 1 {
                    mip_height /= 2;
                }
            }
        }

        let view_descriptor = TextureViewDescriptor {
            label: Some("terrain.materials.albedo.view"),
            format: Some(TextureFormat::Rgba8UnormSrgb),
            dimension: Some(TextureViewDimension::D2Array),
            aspect: wgpu::TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: None,
        };
        let view = texture.create_view(&view_descriptor);
        let descriptor_bytes = format!("{view_descriptor:?}").into_bytes();
        identity.update((descriptor_bytes.len() as u64).to_le_bytes());
        identity.update(descriptor_bytes);

        let sampler_descriptor = SamplerDescriptor {
            label: Some("terrain.materials.albedo.sampler"),
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            address_mode_w: AddressMode::Repeat,
            mag_filter: crate::core::gpu::deterministic_filter_mode(FilterMode::Linear),
            min_filter: crate::core::gpu::deterministic_filter_mode(FilterMode::Linear),
            mipmap_filter: crate::core::gpu::deterministic_filter_mode(FilterMode::Linear),
            anisotropy_clamp: if crate::core::gpu::deterministic_mode() {
                1
            } else {
                16
            },
            ..Default::default()
        };
        let sampler = device.create_sampler(&sampler_descriptor);
        let descriptor_bytes = format!("{sampler_descriptor:?}").into_bytes();
        identity.update((descriptor_bytes.len() as u64).to_le_bytes());
        identity.update(descriptor_bytes);

        let mut layer_centers = [0.0f32; MAX_LAYERS];
        if layer_count == 1 {
            layer_centers[0] = 0.0;
        } else {
            let denom = (layer_count as f32 - 1.0).max(1.0);
            for idx in 0..layer_count {
                layer_centers[idx] = idx as f32 / denom;
            }
        }

        Ok(Self {
            device: Arc::downgrade(device),
            prepared,
            texture,
            view,
            sampler,
            layer_count: layer_count_u32,
            layer_centers,
            anamnesis_key: identity.finalize().into(),
        })
    }

    pub(crate) fn layer_centers(&self) -> [f32; MAX_LAYERS] {
        self.layer_centers
    }

    fn calculate_max_texture_dimension(
        layer_count: usize,
    ) -> (u32, crate::util::memory_budget::TextureQualityTier) {
        use crate::util::memory_budget::{self, TextureQualityTier};

        let layer_count_u32 = layer_count.max(1) as u32;
        let tiers = [
            (TextureQualityTier::Ultra, 4096),
            (TextureQualityTier::High, 2048),
            (TextureQualityTier::Medium, 1024),
            (TextureQualityTier::Low, 512),
        ];

        for (tier, dim) in tiers {
            let estimated_bytes = memory_budget::estimate_rgba8_texture(dim, dim, layer_count_u32);
            let reserved_for_ibl = 25 * 1024 * 1024;
            if estimated_bytes + reserved_for_ibl < memory_budget::MEMORY_BUDGET_CONSERVATIVE {
                return (dim, tier);
            }
        }

        warn!(
            "All material texture tiers exceed budget, using minimum 256x256 for {} layers",
            layer_count
        );
        (256, TextureQualityTier::Low)
    }
}
