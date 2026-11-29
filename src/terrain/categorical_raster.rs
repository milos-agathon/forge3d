use ndarray::ArrayView2;
use sha2::{Digest, Sha256};
use std::sync::Arc;

use super::categorical_pyramid::CategoricalPyramid;
use crate::core::resource_tracker::{
    tracked_create_texture, tracked_host_allocation, TrackedTexture,
};

/// Dense class indices are ordered by the authored class IDs. Zero is nodata.
pub(crate) struct CategoricalRaster {
    storage: CategoricalStorage,
    pub(crate) dimensions: [u32; 2],
    pub(crate) history: Option<CategoricalHistory>,
}

pub(crate) const CATEGORICAL_HISTORY_VALID: u32 = 1 << 31;

pub(crate) struct CategoricalHistory {
    pub(crate) previous: Option<Arc<TrackedTexture>>,
}

enum CategoricalStorage {
    Resident {
        _texture: TrackedTexture,
        view: wgpu::TextureView,
    },
    #[cfg(feature = "extension-module")]
    Streamed(Arc<super::vt::MemoryPageStore>),
}

impl CategoricalRaster {
    #[cfg(feature = "extension-module")]
    pub(crate) fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        classes: ArrayView2<'_, u32>,
        mip_levels: Option<&[ArrayView2<'_, u32>]>,
        palette_len: usize,
        content_hash: &mut Sha256,
    ) -> anyhow::Result<Self> {
        Self::upload_with_rule(
            device,
            queue,
            classes,
            mip_levels,
            palette_len,
            None,
            content_hash,
        )
    }

    pub(crate) fn upload_with_rule(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        classes: ArrayView2<'_, u32>,
        mip_levels: Option<&[ArrayView2<'_, u32>]>,
        palette_len: usize,
        priorities: Option<(&[u32], f64)>,
        content_hash: &mut Sha256,
    ) -> anyhow::Result<Self> {
        let (height, width) = classes.dim();
        let limit = device.limits().max_texture_dimension_2d as usize;
        anyhow::ensure!(
            width <= limit && height <= limit,
            "categorical raster dimensions exceed the device texture contract"
        );
        let pyramid = CategoricalPyramid::new(classes, mip_levels, palette_len, priorities)?;
        let padded_width = width.next_power_of_two();
        let padded_height = height.next_power_of_two();
        anyhow::ensure!(
            padded_width <= limit && padded_height <= limit,
            "categorical ID pyramid exceeds the device texture dimensions"
        );
        let texture = create_id_texture(
            device,
            padded_width as u32,
            padded_height as u32,
            pyramid.level_count(),
        )?;
        let scratch_bytes = width * height * size_of::<u32>()
            + pyramid.scratch_indices() * (size_of::<usize>() + size_of::<u32>());
        let _scratch =
            tracked_host_allocation(scratch_bytes as u64, "terrain.categorical.pyramid")?;
        if mip_levels.is_some() {
            content_hash.update(b"forge3d.categorical.warped-area-majority.v1");
        } else {
            content_hash.update(b"forge3d.categorical.area-majority.v1");
        }
        content_hash.update((width as u32).to_le_bytes());
        content_hash.update((height as u32).to_le_bytes());
        if let Some((order, minimum)) = priorities {
            content_hash.update(b"forge3d.categorical.priority.v1");
            content_hash.update((order.len() as u64).to_le_bytes());
            for id in order {
                content_hash.update(id.to_le_bytes());
            }
            content_hash.update(minimum.to_le_bytes());
        }
        for (level, (level_width, level_height, texels)) in pyramid.levels().enumerate() {
            let level_width = level_width as u32;
            let level_height = level_height as u32;
            let bytes = bytemuck::cast_slice(&texels);
            if level == 0 || mip_levels.is_some() {
                content_hash.update(bytes);
            }
            queue.write_texture(
                wgpu::ImageCopyTexture {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytes,
                wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(level_width * 4),
                    rows_per_image: Some(level_height),
                },
                wgpu::Extent3d {
                    width: level_width,
                    height: level_height,
                    depth_or_array_layers: 1,
                },
            );
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Self {
            storage: CategoricalStorage::Resident {
                _texture: texture,
                view,
            },
            dimensions: [width as u32, height as u32],
            history: None,
        })
    }

    #[cfg(feature = "extension-module")]
    pub(crate) fn streamed(
        classes: ArrayView2<'_, u32>,
        mip_levels: Option<&[ArrayView2<'_, u32>]>,
        palette_len: usize,
        content_hash: &mut Sha256,
    ) -> anyhow::Result<Self> {
        use super::vt::{MemoryPageStore, VirtualTextureStore};

        let dimensions = [
            u32::try_from(classes.ncols())?,
            u32::try_from(classes.nrows())?,
        ];
        let store =
            MemoryPageStore::categorical_from_levels(classes, mip_levels, palette_len, 1, None)
                .map_err(anyhow::Error::msg)?;
        content_hash.update(store.content_hash());
        Ok(Self {
            storage: CategoricalStorage::Streamed(Arc::new(store)),
            dimensions,
            history: None,
        })
    }

    pub(crate) fn view(&self) -> Option<&wgpu::TextureView> {
        match &self.storage {
            CategoricalStorage::Resident { view, .. } => Some(view),
            #[cfg(feature = "extension-module")]
            CategoricalStorage::Streamed(_) => None,
        }
    }

    #[cfg(feature = "extension-module")]
    pub(crate) fn store(&self) -> Option<&Arc<super::vt::MemoryPageStore>> {
        match &self.storage {
            CategoricalStorage::Resident { .. } => None,
            CategoricalStorage::Streamed(store) => Some(store),
        }
    }
}

pub(crate) fn create_id_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    levels: u32,
) -> anyhow::Result<TrackedTexture> {
    Ok(tracked_create_texture(
        device,
        &wgpu::TextureDescriptor {
            label: Some("terrain.categorical.ids"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
    )?)
}
