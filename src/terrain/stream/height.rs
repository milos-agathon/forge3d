use super::config::MosaicConfig;
use super::residency::{EvictionPolicy, HeightPageResidency};
use super::util::{
    copy_rows_with_padding, mosaic_sampler, mosaic_texture, padded_bytes_per_row, padded_rows,
    tile_destination,
};
use crate::core::error::RenderResult;
use crate::core::resource_tracker::TrackedTexture;
use crate::core::texture_layout::image_data_layout;
use crate::terrain::tiling::TileId;
use half::f16;
use std::borrow::Cow;
use std::collections::HashMap;
use wgpu::{
    CommandEncoder, ImageCopyBuffer, ImageDataLayout, Queue, Sampler, TextureFormat, TextureUsages,
    TextureView,
};

pub struct PreparedHeightUpload {
    pub id: TileId,
    pub sx: u32,
    pub sy: u32,
    pub bytes: Vec<u8>,
    pub coverage_bytes: Vec<u8>,
    pub padded_bytes_per_row: u32,
    pub coverage_padded_bytes_per_row: u32,
    pub rows: u32,
}

#[derive(Debug)]
pub struct HeightMosaic {
    pub texture: TrackedTexture,
    pub view: TextureView,
    pub coverage_texture: TrackedTexture,
    pub coverage_view: TextureView,
    pub sampler: Sampler,
    pub config: MosaicConfig,
    pub format: TextureFormat,
    residency: HeightPageResidency,
    f3dz_sources: HashMap<TileId, F3dzUsage>,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Clone, Copy, Debug)]
struct F3dzUsage {
    epsilon: f32,
    page_count: u32,
    base_quality: bool,
}

impl HeightMosaic {
    pub fn new(
        device: &wgpu::Device,
        config: MosaicConfig,
        filter_linear: bool,
    ) -> RenderResult<Self> {
        let (w, h) = config.texture_size();
        // E6: Choose format — prefer R32Float; if linear filtering requested but unsupported, fall back to RG16Float
        let has_f32_filter = device
            .features()
            .contains(wgpu::Features::FLOAT32_FILTERABLE);
        let want_filter = filter_linear;
        let use_rg16f = want_filter && !has_f32_filter;
        let format = if use_rg16f {
            TextureFormat::Rg16Float
        } else {
            TextureFormat::R32Float
        };
        let (label, storage_usage) = if use_rg16f {
            ("terrain-height-mosaic-rg16f", TextureUsages::empty())
        } else {
            // F3DZ compute decode writes R32Float pages straight
            // into this atlas, without a CPU height array.
            ("terrain-height-mosaic-r32f", TextureUsages::STORAGE_BINDING)
        };
        let usage = TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | storage_usage;
        let texture = mosaic_texture(device, label, (w, h), format, usage)?;
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let coverage_texture = mosaic_texture(
            device,
            "terrain-height-coverage-mosaic-r8",
            (w, h),
            TextureFormat::R8Unorm,
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        )?;
        let coverage_view = coverage_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = mosaic_sampler(device, "terrain-height-mosaic-sampler", want_filter);
        Ok(Self {
            texture,
            view,
            coverage_texture,
            coverage_view,
            sampler,
            config,
            format,
            residency: HeightPageResidency::new(config.tiles_x, config.tiles_y, config.fixed_lod)
                .map_err(crate::core::error::RenderError::upload)?,
            f3dz_sources: HashMap::new(),
        })
    }

    pub fn slot_of(&self, id: &TileId) -> Option<(u32, u32)> {
        self.residency.slot_of(*id)
    }

    /// Snapshot current TileId -> (sx, sy) mappings for page-table sync
    pub fn entries(&self) -> Vec<(TileId, (u32, u32))> {
        self.residency.entries()
    }

    /// Resolve a selected virtual tile to the nearest resident ancestor. The
    /// caller can therefore keep drawing coarse coverage while a leaf request
    /// remains in flight instead of binding an empty mapping.
    pub fn nearest_resident_ancestor(&self, requested: TileId) -> Option<(TileId, (u32, u32))> {
        self.residency.resolve(requested)
    }

    /// Touch the physical page actually used for a virtual request. This is
    /// the runtime LRU seam: exact hits touch themselves and misses touch the
    /// ancestor the shader will sample.
    pub fn touch_nearest_resident_ancestor(&mut self, requested: TileId) -> Option<TileId> {
        self.residency.touch_resolved(requested)
    }

    pub fn resident_tile_count(&self) -> usize {
        self.residency.len()
    }

    pub fn remove_mapping(&mut self, id: TileId) {
        self.residency.remove(id);
        self.f3dz_sources.remove(&id);
    }

    /// Evict exactly the least-recently-used resident tile. Callers that have
    /// a wider GPU budget (page table, staging, atlas) use this before upload
    /// so a new leaf never causes an unbounded allocation.
    pub fn evict_least_recently_used(&mut self) -> Option<TileId> {
        let (evicted, _) = self.residency.evict_lru(EvictionPolicy::Any)?;
        self.f3dz_sources.remove(&evicted);
        Some(evicted)
    }

    /// Evict an LRU refinement while preserving the root ancestor that gives
    /// every not-yet-resident virtual tile coarse coverage.
    pub fn evict_least_recently_used_leaf(&mut self) -> Option<TileId> {
        let (evicted, _) = self.residency.evict_lru(EvictionPolicy::PreserveRoot)?;
        self.f3dz_sources.remove(&evicted);
        Some(evicted)
    }

    /// Physical, tracked atlas bytes. This is deliberately separate from
    /// logical resident-tile bytes: eviction changes the latter, not this
    /// allocation's high-water mark.
    pub fn gpu_visible_bytes(&self) -> u64 {
        let (width, height) = self.config.texture_size();
        u64::from(width) * u64::from(height) * 5
    }

    pub fn upload_tile(
        &mut self,
        queue: &Queue,
        id: TileId,
        height_data: &[f32],
    ) -> Result<(u32, u32), String> {
        let prepared = self.prepare_tile_upload(id, height_data)?;
        let origin = self.config.tile_origin(prepared.sx, prepared.sy);
        queue.write_texture(
            tile_destination(&self.texture, origin),
            &prepared.bytes,
            image_data_layout(prepared.padded_bytes_per_row, prepared.rows),
            self.config.tile_extent(),
        );
        queue.write_texture(
            tile_destination(&self.coverage_texture, origin),
            &prepared.coverage_bytes,
            image_data_layout(prepared.coverage_padded_bytes_per_row, prepared.rows),
            self.config.tile_extent(),
        );
        Ok((prepared.sx, prepared.sy))
    }

    pub fn prepare_tile_upload(
        &mut self,
        id: TileId,
        height_data: &[f32],
    ) -> Result<PreparedHeightUpload, String> {
        let coverage = vec![u8::MAX; height_data.len()];
        self.prepare_covered_tile_upload(id, height_data, &coverage)
    }

    pub fn prepare_covered_tile_upload(
        &mut self,
        id: TileId,
        height_data: &[f32],
        coverage_data: &[u8],
    ) -> Result<PreparedHeightUpload, String> {
        let sz = (self.config.tile_size_px * self.config.tile_size_px) as usize;
        if height_data.len() != sz {
            return Err(format!(
                "height_data length mismatch: got {}, expected {}",
                height_data.len(),
                sz
            ));
        }
        if coverage_data.len() != sz {
            return Err(format!(
                "coverage_data length mismatch: got {}, expected {}",
                coverage_data.len(),
                sz
            ));
        }
        let mut coverage = Cow::Borrowed(coverage_data);
        let mut heights = Cow::Borrowed(height_data);
        for (i, &h) in height_data.iter().enumerate() {
            if !h.is_finite() || coverage_data[i] == 0 {
                heights.to_mut()[i] = 0.0;
                coverage.to_mut()[i] = 0;
            }
        }
        let height_data = heights.as_ref();
        let coverage_data = coverage.as_ref();
        let (sx, sy) = self.allocate_slot(id)?;

        let rows_per_image = self.config.tile_size_px;
        // R32Float and RG16Float both store four bytes per texel.
        let unpadded_bpr = 4 * self.config.tile_size_px;
        let padded_bpr = padded_bytes_per_row(unpadded_bpr);
        let coverage_padded_bpr = padded_bytes_per_row(self.config.tile_size_px);

        let pack_rows = |bytes: &[u8]| {
            padded_rows(bytes, unpadded_bpr, padded_bpr, rows_per_image).into_owned()
        };
        let bytes = if self.format == TextureFormat::Rg16Float {
            let texels: Vec<[u16; 2]> = height_data
                .iter()
                .map(|&h| [f16::from_f32(h).to_bits(), 0])
                .collect();
            pack_rows(bytemuck::cast_slice(&texels))
        } else {
            pack_rows(bytemuck::cast_slice(height_data))
        };

        self.f3dz_sources.remove(&id);
        let coverage_bytes = copy_rows_with_padding(
            coverage_data,
            self.config.tile_size_px as usize,
            coverage_padded_bpr as usize,
            rows_per_image as usize,
        );
        Ok(PreparedHeightUpload {
            id,
            sx,
            sy,
            bytes,
            coverage_bytes,
            padded_bytes_per_row: padded_bpr,
            coverage_padded_bytes_per_row: coverage_padded_bpr,
            rows: rows_per_image,
        })
    }

    pub fn encode_prepared_upload(
        &self,
        encoder: &mut CommandEncoder,
        staging: &wgpu::Buffer,
        staging_offset: u64,
        coverage_staging_offset: u64,
        prepared: &PreparedHeightUpload,
    ) {
        let origin = self.config.tile_origin(prepared.sx, prepared.sy);
        encoder.copy_buffer_to_texture(
            ImageCopyBuffer {
                buffer: staging,
                layout: ImageDataLayout {
                    offset: staging_offset,
                    ..image_data_layout(prepared.padded_bytes_per_row, prepared.rows)
                },
            },
            tile_destination(&self.texture, origin),
            self.config.tile_extent(),
        );
        encoder.copy_buffer_to_texture(
            ImageCopyBuffer {
                buffer: staging,
                layout: ImageDataLayout {
                    offset: coverage_staging_offset,
                    ..image_data_layout(prepared.coverage_padded_bytes_per_row, prepared.rows)
                },
            },
            tile_destination(&self.coverage_texture, origin),
            self.config.tile_extent(),
        );
    }

    /// Decode an F3DZ stream directly into this height atlas. A failure removes
    /// the new dynamic mapping, so callers can never observe stale tile bytes
    /// under the requested id.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn upload_f3dz(
        &mut self,
        device: &wgpu::Device,
        queue: &Queue,
        id: TileId,
        compressed: &[u8],
    ) -> Result<(u32, u32), String> {
        if self.format != TextureFormat::R32Float {
            return Err("f3dz direct atlas decode requires an R32Float height mosaic".to_string());
        }
        let header = crate::codec::f3dz::gpu::validate_stream(compressed)
            .map_err(|error| error.to_string())?;
        if header.width != self.config.tile_size_px || header.height != self.config.tile_size_px {
            return Err(format!(
                "f3dz tile dimensions {}x{} do not match mosaic tile_size_px={}",
                header.width, header.height, self.config.tile_size_px
            ));
        }
        let decoder = crate::codec::f3dz::gpu::F3dzGpuDecoder::new(device)
            .map_err(|error| error.to_string())?;
        let (sx, sy) = self.allocate_slot(id)?;
        let origin = self.config.tile_origin(sx, sy);
        if let Err(error) =
            decoder.decode_into_atlas(device, queue, compressed, &self.texture, origin)
        {
            if self.config.fixed_lod.is_none() {
                self.residency.remove(id);
            }
            self.f3dz_sources.remove(&id);
            return Err(error.to_string());
        }
        let coverage_row = padded_bytes_per_row(self.config.tile_size_px);
        let coverage = copy_rows_with_padding(
            &vec![u8::MAX; (self.config.tile_size_px * self.config.tile_size_px) as usize],
            self.config.tile_size_px as usize,
            coverage_row as usize,
            self.config.tile_size_px as usize,
        );
        queue.write_texture(
            tile_destination(&self.coverage_texture, origin),
            &coverage,
            image_data_layout(coverage_row, self.config.tile_size_px),
            self.config.tile_extent(),
        );
        self.f3dz_sources.insert(
            id,
            F3dzUsage {
                epsilon: header.epsilon,
                page_count: header.page_count,
                base_quality: header.base_only(),
            },
        );
        Ok((sx, sy))
    }

    fn allocate_slot(&mut self, id: TileId) -> Result<(u32, u32), String> {
        let placement = self.residency.place(id, EvictionPolicy::Any)?;
        if let Some(evicted) = placement.evicted {
            self.f3dz_sources.remove(&evicted);
        }
        Ok(placement.slot)
    }

    /// Seed the active render capture with evidence for every resident F3DZ
    /// tile. This keeps certificates honest even when streaming decode
    /// completed before the render capture began.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn record_certificate_usage(&self) {
        for usage in self.f3dz_sources.values() {
            crate::core::certificate::record_f3dz_pages(
                usage.epsilon,
                usage.page_count,
                usage.base_quality,
            );
        }
    }

    pub fn mark_used(&mut self, id: TileId) {
        let _ = self.residency.touch_resolved(id);
    }
}
