use super::config::MosaicConfig;
use super::util::{
    mosaic_sampler, mosaic_texture, padded_bytes_per_row, padded_rows, tile_destination,
};
use crate::core::error::RenderResult;
use crate::core::resource_tracker::TrackedTexture;
use crate::core::texture_layout::image_data_layout;
use super::residency::first_free_slot;
use crate::terrain::tiling::{touch_lru, TileId};
use std::collections::{HashMap, VecDeque};
use wgpu::{Queue, Sampler, TextureFormat, TextureUsages, TextureView};

// E3: Color mosaic for RGBA8 overlays/basemaps
#[derive(Debug)]
pub struct ColorMosaic {
    pub texture: TrackedTexture,
    pub view: TextureView,
    pub sampler: Sampler,
    pub config: MosaicConfig,
    slot_map: HashMap<TileId, (u32, u32)>,
    lru: VecDeque<TileId>,
}

impl ColorMosaic {
    pub fn new(
        device: &wgpu::Device,
        config: MosaicConfig,
        srgb: bool,
        filter_linear: bool,
    ) -> RenderResult<Self> {
        let (w, h) = config.texture_size();
        let format = if srgb {
            TextureFormat::Rgba8UnormSrgb
        } else {
            TextureFormat::Rgba8Unorm
        };
        let texture = mosaic_texture(
            device,
            "terrain-color-mosaic-rgba8",
            (w, h),
            format,
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        )?;
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = mosaic_sampler(device, "terrain-color-mosaic-sampler", filter_linear);
        Ok(Self {
            texture,
            view,
            sampler,
            config,
            slot_map: HashMap::new(),
            lru: VecDeque::new(),
        })
    }

    pub fn upload_tile(
        &mut self,
        queue: &Queue,
        id: TileId,
        rgba_data: &[u8],
    ) -> Result<(u32, u32), String> {
        let px = self.config.tile_size_px;
        let expected = (px * px * 4) as usize;
        if rgba_data.len() != expected {
            return Err(format!(
                "rgba_data length mismatch: got {}, expected {}",
                rgba_data.len(),
                expected
            ));
        }
        // Use the same free-slot scan order as the height mosaic.
        let (sx, sy) = if let Some(slot) = self.slot_of(&id) {
            slot
        } else {
            let cap = (self.config.tiles_x * self.config.tiles_y) as usize;
            let slot = if self.slot_map.len() < cap {
                first_free_slot(self.config.tiles_x, self.config.tiles_y, &self.slot_map)
                    .ok_or_else(|| "No free slot found".to_string())?
            } else {
                let oldest = self.lru.pop_front();
                oldest
                    .and_then(|key| self.slot_map.remove(&key))
                    .or_else(|| {
                        let key = *self.slot_map.keys().next()?;
                        self.slot_map.remove(&key)
                    })
                    .ok_or_else(|| {
                        if oldest.is_some() {
                            "No slots to evict"
                        } else {
                            "No slots and empty LRU"
                        }
                        .to_string()
                    })?
            };
            self.slot_map.insert(id, slot);
            self.lru.push_back(id);
            slot
        };
        let origin = self.config.tile_origin(sx, sy);
        let row_bytes = 4 * self.config.tile_size_px; // RGBA8 bytes per row
        let padded_bpr = padded_bytes_per_row(row_bytes);
        let bytes = padded_rows(rgba_data, row_bytes, padded_bpr, px);
        queue.write_texture(
            tile_destination(&self.texture, origin),
            &bytes,
            image_data_layout(padded_bpr, self.config.tile_size_px),
            self.config.tile_extent(),
        );
        Ok((sx, sy))
    }

    pub fn slot_of(&self, id: &TileId) -> Option<(u32, u32)> {
        self.slot_map.get(id).copied()
    }

    pub fn mark_used(&mut self, id: TileId) {
        // Simple LRU update similar to HeightMosaic
        touch_lru(&mut self.lru, id);
    }
}
