#[derive(Debug, Clone, Copy)]
pub struct MosaicConfig {
    pub tile_size_px: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    /// Optional fixed LOD; when set, slot = (tile_id.x, tile_id.y) and no LRU indirection
    pub fixed_lod: Option<u32>,
}

impl MosaicConfig {
    pub(super) fn tile_origin(&self, sx: u32, sy: u32) -> (u32, u32) {
        (sx * self.tile_size_px, sy * self.tile_size_px)
    }

    pub(super) fn tile_extent(&self) -> wgpu::Extent3d {
        crate::core::texture_layout::extent_2d(self.tile_size_px, self.tile_size_px)
    }

    pub fn texture_size(&self) -> (u32, u32) {
        (
            self.tile_size_px * self.tiles_x,
            self.tile_size_px * self.tiles_y,
        )
    }
}
