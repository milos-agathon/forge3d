use wgpu::TextureFormat;

crate::core::record_with_constructor! {
    /// Unique identifier for a virtual texture tile
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct TileId {
        pub x: u32,
        pub y: u32,
        pub mip_level: u32,
    }
    pub fn new(fields);
}

impl TileId {
    pub fn parent(&self) -> Option<Self> {
        option_if!(
            self.mip_level > 0 => Self {
                x: self.x / 2,
                y: self.y / 2,
                mip_level: self.mip_level - 1,
            },
        )
    }

    pub fn children(&self) -> [Self; 4] {
        let child_x = self.x * 2;
        let child_y = self.y * 2;
        let child_mip = self.mip_level + 1;

        repeat_calls! { array using [record Self; fields (x, y) after (mip_level: child_mip)];
            (child_x, child_y),
            (child_x + 1, child_y),
            (child_x, child_y + 1),
            (child_x + 1, child_y + 1),
        }
    }
}

/// Physical location of a tile in the atlas texture
#[derive(Debug, Clone, Copy)]
pub struct AtlasSlot {
    pub atlas_x: u32,
    pub atlas_y: u32,
    pub atlas_u: f32,
    pub atlas_v: f32,
    pub mip_bias: f32,
}

/// Tile data for loading and caching
#[derive(Debug, Clone)]
pub struct TileData {
    pub id: TileId,
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
}

#[derive(Debug, Clone)]
pub(super) struct CacheEntry {
    pub(super) atlas_slot: AtlasSlot,
    pub(super) last_access: u64,
    pub(super) ref_count: u32,
}
