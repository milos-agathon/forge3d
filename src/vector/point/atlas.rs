use crate::core::{error::RenderError, resource_tracker::TrackedTexture};

/// H21: Texture atlas configuration
#[derive(Debug)]
pub struct TextureAtlas {
    pub texture: TrackedTexture,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub width: u32,
    pub height: u32,
    pub tile_size: u32,     // Size of each tile in pixels
    pub tiles_per_row: u32, // Number of tiles per row
}

impl TextureAtlas {
    /// Create a new texture atlas
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        tile_size: u32,
        data: &[u8],
    ) -> Result<Self, RenderError> {
        let atlas = super::types::TextureAtlas::new(device, queue, width, height, tile_size, data)?;
        Ok(record_fields!(Self; (from atlas;
            texture, view, sampler, width, height, tile_size, tiles_per_row,
        )))
    }

    /// Get UV coordinates for a tile index
    pub fn get_tile_uv(&self, tile_index: u32) -> ([f32; 2], [f32; 2]) {
        let tile_x = tile_index % self.tiles_per_row;
        let tile_y = tile_index / self.tiles_per_row;

        let u_size = self.tile_size as f32 / self.width as f32;
        let v_size = self.tile_size as f32 / self.height as f32;

        let u_min = tile_x as f32 * u_size;
        let v_min = tile_y as f32 * v_size;
        let u_max = u_min + u_size;
        let v_max = v_min + v_size;

        ([u_min, v_min], [u_max, v_max])
    }
}
