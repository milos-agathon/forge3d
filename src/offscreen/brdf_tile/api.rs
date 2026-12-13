use anyhow::Result;

use super::params::BrdfTileOverrides;
use super::render::render_brdf_tile;
use super::request::BrdfTileRenderRequest;

macro_rules! brdf_tile_api {
    ($($field:ident: $ty:ty),+ $(,)?) => {
        /// Render a BRDF tile offscreen and return a tight RGBA8 buffer.
        pub fn render_brdf_tile_offscreen(
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            $($field: $ty,)+
        ) -> Result<Vec<u8>> {
            render_brdf_tile_with_overrides(device, queue, $($field,)+ &BrdfTileOverrides::default())
        }

        pub fn render_brdf_tile_with_overrides(
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            $($field: $ty,)+
            overrides: &BrdfTileOverrides,
        ) -> Result<Vec<u8>> {
            let request = BrdfTileRenderRequest { $($field,)+ overrides: *overrides };
            render_brdf_tile(device, queue, request)
        }
    };
}

super::request::brdf_tile_parameters!(brdf_tile_api);
