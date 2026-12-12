use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::terrain::{categorical_raster::CategoricalRaster, ColormapLUT};
use sha2::{Digest, Sha256};

pub(crate) struct TerrainCategoricalAlbedo {
    pub indices: ndarray::Array2<u32>,
    /// Display-sRGB texels in ascending source-ID order. Zero is transparent.
    pub palette: Vec<[u8; 4]>,
    pub priorities: Vec<u32>,
    pub minimum: Option<f64>,
    pub unlit: bool,
}

pub(super) struct CategoricalTraceResources {
    pub ids: CategoricalRaster,
    pub palette: ColormapLUT,
    pub output: crate::core::resource_tracker::TrackedTexture,
}

impl TerrainCategoricalAlbedo {
    pub(super) fn upload(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        desc: &super::TerrainReferenceDesc,
    ) -> Result<CategoricalTraceResources, RenderError> {
        reject_if! {
            via RenderError::Render;
            self.indices.dim() != (desc.dem_height as usize, desc.dem_width as usize) =>
                "categorical albedo must match the DEM grid".into(),
            self.palette.first() != Some(&[0, 0, 0, 0])
                || self.minimum.is_some() == self.priorities.is_empty() =>
                "invalid categorical albedo palette or priority rule".into(),
        }
        let rule = self
            .minimum
            .map(|minimum| (self.priorities.as_slice(), minimum));
        let ids = CategoricalRaster::upload_with_rule(
            device,
            queue,
            self.indices.view(),
            None,
            self.palette.len(),
            rule,
            &mut Sha256::new(),
        )
        .map_err(|error| RenderError::Render(error.to_string()))?;
        let limit = device.limits().max_texture_dimension_2d as usize;
        let palette_width = self.palette.len().min(limit);
        let palette_height = self.palette.len().div_ceil(palette_width);
        reject_if!(palette_height > limit || self.palette.len() > u32::MAX as usize =>
            RenderError::render("categorical albedo palette exceeds device texture limits"));
        let mut rgba = self.palette.clone();
        rgba.resize(palette_width * palette_height, [0; 4]);
        let palette = ColormapLUT::new_raster_rgba(
            device,
            queue,
            palette_width as u32,
            palette_height as u32,
            bytemuck::cast_slice(&rgba),
        )
        .map_err(|error| RenderError::Render(error.to_string()))?;
        let output = device.tracked_storage_readback(
            "hybrid-pt-terrain-class-id", [desc.width, desc.height], wgpu::TextureFormat::R32Uint,
        )?;
        Ok(CategoricalTraceResources {
            ids,
            palette,
            output,
        })
    }
}
