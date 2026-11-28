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
        if self.indices.dim() != (desc.dem_height as usize, desc.dem_width as usize) {
            return Err(RenderError::Render(
                "categorical albedo must match the DEM grid".into(),
            ));
        }
        if self.palette.first() != Some(&[0, 0, 0, 0])
            || self.minimum.is_some() == self.priorities.is_empty()
        {
            return Err(RenderError::Render(
                "invalid categorical albedo palette or priority rule".into(),
            ));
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
        if palette_height > limit || self.palette.len() > u32::MAX as usize {
            return Err(RenderError::Render(
                "categorical albedo palette exceeds device texture limits".into(),
            ));
        }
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
        let output = tracked_create_texture(
            device,
            &wgpu::TextureDescriptor {
                label: Some("hybrid-pt-terrain-class-id"),
                size: wgpu::Extent3d {
                    width: desc.width,
                    height: desc.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Uint,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
        )?;
        Ok(CategoricalTraceResources {
            ids,
            palette,
            output,
        })
    }
}
