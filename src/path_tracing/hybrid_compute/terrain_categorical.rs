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

/// Specialize only the terrain reference entry. All other entries, including
/// ordinary terrain, the inverse shader and splat fusion, keep their original source.
pub(super) fn category_kernel(mut source: String, unlit: bool) -> Result<String, RenderError> {
    fn replace(source: &mut String, anchor: &str, replacement: &str) -> Result<(), RenderError> {
        if source.matches(anchor).count() != 1 {
            return Err(RenderError::Render(
                "categorical terrain shader anchor changed".into(),
            ));
        }
        *source = source.replacen(anchor, replacement, 1);
        Ok(())
    }

    replace(
        &mut source,
        "    // --- ReSTIR history M-clamp",
        r#"
    let class_camera = generate_camera_ray(gid.xy, vec2<f32>(0.0));
    let class_ray = Ray(class_camera.origin, 1e-3, class_camera.direction, 1e30);
    let class_hit = intersect_hybrid(class_ray);
    let class_sample = terrain_class_for_hit(gid.xy, class_hit);

    // --- ReSTIR history M-clamp"#,
    )?;
    replace(
        &mut source,
        "        // Jittered beauty ray (pinhole, orthographic or off-axis sensor).",
        r#"
        if (TERRAIN_CLASS_UNLIT && class_sample.id != 0u) {
            frame_radiance += class_sample.linear_rgb;
            continue;
        }
        // Jittered beauty ray (pinhole, orthographic or off-axis sensor)."#,
    )?;
    replace(&mut source, "        let albedo = get_surface_properties(hit);\n\n        // --- Sun candidate generation.", r#"
        var albedo = get_surface_properties(hit);
        if (hit.hit_type == 3u && class_sample.id != 0u) {
            albedo = class_sample.linear_rgb;
        }

        // --- Sun candidate generation."#)?;
    replace(
        &mut source,
        "    let ldr = reinhard_tonemap(mean_rgb, uniforms.cam_exposure);",
        r#"
    var ldr = reinhard_tonemap(mean_rgb, uniforms.cam_exposure);
    if (TERRAIN_CLASS_UNLIT && class_sample.id != 0u) {
        ldr = terrain_class_display(class_sample.linear_rgb);
    }"#,
    )?;
    replace(
        &mut source,
        r#"        let center_camera = generate_camera_ray(gid.xy, vec2<f32>(0.0));
        let cray = Ray(center_camera.origin, 1e-3, center_camera.direction, 1e30);
        let chit = intersect_hybrid(cray);
        let is_hit = chit.hit != 0u;
        let calbedo = get_surface_properties(chit);
        let coord = vec2<i32>(i32(gid.x), i32(gid.y));"#,
        r#"        let chit = class_hit;
        let is_hit = chit.hit != 0u;
        let calbedo = select(get_surface_properties(chit), class_sample.linear_rgb, class_sample.id != 0u);
        let coord = vec2<i32>(gid.xy);
        textureStore(terrain_class_output, coord, vec4<u32>(class_sample.id, 0u, 0u, 0u));"#,
    )?;
    source.push_str(if unlit {
        "\nconst TERRAIN_CLASS_UNLIT: bool = true;\n"
    } else {
        "\nconst TERRAIN_CLASS_UNLIT: bool = false;\n"
    });
    source.push_str(include_str!("../../shaders/includes/determinism.wgsl"));
    source.push('\n');
    source.push_str(include_str!(
        "../../shaders/hybrid_terrain_categorical.wgsl"
    ));
    Ok(source)
}
