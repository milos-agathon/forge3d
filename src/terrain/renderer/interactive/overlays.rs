use super::*;
use crate::core::color_composite::LinearPremultiplied;
use crate::core::overlays::OverlayRenderer;
use numpy::PyUntypedArrayMethods;

pub(super) enum OverlayBatch {
    Image {
        _texture: TrackedTexture,
        view: wgpu::TextureView,
    },
    Raster(Box<OverlayRenderer>),
}

impl OverlayBatch {
    fn linear_light(&self) -> bool {
        match self {
            Self::Image { .. } => true,
            Self::Raster(renderer) => renderer.linear_light,
        }
    }
}

pub(super) fn linear_light_flag(item: &Bound<'_, PyAny>) -> Result<bool> {
    match item.get_item("linear_light") {
        Ok(value) => Ok(value.extract()?),
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyKeyError>(item.py()) => Ok(false),
        Err(error) => Err(error.into()),
    }
}

pub(super) fn prepare(
    scene: &TerrainScene,
    payload: Option<&Bound<'_, PyAny>>,
    params: &crate::terrain::render_params::TerrainRenderParams,
    depth: &wgpu::TextureView,
    surface_kind: Option<&Arc<wgpu::TextureView>>,
) -> Result<Vec<OverlayBatch>> {
    let Some(payload) = payload.filter(|value| !value.is_none()) else {
        return Ok(Vec::new());
    };
    let mut result = Vec::new();
    let mut declared_mode = None;
    let (_, _, projection) = super::camera_matrices(params);
    for item in payload.iter()? {
        let item = item?;
        let rgba_object = item.get_item("rgba")?;
        let linear_light = linear_light_flag(&item)?;
        let float_rgba = if linear_light {
            rgba_object.extract::<numpy::PyReadonlyArray3<f32>>().ok()
        } else {
            None
        };
        let byte_rgba = float_rgba
            .is_none()
            .then(|| rgba_object.extract::<numpy::PyReadonlyArray3<u8>>())
            .transpose()?;
        let shape = match &float_rgba {
            Some(rgba) => rgba.shape(),
            None => byte_rgba.as_ref().expect("byte cartography input").shape(),
        };
        let (height, width) = (shape[0] as u32, shape[1] as u32);
        if shape[2] != 4
            || width == 0
            || height == 0
            || width > scene.device.limits().max_texture_dimension_2d
            || height > scene.device.limits().max_texture_dimension_2d
        {
            return Err(anyhow!(
                "cartographic input must be a device-sized RGBA image"
            ));
        }
        let depth_test = item.get_item("depth_test")?.extract::<bool>()?;
        if declared_mode
            .replace(linear_light)
            .is_some_and(|mode| mode != linear_light)
        {
            return Err(anyhow!(
                "cartographic batches must have one compositing mode"
            ));
        }
        let draped = item
            .get_item("terrain_draped")
            .ok()
            .map(|value| value.extract::<bool>())
            .transpose()?
            .unwrap_or(false);
        if draped && surface_kind.is_none() {
            return Err(anyhow!(
                "terrain drapes require shared surface classification"
            ));
        }
        let float_pixels = if let Some(rgba) = &float_rgba {
            let pixels = rgba.as_slice()?;
            if pixels.chunks_exact(4).any(|pixel| {
                !(0.0..=1.0).contains(&pixel[3])
                    || !pixel[..3]
                        .iter()
                        .all(|channel| (0.0..=pixel[3]).contains(channel))
            }) {
                return Err(anyhow!(
                    "float cartography must contain normalized premultiplied RGBA"
                ));
            }
            Some(pixels)
        } else {
            None
        };
        // These sources already occupy the output pixel grid. A render pass
        // would resample them and round coverage through the RGBA16F target.
        if let Some(pixels) =
            float_pixels.filter(|_| !depth_test && !draped && (width, height) == params.size_px)
        {
            let texture = upload(
                scene,
                width,
                height,
                wgpu::TextureFormat::Rgba32Float,
                bytemuck::cast_slice(pixels),
                16,
            )?;
            let view = texture.create_view(&Default::default());
            result.push(OverlayBatch::Image {
                _texture: texture,
                view,
            });
            continue;
        }
        let target = if linear_light {
            super::cartography::SOURCE_FORMAT
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let mut renderer = OverlayRenderer::new_shared_depth(&scene.device, target, linear_light)?;
        if let Some(view) = surface_kind {
            renderer.shared_surface_kind = Some(Arc::clone(view));
        }
        let texture = if linear_light {
            let premultiplied: Vec<_> = if let Some(pixels) = float_pixels {
                pixels
                    .chunks_exact(4)
                    .map(|pixel| {
                        LinearPremultiplied([pixel[0], pixel[1], pixel[2], pixel[3]]).rgba16f_bits()
                    })
                    .collect()
            } else {
                byte_rgba
                    .as_ref()
                    .expect("byte cartography input")
                    .as_slice()?
                    .chunks_exact(4)
                    .map(|pixel| LinearPremultiplied::from_srgb8(pixel).rgba16f_bits())
                    .collect()
            };
            upload(
                scene,
                width,
                height,
                wgpu::TextureFormat::Rgba16Float,
                bytemuck::cast_slice(&premultiplied),
                8,
            )?
        } else {
            upload(
                scene,
                width,
                height,
                wgpu::TextureFormat::Rgba8Unorm,
                byte_rgba
                    .as_ref()
                    .expect("byte cartography input")
                    .as_slice()?,
                4,
            )?
        };
        let view = texture.create_view(&Default::default());
        renderer.overlay_tex = Some(texture);
        renderer.overlay_view = Some(view);
        let authored_depth = if depth_test {
            let depth_object = item.get_item("depth")?;
            let depth = depth_object.extract::<numpy::PyReadonlyArray2<f32>>()?;
            if depth.shape() != &shape[..2]
                || !depth
                    .as_array()
                    .iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            {
                return Err(anyhow!(
                    "cartographic depth must match coverage and contain normalized finite depth"
                ));
            }
            Some(upload(
                scene,
                width,
                height,
                wgpu::TextureFormat::R32Float,
                bytemuck::cast_slice(depth.as_slice()?),
                4,
            )?)
        } else {
            None
        };
        let authored_view = authored_depth
            .as_ref()
            .map(|texture| texture.create_view(&Default::default()));
        renderer.recreate_bind_group(
            &scene.device,
            None,
            authored_view.as_ref(),
            None,
            Some(depth),
        )?;
        renderer.set_enabled(true);
        renderer.set_depth_test_enabled(depth_test);
        renderer.uniforms.depth_params[3] = f32::from(u8::from(draped));
        renderer.uniforms.view_proj = projection.to_cols_array_2d();
        renderer.upload_uniforms(&scene.queue);
        result.push(OverlayBatch::Raster(Box::new(renderer)));
    }
    Ok(result)
}

fn upload(
    scene: &TerrainScene,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    data: &[u8],
    bytes: u32,
) -> Result<TrackedTexture> {
    let texture = tracked_create_texture(
        &scene.device,
        &wgpu::TextureDescriptor {
            label: Some("concordia.cartography.input"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
    )?;
    scene.queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(width * bytes),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    Ok(texture)
}

pub(super) fn composite(
    scene: &TerrainScene,
    encoder: &mut wgpu::CommandEncoder,
    cartography: &mut super::cartography::Cartography,
    overlays: &[OverlayBatch],
) -> Result<()> {
    let Some(first) = overlays.first() else {
        return Ok(());
    };
    if first.linear_light() {
        for overlay in overlays {
            match overlay {
                OverlayBatch::Image { view, .. } => {
                    cartography.blend_image(scene, encoder, view)?
                }
                OverlayBatch::Raster(renderer) => {
                    cartography.layer(scene, encoder, 1.0, |encoder, view| {
                        draw(
                            encoder,
                            view,
                            std::iter::once(renderer.as_ref()),
                            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        );
                        Ok(())
                    })?
                }
            }
        }
    } else {
        cartography.publish(scene, encoder)?;
        let view = cartography.output.create_view(&Default::default());
        let raster = overlays.iter().map(|overlay| match overlay {
            OverlayBatch::Raster(renderer) => renderer.as_ref(),
            OverlayBatch::Image { .. } => unreachable!("legacy cartography uses raster batches"),
        });
        draw(encoder, &view, raster, wgpu::LoadOp::Load);
    }
    Ok(())
}

fn draw<'a>(
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    overlays: impl IntoIterator<Item = &'a OverlayRenderer>,
    load: wgpu::LoadOp<wgpu::Color>,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("concordia.cartography.draw"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    for renderer in overlays {
        crate::core::shader_registry::record_shader_use(if renderer.linear_light {
            "concordia.overlays.linear.shader"
        } else {
            "concordia.overlays.shader"
        });
        pass.set_pipeline(&renderer.pipeline);
        pass.set_bind_group(0, &renderer.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}
