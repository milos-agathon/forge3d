use super::*;
use crate::core::gpu_types::RenderPassExt as _;
use crate::core::{color_composite::LinearPremultiplied, overlays::OverlayRenderer};
use numpy::PyUntypedArrayMethods;

enum RgbaInput<F, B> {
    Float(F),
    Byte(B),
}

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
    let_or!(Some(payload) = payload.filter(|value| !value.is_none()) => return Ok(Vec::new()));
    let mut result = Vec::new();
    let mut declared_mode = None;
    let (_, _, projection) = super::camera_matrices(params);
    for item in payload.iter()? {
        let item = item?;
        let rgba_object = item.get_item("rgba")?;
        let linear_light = linear_light_flag(&item)?;
        let input = match linear_light
            .then(|| rgba_object.extract::<numpy::PyReadonlyArray3<f32>>().ok())
            .flatten()
        {
            Some(rgba) => RgbaInput::Float(rgba),
            None => RgbaInput::Byte(rgba_object.extract::<numpy::PyReadonlyArray3<u8>>()?),
        };
        let shape = match &input {
            RgbaInput::Float(rgba) => rgba.shape(),
            RgbaInput::Byte(rgba) => rgba.shape(),
        };
        let (height, width) = (shape[0] as u32, shape[1] as u32);
        reject_if! {
            shape[2] != 4
                || width == 0
                || height == 0
                || width > scene.device.limits().max_texture_dimension_2d
                || height > scene.device.limits().max_texture_dimension_2d => anyhow!(
                "cartographic input must be a device-sized RGBA image"
            ),
        }
        let depth_test = item.get_item("depth_test")?.extract::<bool>()?;
        reject_if! {
            declared_mode
                .replace(linear_light)
                .is_some_and(|mode| mode != linear_light) => anyhow!(
                "cartographic batches must have one compositing mode"
            ),
        }
        let draped = item
            .get_item("terrain_draped")
            .ok()
            .map(|value| value.extract::<bool>())
            .transpose()?
            .unwrap_or(false);
        reject_if!(draped && surface_kind.is_none() =>
            anyhow!("terrain drapes require shared surface classification"));
        let upload_image =
            |format, data: &[u8], bytes| upload(scene, width, height, format, data, bytes);
        let pixels = match &input {
            RgbaInput::Byte(rgba) => RgbaInput::Byte(rgba),
            RgbaInput::Float(rgba) => {
                let pixels = rgba.as_slice()?;
                reject_if!(
                    pixels.chunks_exact(4).any(|pixel| {
                            !(0.0..=1.0).contains(&pixel[3])
                                || !pixel[..3]
                                    .iter()
                                    .all(|channel| (0.0..=pixel[3]).contains(channel))
                        }) =>
                        anyhow!("float cartography must contain normalized premultiplied RGBA"),
                );
                // A raster pass would resample this framebuffer-sized source through RGBA16F.
                if !depth_test && !draped && (width, height) == params.size_px {
                    let texture = upload_image(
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
                RgbaInput::Float(pixels)
            }
        };
        let target = super::cartography::source_format(linear_light);
        let mut renderer = OverlayRenderer::new_shared_depth(&scene.device, target, linear_light)?;
        apply_if!(let Some(view) = surface_kind =>
            renderer.shared_surface_kind = Some(Arc::clone(view)));
        let texture = match pixels {
            RgbaInput::Byte(rgba) if !linear_light => upload_image(target, rgba.as_slice()?, 4)?,
            source => {
                let premultiplied: Vec<_> = match source {
                    RgbaInput::Float(pixels) => {
                        crate::util::map_collect(pixels.chunks_exact(4), |p| {
                            LinearPremultiplied([p[0], p[1], p[2], p[3]]).rgba16f_bits()
                        })
                    }
                    RgbaInput::Byte(rgba) => {
                        crate::util::map_collect(rgba.as_slice()?.chunks_exact(4), |p| {
                            LinearPremultiplied::from_srgb8(p).rgba16f_bits()
                        })
                    }
                };
                upload_image(target, bytemuck::cast_slice(&premultiplied), 8)?
            }
        };
        let view = texture.create_view(&Default::default());
        renderer.overlay_tex = Some(texture);
        renderer.overlay_view = Some(view);
        let authored_depth = if depth_test {
            let depth_object = item.get_item("depth")?;
            let depth = depth_object.extract::<numpy::PyReadonlyArray2<f32>>()?;
            reject_if! {
                depth.shape() != &shape[..2]
                    || !depth
                        .as_array()
                        .iter()
                        .all(|v| v.is_finite() && (0.0..=1.0).contains(v)) => anyhow!(
                    "cartographic depth must match coverage and contain normalized finite depth"
                ),
            }
            Some(upload_image(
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
    let texture = scene.device.tracked_sampled_upload(
        "concordia.cartography.input",
        [width, height],
        format,
    )?;
    scene
        .queue
        .write_image_2d(&texture, data, width * bytes, width, height);
    Ok(texture)
}

pub(super) fn composite(
    scene: &TerrainScene,
    encoder: &mut wgpu::CommandEncoder,
    cartography: &mut super::cartography::Cartography,
    overlays: &[OverlayBatch],
) -> Result<()> {
    let_or!(Some(first) = overlays.first() => return Ok(()));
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
    let mut pass = encoder.single_color_pass("concordia.cartography.draw", view, load);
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
