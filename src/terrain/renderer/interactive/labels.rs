use crate::core::gpu_types::{QueueUpload as _, DeviceSetup as _, RenderPassExt as _};
use super::*;
use crate::core::color_composite::decode_straight_srgb;
use crate::core::text_overlay::{text_overlay_shader_label, TextInstance, TextOverlayRenderer};
use numpy::PyUntypedArrayMethods;

pub(super) struct LabelBatch {
    renderer: TextOverlayRenderer,
    alpha: f64,
    pub(super) linear_light: bool,
}

pub(super) fn prepare_labels(
    scene: &TerrainScene,
    payload: Option<&Bound<'_, PyAny>>,
    width: u32,
    height: u32,
) -> Result<Vec<LabelBatch>> {
    let mut batches = Vec::new();
    let_or!(Some(payload) = payload.filter(|value| !value.is_none()) => return Ok(batches));
    for item in payload.iter()? {
        let item = item?;
        let linear_light = super::overlays::linear_light_flag(&item)?;
        let alpha = item.get_item("alpha")?.extract::<f64>()?;
        reject_if!(!alpha.is_finite() || !(0.0..=1.0).contains(&alpha) =>
            anyhow!("label run alpha must be finite and in [0,1]"));
        let atlas_object = item.get_item("atlas")?;
        let atlas = atlas_object.extract::<numpy::PyReadonlyArray3<u8>>()?;
        let shape = atlas.shape();
        let (atlas_h, atlas_w, channels) = (shape[0], shape[1], shape[2]);
        reject_if!(atlas_w == 0 || atlas_h == 0 || !matches!(channels, 1 | 3 | 4) =>
            anyhow!("label atlas must have nonzero dimensions and 1, 3 or 4 channels"));
        let max_size = scene.device.limits().max_texture_dimension_2d as usize;
        reject_if!(atlas_w > max_size || atlas_h > max_size =>
            anyhow!("label atlas exceeds device limits"));
        let source = atlas.as_slice()?;
        let mut rgba = Vec::with_capacity(atlas_w * atlas_h * 4);
        for pixel in source.chunks_exact(channels) {
            match channels {
                1 => rgba.extend_from_slice(&[pixel[0], pixel[0], pixel[0], 255]),
                3 => rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]),
                _ => rgba.extend_from_slice(pixel),
            }
        }
        let texture = scene.device.tracked_sampled_upload(
            "concordia.labels.atlas",
            [atlas_w as u32, atlas_h as u32], wgpu::TextureFormat::Rgba8Unorm,
        )?;
        scene.queue.write_image_2d(
            &texture, &rgba,
            atlas_w as u32 * 4, atlas_w as u32, atlas_h as u32,
        );
        let view = texture.create_view(&Default::default());
        let format = super::cartography::source_format(linear_light);
        let mut renderer =
            TextOverlayRenderer::new_with_color_mode(&scene.device, format, linear_light)?;
        renderer.set_atlas(texture, view);
        renderer.recreate_bind_group(&scene.device, None)?;
        let declared_channels = item.get_item("channels")?.extract::<u32>()?;
        reject_if!(declared_channels == 4 && channels != 4 =>
            anyhow!("channels=4 requires RGBA MSDF data with the scalar SDF in alpha"));
        let optional = |key| match item.get_item(key) {
            Ok(value) => Ok(Some(value)),
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyKeyError>(item.py()) => {
                Ok(None)
            }
            Err(error) => Err(error),
        };
        let px_range = optional("px_range")?
            .map(|value| value.extract::<f32>())
            .transpose()?
            .unwrap_or(8.0);
        reject_if!(!px_range.is_finite() || px_range <= 0.0 =>
            anyhow!("atlas px_range must be finite and positive"));
        renderer.set_channels(declared_channels);
        renderer.set_distance_range(px_range);
        renderer.set_smoothing(1.0);
        renderer.set_resolution(width, height);
        renderer.set_enabled(true);
        renderer.set_alpha(1.0);
        let rects = item.get_item("rects")?.extract::<Vec<Vec<f32>>>()?;
        let label_starts: Vec<usize> = optional("label_starts")?
            .map(|value| value.extract())
            .transpose()?
            .unwrap_or_default();
        renderer.set_label_starts(&label_starts);
        let mut instances = Vec::with_capacity(rects.len());
        for rect in rects {
            reject_if! {
                !matches!(rect.len(), 17 | 18) || !rect.iter().all(|value| value.is_finite()) =>
                    anyhow!(
                        "a native label rect must contain 17 or 18 finite values"
                    ),
                rect[2] <= 0.0
                    || rect[3] <= 0.0
                    || rect[16] < 0.0
                    || !(0.0 <= rect[4] && rect[4] < rect[6] && rect[6] <= 1.0)
                    || !(0.0 <= rect[5] && rect[5] < rect[7] && rect[7] <= 1.0) =>
                    anyhow!("invalid native label rectangle or atlas UV"),
            }
            let rotation = rect.get(17).copied().unwrap_or(0.0);
            let (min, max) = if rotation == 0.0 {
                (
                    [rect[0].max(0.0), rect[1].max(0.0)],
                    [(rect[0] + rect[2]).max(0.0), (rect[1] + rect[3]).max(0.0)],
                )
            } else {
                ([rect[0], rect[1]], [rect[0] + rect[2], rect[1] + rect[3]])
            };
            let paint = |rgba: [f32; 4]| {
                let rgba = rgba.map(|value| value.clamp(0.0, 1.0));
                select_value!(linear_light => decode_straight_srgb(rgba); otherwise rgba)
            };
            let color = paint([rect[8], rect[9], rect[10], rect[11]]);
            let halo = paint([rect[12], rect[13], rect[14], rect[15]]);
            let mut instance =
                TextInstance::new(min, max, [rect[4], rect[5]], [rect[6], rect[7]], color)
                    .with_halo(halo, rect[16]);
            instance.rotation = rotation;
            instances.push(instance);
        }
        renderer.upload_instances(&scene.device, &scene.queue, &instances)?;
        renderer.upload_uniforms(&scene.queue);
        batches.push(LabelBatch {
            renderer,
            alpha,
            linear_light,
        });
    }
    Ok(batches)
}

pub(super) fn render_labels(
    scene: &TerrainScene,
    encoder: &mut wgpu::CommandEncoder,
    cartography: &mut super::cartography::Cartography,
    batches: &[LabelBatch],
) -> Result<()> {
    use crate::core::gpu_types::extent_2d;
    for batch in batches {
        continue_if!(batch.alpha == 0.0);
        if batch.linear_light {
            cartography.layer(scene, encoder, batch.alpha as f32, |encoder, view| {
                draw(
                    batch,
                    encoder,
                    view,
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                )
            })?;
            continue;
        }
        cartography.publish(scene, encoder)?;
        let output = &cartography.output;
        let (width, height) = (output.width(), output.height());
        let target = if batch.alpha == 1.0 {
            output.clone()
        } else {
            let opaque = ldr_texture(scene, width, height, "concordia.labels.opaque")?;
            encoder.copy_texture_to_texture(
                copy(output),
                copy(&opaque),
                extent_2d(width, height),
            );
            opaque
        };
        let view = target.create_view(&Default::default());
        draw(batch, encoder, &view, wgpu::LoadOp::Load)?;
        apply_if!(batch.alpha < 1.0 =>
            cartography.output = fade_legacy(scene, encoder, output, &target, batch.alpha)?);
    }
    Ok(())
}

fn draw(
    batch: &LabelBatch,
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
) -> Result<()> {
    use crate::core::gpu_types::color_attachment;
    {
        let mut pass = encoder.color_pass("concordia.labels.draw", &[Some(color_attachment(view, load))]);
        crate::core::shader_registry::record_shader_use(text_overlay_shader_label(
            batch.linear_light,
        ));
        batch.renderer.render(&mut pass);
    }
    batch.renderer.encode_union(encoder, view)?;
    Ok(())
}

fn copy(texture: &wgpu::Texture) -> wgpu::ImageCopyTexture<'_> {
    texture.as_image_copy()
}

pub(super) fn ldr_texture(
    scene: &TerrainScene,
    width: u32,
    height: u32,
    label: &str,
) -> Result<Arc<TrackedTexture>> {
    Ok(Arc::new(scene.device.tracked_storage_target_transfer(
        label, [width, height], wgpu::TextureFormat::Rgba8Unorm,
    )?))
}

fn fade_legacy(
    scene: &TerrainScene,
    encoder: &mut wgpu::CommandEncoder,
    base: &TrackedTexture,
    opaque: &TrackedTexture,
    alpha: f64,
) -> Result<Arc<TrackedTexture>> {
    use crate::core::gpu_types::{descriptor, extent_2d};
    // The public CHRONOS operation is float64 interpolation followed by ties-
    // even byte rounding. An alpha-only lookup preserves every possible byte
    // pair exactly without reading either image back or requiring GPU f64.
    let mut lookup = Vec::with_capacity(256 * 256);
    for below in 0..256 {
        push_each! {
            lookup, for above in 0..256 => (below as f64 + alpha * f64::from(above - below))
                .round_ties_even()
                .clamp(0.0, 255.0) as u8,
        }
    }
    let table = scene.device.tracked_sampled_upload(
        "concordia.labels.fade.lookup", [256, 256], wgpu::TextureFormat::R8Uint,
    )?;
    scene.queue.write_texture(
        copy(&table),
        &lookup,
        descriptor::image_data_layout(256, 256),
        extent_2d(256, 256),
    );
    let shader = scene.device.registered_shader(
        "concordia.label_fade.shader", include_str!("../../../shaders/concordia_label_fade.wgsl"),
    );
    let pipeline = crate::core::shader_registry::create_compute_pipeline_scoped(
        &scene.device,
        &descriptor::compute_main("concordia.labels.fade", None, &shader),
    );
    let result = ldr_texture(scene, base.width(), base.height(), "concordia.labels.faded")?;
    let views = [
        base.create_view(&Default::default()),
        opaque.create_view(&Default::default()),
        table.create_view(&Default::default()),
        result.create_view(&Default::default()),
    ];
    let entries: Vec<_> = crate::util::map_collect(
        views.iter().enumerate(),
        |(binding, view)| crate::core::gpu_types::binding::texture(binding as u32, view),
    );
    let group = scene.device.bind_group(
        "concordia.labels.fade.bind_group", &pipeline.get_bind_group_layout(0), &entries,
    );
    let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass("concordia.labels.fade"));
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(base.width().div_ceil(8), base.height().div_ceil(8), 1);
    Ok(result)
}
