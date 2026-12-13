//! Explicit after-beauty validation capture. This is excluded from the routine
//! single-readback frame and never supplies images back to GPU processing.
use crate::core::{error::OrError as _, resource_tracker::tracked_uniform_buffer};
use crate::core::gpu_types::{DeviceSetup as _, RenderPassExt as _, labeled_encoder};
use super::*;
use crate::core::gpu_types::dispatch_single_group;
use numpy::IntoPyArray;
use pyo3::types::PyDict;

fn read(scene: &TerrainScene, texture: &wgpu::Texture) -> Result<Vec<u8>> {
    crate::core::texture_readback::read_texture_sync(
        &scene.device,
        &scene.queue,
        texture,
        texture.width(),
        texture.height(),
        texture.format(),
        "concordia.validation.readback",
    )
    .map_err(Into::into)
}

fn float_image<'py>(
    py: Python<'py>,
    scene: &TerrainScene,
    texture: &wgpu::Texture,
) -> Result<Bound<'py, numpy::PyArray2<f32>>> {
    let bytes = read(scene, texture)?;
    let values: Vec<f32> = match texture.format() {
        wgpu::TextureFormat::R32Float | wgpu::TextureFormat::Depth32Float => bytes
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
            .collect(),
        wgpu::TextureFormat::R8Unorm => bytes.into_iter().map(|v| f32::from(v) / 255.0).collect(),
        other => return Err(anyhow!("validation scalar format {other:?} is unavailable")),
    };
    Ok(ndarray::Array2::from_shape_vec(
        (texture.height() as usize, texture.width() as usize),
        values,
    )?
    .into_pyarray_bound(py))
}

fn channel_image<'py, T: numpy::Element>(
    py: Python<'py>,
    (height, width): (usize, usize),
    channels: usize,
    values: Vec<T>,
) -> Result<Bound<'py, numpy::PyArray3<T>>> {
    Ok(ndarray::Array3::from_shape_vec((height, width, channels), values)?.into_pyarray_bound(py))
}

fn rgba_image<'py, T: numpy::Element>(
    py: Python<'py>,
    texture: &wgpu::Texture,
    values: Vec<T>,
) -> Result<Bound<'py, numpy::PyArray3<T>>> {
    let shape = (texture.height() as usize, texture.width() as usize);
    channel_image(py, shape, 4, values)
}

/// Replay only the exact submitted cartography into transparent targets.
/// These extra draws and transfers are explicitly requested after beauty; they
/// are never inputs to the routine interactive frame or its certificate.
fn cartographic_coverage(
    scene: &TerrainScene,
    state: &ConcordiaFrame,
) -> Result<(Arc<TrackedTexture>, Arc<TrackedTexture>)> {
    use crate::core::gpu_types::color_attachment;
    let config = state.gbuffer().config();
    repeat_calls! { bind [function super::labels::ldr_texture; then (?)];
        labels => (scene, config.width, config.height, "concordia.validation.label_coverage"),
        vectors => (scene, config.width, config.height, "concordia.validation.vector_coverage"),
    };
    let label_view = labels.create_view(&Default::default());
    let vector_view = vectors.create_view(&Default::default());
    let mut encoder = labeled_encoder(&scene.device, "concordia.validation.cartography");
    {
        let attachments = [&label_view, &vector_view].map(|view| {
            Some(color_attachment(view, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)))
        });
        let _clear = encoder.color_pass("concordia.validation.coverage.clear", &attachments);
    }
    let mut vectors = super::cartography::Cartography::new(vectors);
    let mut labels = super::cartography::Cartography::new(labels);
    super::overlays::composite(scene, &mut encoder, &mut vectors, &state.vector_batches)?;
    super::labels::render_labels(scene, &mut encoder, &mut labels, &state.label_batches)?;
    vectors.publish(scene, &mut encoder)?;
    labels.publish(scene, &mut encoder)?;
    scene.queue.submit(Some(encoder.finish()));
    Ok((labels.output, vectors.output))
}

fn analytic_ao_resolve(scene: &TerrainScene, state: &ConcordiaFrame) -> Result<Vec<f32>> {
    use crate::core::gpu_types::{descriptor, binding};
    fn input(
        scene: &TerrainScene,
        format: wgpu::TextureFormat,
        bytes: &[u8],
    ) -> Result<TrackedTexture> {
        use crate::core::gpu_types::extent_2d;
        let texture = scene.device.tracked_sampled_upload(
            "concordia.validation.analytic_input", [1, 1], format,
        )?;
        scene.queue.write_texture(
            texture.as_image_copy(),
            bytes,
            wgpu::ImageDataLayout::default(),
            extent_2d(1, 1),
        );
        Ok(texture)
    }
    let white_bits = [half::f16::ONE.to_bits(); 4];
    let white = input(
        scene,
        wgpu::TextureFormat::Rgba16Float,
        bytemuck::cast_slice(&white_bits),
    )?;
    let white_view = white.create_view(&Default::default());
    let depth = input(scene, wgpu::TextureFormat::R32Float, &1.0f32.to_le_bytes())?;
    let depth_view = depth.create_view(&Default::default());
    let uniform = tracked_uniform_buffer(
        &scene.device,
        "concordia.validation.analytic_uniform",
        bytemuck::bytes_of(&ComposeUniforms {
            inv_view: glam::Mat4::IDENTITY.to_cols_array_2d(),
            inv_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
            terrain_scale_bias: [0.0; 4],
            weights: [0.0; 4],
        }),
    )?;
    let mut encoder = labeled_encoder(&scene.device, "concordia.validation.analytic_resolve");
    let mut outputs = Vec::new();
    for (height, gtao, kind) in [
        (0.75f32, 0.75f32, 1u8),
        (1.0, 1.0, 1),
        (0.5, 1.0, 1),
        (1.0, 0.5, 1),
        (0.75, 0.75, 2),
    ] {
        let height = input(scene, wgpu::TextureFormat::R32Float, &height.to_le_bytes())?;
        let gtao = input(scene, wgpu::TextureFormat::R32Float, &gtao.to_le_bytes())?;
        let kind = input(scene, wgpu::TextureFormat::R8Uint, &[kind])?;
        let h = height.create_view(&Default::default());
        let g = gtao.create_view(&Default::default());
        let k = kind.create_view(&Default::default());
        let output = hdr_texture(&scene.device, 1, 1, "concordia.validation.analytic_output")?;
        let view = output.create_view(&Default::default());
        let views = [&white_view, &g, &h, &white_view, &white_view, &depth_view];
        let mut entries: Vec<_> = crate::util::map_collect(
            views.iter().enumerate(),
            |(binding, view)| crate::core::gpu_types::binding::texture(binding as u32, view),
        );
        entries.extend([
            binding::resource(6, uniform.as_entire_binding()),
            binding::texture(7, &view),
            binding::texture(8, &k),
        ]);
        let group = scene.device.bind_group(
            "concordia.validation.analytic_group",
            &state.compose_layout,
            &entries,
        );
        {
            let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass(
                "concordia.validation.analytic_ao",
            ));
            dispatch_single_group(&mut pass, &state.ao_pipeline, &group, [1, 1, 1]);
        }
        outputs.push(output);
    }
    scene.queue.submit(Some(encoder.finish()));
    crate::util::map_collect(outputs.iter(), |texture| {
        let bytes = read(scene, texture)?;
        Ok(half::f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32())
    })
}

#[pymethods]
impl TerrainRenderer {
    /// Read measurement data after the final Frame has been read. This explicit
    /// validation operation is outside render_interactive's beauty pipeline.
    fn _interactive_validation_data<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let capture = || -> Result<Bound<'py, pyo3::types::PyDict>> {
            let scene = &self.scene;
            reject_if! {
                !scene
                    .concordia_readbacks
                    .as_ref()
                    .is_some_and(|counter| counter.load(std::sync::atomic::Ordering::Relaxed) > 0) =>
                    anyhow!("read the final interactive beauty Frame before requesting validation data"),
            }
            let state = scene.concordia.as_ref().or_failure("no completed interactive frame")?;
            let data = pyo3::types::PyDict::new_bound(py);
            data.set_item("analytic_ao_resolve", analytic_ao_resolve(scene, state)?)?;
            apply_if!(let Some(depth) = state.cartography_depth.as_ref() =>
                data.set_item("cartography_depth", float_image(py, scene, &depth.linear)?)?);
            let gbuffer = state.gbuffer();
            let frame_shape = (
                gbuffer.config().height as usize,
                gbuffer.config().width as usize,
            );
            data.set_item("depth", float_image(py, scene, &gbuffer.depth_texture)?)?;
            data.set_item(
                "surface_kind",
                ndarray::Array2::from_shape_vec(frame_shape, read(scene, &state._surface_kind)?)?
                    .into_pyarray_bound(py),
            )?;
            #[cfg(feature = "weighted-oit")]
            {
                let point_depths = crate::util::map_collect::<_, _, Result<Vec<_>>>(
                    state.point_layers.iter(),
                    |layer| float_image(py, scene, layer.representative_texture()),
                )?;
                data.set_item("point_depths", point_depths)?;
                data.set_item("point_depth_convention", "normalized_device_depth")?;
            }
            apply_if!(let Some(texture) = state.effects.ao_raw_texture() =>
                data.set_item("gtao_raw", float_image(py, scene, texture)?)?);
            let material = read(scene, &gbuffer.material_texture)?;
            data.set_item("material", channel_image(py, frame_shape, 4, material)?)?;
            apply_if!(let Some(texture) = state.effects.ao_resolved_texture() =>
                data.set_item("gtao_visibility", float_image(py, scene, texture)?)?);
            if state.height_ao_active {
                apply_if! {
                    let Some(texture) = lock_resource(&scene.height_ao_output.texture, "height AO mutex poisoned")?
                            .as_ref() =>
                        data.set_item("height_visibility", float_image(py, scene, texture)?)?,
                }
            }
            let byte_rgba =
                |texture: &wgpu::Texture| rgba_image(py, texture, read(scene, texture)?);
            data.set_item("cloud_field", byte_rgba(state.cloud.shadow_texture())?)?;

            let half_image = |texture: &wgpu::Texture, channels| {
                let values = crate::util::map_collect(read(scene, texture)?.chunks_exact(2), |v| {
                    half::f16::from_bits(u16::from_le_bytes([v[0], v[1]])).to_f32()
                });
                channel_image(py, frame_shape, channels, values)
            };
            data.set_item("velocity", half_image(&gbuffer.velocity_texture, 2)?)?;
            data.set_item("normal_roughness", half_image(&gbuffer.normal_texture, 4)?)?;

            let hdr_image = |texture: &wgpu::Texture| {
                let values = crate::core::hdr::read_hdr_texture(
                    &scene.device,
                    &scene.queue,
                    texture,
                    texture.width(),
                    texture.height(),
                    texture.format(),
                )
                .map_err(|error| anyhow!(error))?;
                rgba_image(py, texture, values)
            };
            apply_if!(let Some(texture) = state.geometry_hdr.as_ref() =>
                data.set_item("geometry_hdr", hdr_image(texture)?)?);
            if state.composition_encoded {
                let texture = &state.scratch[state.current_scratch];
                data.set_item("last_composition_hdr", hdr_image(texture)?)?;
            }
            let (labels, vectors) = cartographic_coverage(scene, state)?;
            data.set_item("label_coverage", byte_rgba(&labels)?)?;
            // Preserve the actual output-space RGBA8 coverage bytes.
            data.set_item("vector_coverage", byte_rgba(&vectors)?)?;
            let u = &state.current_uniforms;
            set_dict_fields!(data, u; view, proj, inv_view, inv_proj, cloud_scale_bias);
            Ok(data)
        };
        capture().map_err(|error| {
            PyRuntimeError::new_err(format!("CONCORDIA validation capture failed: {error:#}"))
        })
    }
}
