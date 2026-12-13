//! Transparent 3-D layers share opaque visibility but own their representative
//! depth. Their OIT accumulation can never erase the terrain/building GBuffer.
#[cfg(feature = "weighted-oit")]
use crate::core::gpu_types::{DeviceSetup as _, RenderPassExt as _};
use super::*;

#[cfg(feature = "weighted-oit")]
pub(super) struct PointLayer {
    renderer: crate::vector::PointRenderer,
    oit: crate::vector::oit::WeightedOIT,
    representative: wgpu::RenderPipeline,
    shared: wgpu::BindGroup,
    count: u32,
    _color: TrackedTexture,
    color_view: wgpu::TextureView,
    edl: Option<(
        wgpu::RenderPipeline,
        wgpu::BindGroup,
        TrackedTexture,
        wgpu::TextureView,
    )>,
    overlay: crate::core::overlays::OverlayRenderer,
}

#[cfg(not(feature = "weighted-oit"))]
pub(super) struct PointLayer;

pub(super) fn edl_layer_count(layers: &[PointLayer]) -> usize {
    #[cfg(feature = "weighted-oit")]
    {
        layers.iter().filter(|layer| layer.edl.is_some()).count()
    }
    #[cfg(not(feature = "weighted-oit"))]
    {
        let _ = layers;
        0
    }
}

pub(super) fn prepare(
    scene: &TerrainScene,
    payload: Option<&Bound<'_, PyAny>>,
    state: &ConcordiaFrame,
    params: &crate::terrain::render_params::TerrainRenderParams,
) -> Result<Vec<PointLayer>> {
    let_or!(Some(payload) = payload.filter(|value| !value.is_none()) => return Ok(Vec::new()));
    return_if!(payload.len()? == 0 => Ok(Vec::new()));
    #[cfg(not(feature = "weighted-oit"))]
    {
        let _ = (scene, state, params);
        Err(anyhow!(
            "CONCORDIA transparent points require the weighted-oit feature"
        ))
    }
    #[cfg(feature = "weighted-oit")]
    {
        use crate::core::gpu_types::layout;
        use numpy::PyUntypedArrayMethods;
        let device = &scene.device;
        let (width, height) = params.size_px;
        let mut result = Vec::new();
        let layout = device.bind_group_layout("concordia.points.shared.layout", &[
            layout::uniform(0, wgpu::ShaderStages::FRAGMENT),
            layout::filterable_texture_2d(1, wgpu::ShaderStages::FRAGMENT),
            layout::filtering_sampler(2, wgpu::ShaderStages::FRAGMENT),
            layout::unfilterable_texture_2d(3, wgpu::ShaderStages::FRAGMENT),
        ]);
        for item in payload.iter()? {
            let item = item?;
            let linear_light = super::overlays::linear_light_flag(&item)?;
            let array_object = item.get_item("points")?;
            let array = array_object.extract::<numpy::PyReadonlyArray2<f32>>()?;
            reject_if!(array.shape()[1] != 8 =>
                anyhow!("transparent points require N x 8 [NDCxy,size,RGBA,depth] inputs"));
            let mut instances = Vec::with_capacity(array.shape()[0]);
            for row in array.as_array().rows() {
                reject_if!(!row.iter().all(|v| v.is_finite())
                    || row[2] <= 0.0
                    || !(0.0..=1.0).contains(&row[7])
                    || row.iter().skip(3).take(4).any(|v| !(0.0..=1.0).contains(v)) =>
                    anyhow!("transparent points require finite positions, positive size and normalized color/depth"));
                let color = [row[3], row[4], row[5], row[6]];
                let color = crate::core::color_composite::straight_color(color, linear_light);
                instances.push(crate::vector::data::PointInstance {
                    position: [row[0], row[1]],
                    size: row[2],
                    color,
                    rotation: 0.0,
                    uv_offset: [0.0, 0.0],
                    _pad: row[7],
                });
            }
            continue_if!(instances.is_empty());
            let count = u32::try_from(instances.len())
                .map_err(|_| anyhow!("point count exceeds GPU draw instance domain"))?;
            let mut renderer =
                crate::vector::PointRenderer::new(device, wgpu::TextureFormat::Rgba16Float)?;
            let representative = renderer.configure_shared_depth(device, &layout)?;
            renderer.upload_points(device, &scene.queue, &instances)?;
            renderer.prepare_oit(
                &scene.queue,
                &glam::Mat4::IDENTITY.to_cols_array_2d(),
                [width as f32, height as f32],
                1.0,
            );
            let shared = device.bind_buffer_texture_pair(
                "concordia.points.shared", &layout,
                &state.frame_uniform,
                state.cloud.shadow_view(),
                state.cloud.shadow_sampler(),
                state.cartographic_depth_view(),
            );
            let oit = crate::vector::oit::WeightedOIT::new(
                device,
                width,
                height,
                wgpu::TextureFormat::Rgba16Float,
            )?;
            let color = hdr_texture(device, width, height, "concordia.points.color")?;
            let color_view = color.create_view(&Default::default());
            let edl = if item.get_item("edl")?.extract::<bool>()? {
                let strength = item.get_item("edl_strength")?.extract::<f32>()?;
                let radius = item.get_item("edl_radius_px")?.extract::<f32>()?;
                reject_if! {
                    !strength.is_finite() || strength < 0.0 || !radius.is_finite() || radius <= 0.0 =>
                        anyhow!("EDL parameters require finite nonnegative strength and positive radius"),
                }
                let (pipeline, group) =
                    oit.create_edl_pipeline(device, &color_view, strength, radius)?;
                let texture = hdr_texture(device, width, height, "concordia.points.edl")?;
                let view = texture.create_view(&Default::default());
                Some((pipeline, group, texture, view))
            } else {
                None
            };
            let format = super::cartography::source_format(linear_light);
            let mut overlay = crate::core::overlays::OverlayRenderer::new(device, format, false)?;
            overlay.linear_light = linear_light;
            let view = edl.as_ref().map(|value| &value.3).unwrap_or(&color_view);
            overlay.recreate_bind_group(device, Some(view), None, None, None)?;
            overlay.set_enabled(true);
            overlay.upload_uniforms(&scene.queue);
            result.push(PointLayer {
                renderer,
                oit,
                representative,
                shared,
                count,
                _color: color,
                color_view,
                edl,
                overlay,
            });
        }
        let upload = scene.queue.submit(std::iter::empty());
        scene
            .device
            .poll(wgpu::Maintain::WaitForSubmissionIndex(upload));
        Ok(result)
    }
}

pub(super) fn encode(
    scene: &TerrainScene,
    encoder: &mut wgpu::CommandEncoder,
    cartography: &mut super::cartography::Cartography,
    layers: &[PointLayer],
) -> Result<()> {
    #[cfg(not(feature = "weighted-oit"))]
    let _ = (scene, encoder, cartography, layers);
    #[cfg(feature = "weighted-oit")]
    for layer in layers {
        {
            let mut pass = layer.oit.begin_accumulation(encoder);
            pass.set_bind_group(1, &layer.shared, &[]);
            layer.renderer.render_oit_prepared(&mut pass, layer.count);
        }
        {
            let mut pass = encoder.depth_pass(
                "concordia.points.representative_depth", layer.oit.depth_view(),
                wgpu::LoadOp::Clear(1.0),
            );
            pass.set_bind_group(1, &layer.shared, &[]);
            layer.renderer.render_representative_depth(
                &mut pass,
                &layer.representative,
                layer.count,
            );
        }
        {
            let mut pass = color_pass(encoder, &layer.color_view, "concordia.points.compose", true);
            layer.oit.compose(&mut pass);
        }
        if let Some((pipeline, group, _, view)) = &layer.edl {
            let mut pass = color_pass(encoder, view, "concordia.points.edl", true);
            crate::core::shader_registry::record_shader_use("vf.Vector.PointEDL");
            crate::core::gpu_types::draw_fullscreen(&mut pass, pipeline, group);
        }
        let blend = |encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, clear| {
            let mut pass = color_pass(encoder, view, "concordia.points.blend", clear);
            crate::core::shader_registry::record_shader_use("overlays_shader");
            crate::core::gpu_types::draw_fullscreen(&mut pass, &layer.overlay.pipeline, &layer.overlay.bind_group);
            Ok(())
        };
        if layer.overlay.linear_light {
            cartography.layer(scene, encoder, 1.0, |encoder, view| {
                blend(encoder, view, true)
            })?;
        } else {
            cartography.publish(scene, encoder)?;
            let view = cartography.output.create_view(&Default::default());
            blend(encoder, &view, false)?;
        }
    }
    Ok(())
}

#[cfg(feature = "weighted-oit")]
fn color_pass<'a>(
    encoder: &'a mut wgpu::CommandEncoder,
    view: &'a wgpu::TextureView,
    label: &'a str,
    clear: bool,
) -> wgpu::RenderPass<'a> {
    encoder.single_color_pass(
        label, view,
        select_value!(clear =>
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT); otherwise wgpu::LoadOp::Load),
    )
}

#[cfg(feature = "weighted-oit")]
impl PointLayer {
    pub(super) fn representative_texture(&self) -> &wgpu::Texture {
        self.oit.depth_texture()
    }
}
