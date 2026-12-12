use crate::core::gpu_types::DeviceSetup as _;
#[cfg(feature = "weighted-oit")]
use crate::core::gpu_types::labeled_encoder;
use super::*;
use crate::core::gpu::{try_ctx_generation, GpuGeneration};
#[cfg(feature = "weighted-oit")]
use crate::core::resource_tracker::TrackedTexture;
use crate::vector::api::{PointDef, PolylineDef};
#[cfg(feature = "weighted-oit")]
use crate::vector::oit::WeightedOIT;
use crate::vector::{LineRenderer, PointRenderer};

pub(super) const IDENTITY_VIEW_PROJ: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

pub(super) struct UploadedVectorScene {
    pub(super) gpu: Arc<GpuGeneration>,
    pub(super) device: Arc<wgpu::Device>,
    pub(super) queue: Arc<wgpu::Queue>,
    pub(super) point_renderer: PointRenderer,
    pub(super) line_renderer: LineRenderer,
    pub(super) point_count: u32,
    pub(super) line_count: u32,
}

impl UploadedVectorScene {
    /// Commit `Queue::write_buffer` staging writes before the encoded draw.
    ///
    /// Point/line instance data and per-draw uniforms are uploaded while the
    /// command buffer is being assembled.  An empty submit is the explicit
    /// wgpu upload boundary; the following render submit remains ordered after
    /// it. Wait only for that upload submission (not global GPU idle), because
    /// Metal otherwise intermittently starts the draw against zero-filled
    /// instance/uniform buffers.
    pub(super) fn flush_uploads(&self) {
        let upload = self.queue.submit(std::iter::empty());
        self.device
            .poll(wgpu::Maintain::WaitForSubmissionIndex(upload));
    }
}

pub(super) fn vector_runtime_err<E: std::fmt::Display>(error: E) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

pub(super) fn finish_vector_gpu(gpu: &Arc<GpuGeneration>) -> PyResult<()> {
    gpu.check_live()?;
    crate::core::certificate::observe_gpu_generation(gpu, false);
    Ok(())
}

pub(super) fn viewport_dims(width: u32, height: u32) -> [f32; 2] {
    [width as f32, height as f32]
}

pub(super) fn create_rgba_target(
    device: &wgpu::Device,
    label: &'static str,
    width: u32,
    height: u32,
) -> PyResult<(
    crate::core::resource_tracker::TrackedTexture,
    wgpu::TextureView,
)> {
    create_rgba_target_with_format(
        device,
        label,
        width,
        height,
        wgpu::TextureFormat::Rgba8Unorm,
    )
}

pub(super) use crate::core::color_composite::rgba_output_format;

pub(super) fn create_rgba_target_with_format(
    device: &wgpu::Device,
    label: &'static str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> PyResult<(
    crate::core::resource_tracker::TrackedTexture,
    wgpu::TextureView,
)> {
    let texture = device.tracked_sampled_readback_target(label, [width, height], format)?;
    let view = texture.default_view();
    Ok((texture, view))
}

pub(super) fn create_pick_target(
    device: &wgpu::Device,
    label: &'static str,
    width: u32,
    height: u32,
) -> PyResult<(
    crate::core::resource_tracker::TrackedTexture,
    wgpu::TextureView,
)> {
    let texture = device.tracked_readback_target(label, [width, height], wgpu::TextureFormat::R32Uint)?;
    let view = texture.default_view();
    Ok((texture, view))
}

pub(super) fn upload_vector_scene(
    point_defs: &[PointDef],
    poly_defs: &[PolylineDef],
) -> PyResult<UploadedVectorScene> {
    let gpu = try_ctx_generation()?;
    let (device, queue) = (gpu.device.clone(), gpu.queue.clone());
    let mut point_renderer =
        PointRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm).map_err(vector_runtime_err)?;
    let mut line_renderer =
        LineRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm).map_err(vector_runtime_err)?;

    if !point_defs.is_empty() {
        let instances = point_renderer
            .pack_points(point_defs)
            .map_err(vector_runtime_err)?;
        point_renderer
            .upload_points(&device, &queue, &instances)
            .map_err(vector_runtime_err)?;
    }

    if !poly_defs.is_empty() {
        let instances = line_renderer
            .pack_polylines(poly_defs)
            .map_err(vector_runtime_err)?;
        line_renderer
            .upload_lines(&device, &queue, &instances)
            .map_err(vector_runtime_err)?;
    }

    Ok(UploadedVectorScene {
        gpu,
        device,
        queue,
        point_renderer,
        line_renderer,
        point_count: point_defs.len() as u32,
        line_count: poly_defs.len() as u32,
    })
}

#[cfg(feature = "weighted-oit")]
pub(super) fn prepare_oit_scene(scene: &mut UploadedVectorScene, width: u32, height: u32) {
    let viewport = viewport_dims(width, height);
    apply_if!(scene.line_count > 0 =>
        scene.line_renderer.prepare_oit(
            &scene.queue,
            &IDENTITY_VIEW_PROJ,
            viewport,
            crate::vector::line::LineCap::Round,
            crate::vector::line::LineJoin::Round,
            2.0,
        ));
    if scene.point_count > 0 {
        let pixel_scale = width.max(height) as f32 * 0.5;
        scene
            .point_renderer
            .prepare_oit(&scene.queue, &IDENTITY_VIEW_PROJ, viewport, pixel_scale);
    }
}

#[cfg(feature = "weighted-oit")]
fn render_oit_scene<'a>(scene: &'a mut UploadedVectorScene, pass: &mut wgpu::RenderPass<'a>) {
    apply_if! {
        scene.line_count > 0 => scene.line_renderer.render_oit_prepared(pass, scene.line_count),
        scene.point_count > 0 => scene.point_renderer.render_oit_prepared(pass, scene.point_count),
    }
}

fn render_pick_scene<'a>(
    scene: &'a mut UploadedVectorScene,
    pass: &mut wgpu::RenderPass<'a>,
    width: u32,
    height: u32,
    base_pick_id: u32,
) -> PyResult<()> {
    let viewport = viewport_dims(width, height);
    let mut base = base_pick_id;
    if scene.point_count > 0 {
        scene
            .point_renderer
            .render_pick(
                pass,
                &scene.queue,
                &IDENTITY_VIEW_PROJ,
                viewport,
                1.0,
                scene.point_count,
                base,
            )
            .map_err(vector_runtime_err)?;
        base += scene.point_count;
    }
    apply_if!(scene.line_count > 0 =>
        scene
        .line_renderer
        .render_pick(
            pass,
            &scene.queue,
            &IDENTITY_VIEW_PROJ,
            viewport,
            scene.line_count,
            base,
        )
        .map_err(vector_runtime_err)?);
    Ok(())
}

pub(super) fn begin_vector_color_pass<'pass>(
    encoder: &'pass mut wgpu::CommandEncoder,
    view: &'pass wgpu::TextureView,
    resolve_target: Option<&'pass wgpu::TextureView>,
    label: &str,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'pass>>,
) -> wgpu::RenderPass<'pass> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        occlusion_query_set: None,
        timestamp_writes,
    })
}

pub(super) fn encode_vector_pick(
    scene: &mut UploadedVectorScene,
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    size: [u32; 2],
    base_pick_id: u32,
    label: &str,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) -> PyResult<()> {
    let mut pass = begin_vector_color_pass(encoder, target, None, label, timestamp_writes);
    let [width, height] = size;
    render_pick_scene(scene, &mut pass, width, height, base_pick_id)
}

cfg_items! { feature = "weighted-oit";
    pub(super) fn submit_oit_accumulation(
        scene: &mut UploadedVectorScene,
        oit: &WeightedOIT,
        encoder_label: &str,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut encoder = labeled_encoder(&scene.device, encoder_label);
        {
            let mut pass = oit.begin_accumulation_timed(&mut encoder, timestamp_writes);
            render_oit_scene(scene, &mut pass);
        }
        let submission = scene.queue.submit(Some(encoder.finish()));
        scene
            .device
            .poll(wgpu::Maintain::WaitForSubmissionIndex(submission));
    }

    pub(super) fn encode_oit_composition(
        oit: &WeightedOIT,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        label: &str,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = begin_vector_color_pass(encoder, target, None, label, timestamp_writes);
        oit.compose(&mut pass);
    }

    pub(super) struct OitPickLabels {
        pub(super) color_target: &'static str,
        pub(super) pick_target: &'static str,
        pub(super) accumulation_encoder: &'static str,
        pub(super) post_encoder: &'static str,
        pub(super) compose_pass: &'static str,
        pub(super) pick_pass: &'static str,
        pub(super) passes: [(&'static str, u32); 3],
    }

    pub(super) struct OitPickFrame {
        pick_view: wgpu::TextureView,
        pub(super) ids: TrackedTexture,
        color_view: wgpu::TextureView,
        pub(super) rgba: TrackedTexture,
        oit: WeightedOIT,
    }

    impl OitPickFrame {
        pub(super) fn new(
            scene: &UploadedVectorScene,
            [width, height]: [u32; 2],
            labels: &OitPickLabels,
        ) -> PyResult<Self> {
            let oit = WeightedOIT::new(
                &scene.device,
                width,
                height,
                wgpu::TextureFormat::Rgba8Unorm,
            )
            .map_err(vector_runtime_err)?;
            let (rgba, color_view) =
                create_rgba_target(&scene.device, labels.color_target, width, height)?;
            let (ids, pick_view) =
                create_pick_target(&scene.device, labels.pick_target, width, height)?;
            Ok(Self {
                pick_view,
                ids,
                color_view,
                rgba,
                oit,
            })
        }

        pub(super) fn draw(
            &self,
            scene: &mut UploadedVectorScene,
            [width, height]: [u32; 2],
            base_pick_id: u32,
            labels: &OitPickLabels,
        ) -> PyResult<VectorPassTiming> {
            prepare_oit_scene(scene, width, height);
            scene.flush_uploads();
            let mut timing = VectorPassTiming::new(scene.device.clone(), &scene.queue, 3)?;
            let [accumulate, compose, pick] = labels
                .passes
                .map(|(label, draws)| timing.reserve(label, draws));
            submit_oit_accumulation(
                scene,
                &self.oit,
                labels.accumulation_encoder,
                timing.render_pass_writes(accumulate),
            );

            let mut post_encoder =
                labeled_encoder(&scene.device, labels.post_encoder);
            encode_oit_composition(
                &self.oit,
                &mut post_encoder,
                &self.color_view,
                labels.compose_pass,
                timing.render_pass_writes(compose),
            );
            encode_vector_pick(
                scene,
                &mut post_encoder,
                &self.pick_view,
                [width, height],
                base_pick_id,
                labels.pick_pass,
                timing.render_pass_writes(pick),
            )?;
            timing.resolve(&mut post_encoder);
            scene.flush_uploads();
            scene.queue.submit(Some(post_encoder.finish()));
            crate::core::gpu::wait_for_device_idle(&scene.device);
            Ok(timing)
        }
    }
}
