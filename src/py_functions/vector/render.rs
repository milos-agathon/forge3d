use super::*;
use crate::core::gpu::{try_ctx_generation, GpuGeneration};
use crate::vector::api::{PointDef, PolylineDef};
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

pub(super) fn rgba_output_format(linear_light: bool) -> wgpu::TextureFormat {
    if linear_light {
        wgpu::TextureFormat::Rgba16Float
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    }
}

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
    let texture = crate::core::resource_tracker::tracked_create_texture(
        device,
        &wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
    )?;
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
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
    let texture = crate::core::resource_tracker::tracked_create_texture(
        device,
        &wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Uint,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        },
    )?;
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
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
    if scene.line_count > 0 {
        scene.line_renderer.prepare_oit(
            &scene.queue,
            &IDENTITY_VIEW_PROJ,
            viewport,
            crate::vector::line::LineCap::Round,
            crate::vector::line::LineJoin::Round,
            2.0,
        );
    }
    if scene.point_count > 0 {
        let pixel_scale = width.max(height) as f32 * 0.5;
        scene
            .point_renderer
            .prepare_oit(&scene.queue, &IDENTITY_VIEW_PROJ, viewport, pixel_scale);
    }
}

#[cfg(feature = "weighted-oit")]
pub(super) fn render_oit_scene<'a>(
    scene: &'a mut UploadedVectorScene,
    pass: &mut wgpu::RenderPass<'a>,
    _width: u32,
    _height: u32,
) -> PyResult<()> {
    if scene.line_count > 0 {
        scene
            .line_renderer
            .render_oit_prepared(pass, scene.line_count);
    }
    if scene.point_count > 0 {
        scene
            .point_renderer
            .render_oit_prepared(pass, scene.point_count);
    }
    Ok(())
}

pub(super) fn render_pick_scene<'a>(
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
    if scene.line_count > 0 {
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
            .map_err(vector_runtime_err)?;
    }
    Ok(())
}
