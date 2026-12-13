use crate::core::{gpu::read_mapped_vec, gpu_types::draw_fullscreen};
use crate::core::gpu_types::{DeviceSetup as _, RenderPassExt as _, labeled_encoder};
use super::jitter_model::{
    build_model, jitter_evidence, reduce_measurements, DdJitterReport, DEFAULT_FRAMES,
};
use super::jitter_pipeline::create_pipelines;
use super::gpu::selftest_on;
use crate::core::error::{RenderError, RenderResult};
use crate::core::resource_tracker::{
    tracked_create_buffer_from_bytes, tracked_readback_buffer, tracked_texture_2d,
    tracked_uniform_buffer, StorageBufferUsage,
};
use sha2::{Digest, Sha256};

pub(super) const LABEL: &str = "dupla.dd_jitter";

fn read_measurements(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    count: u32,
) -> RenderResult<Vec<[f32; 2]>> {
    let slice = buffer.slice(..count as u64 * 8);
    let receiver = crate::core::gpu::map_read_channel(&slice);
    crate::core::gpu::wait_for_device_idle(&device);
    receiver
        .recv()
        .map_err(|error| RenderError::readback(format!("jitter callback failed: {error}")))?
        .map_err(|error| RenderError::readback(format!("jitter map failed: {error}")))?;
    Ok(read_mapped_vec(buffer, &slice))
}

fn hash_render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> RenderResult<String> {
    let bytes = crate::renderer::readback::read_texture_tight(
        device,
        queue,
        texture,
        (width, height),
        wgpu::TextureFormat::Rgba8Unorm,
    )
    .map_err(|error| RenderError::readback(format!("jitter render readback failed: {error}")))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}

pub fn jitter_demo(frames: u32) -> RenderResult<DdJitterReport> {
    use crate::core::gpu_types::{descriptor, color_attachment, binding};
    reject_if!(frames == 0 || frames > DEFAULT_FRAMES =>
        RenderError::render("DD jitter demo frames must be in 1..=1000"));
    let context = crate::core::gpu::try_ctx_generation()?;
    let capability = selftest_on(&context)?;
    let device = &context.device;
    let queue = &context.queue;
    let capture = crate::core::certificate::begin_render_capture("dupla.dd_jitter");

    let model = build_model(frames)?;

    repeat_calls! {
        bind [function tracked_create_buffer_from_bytes;
            before (device)
            after (wgpu::BufferUsages::STORAGE)
            then (?)
        ];
        positions => ("dupla.jitter.positions", bytemuck::cast_slice(&model.points)),
        camera_buffer => ("dupla.jitter.cameras", bytemuck::cast_slice(&model.cameras)),
    };
    let globals_buffer =
        tracked_uniform_buffer(device, "dupla.jitter.globals", bytemuck::bytes_of(&model.globals))?;
    let result_size = frames as u64 * 8;
    let output = StorageBufferUsage::COPY_SRC.allocate(device, "dupla.jitter.output", result_size)?;
    let readback = tracked_readback_buffer(device, "dupla.jitter.readback", result_size)?;
    reject_if!(std::env::var_os("FORGE3D_DD_FORCE_JITTER_FAIL").is_some() =>
        RenderError::render("forced DD jitter failure"));

    let pipelines = create_pipelines(device, capability.two_prod_variant)?;
    let bind_group = device.bind_group(
        "dupla.dd_jitter.bind_group",
        &pipelines.bind_group_layout,
        &binding::buffers([
            (0, &positions),
            (1, &camera_buffer),
            (2, &output),
            (3, &globals_buffer),
        ]),
    );
    let target = tracked_texture_2d(
        device,
        "dupla.dd_jitter.target",
        64,
        64,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
    )?;
    let view = target.default_view();

    let mut encoder = labeled_encoder(device, "dupla.dd_jitter.encoder");
    let mut timing = crate::core::gpu_timing::OneShotTiming::for_current_device();
    let timing_scope = timing.begin(&mut encoder, "dupla.dd_jitter");
    {
        let mut pass =
            encoder.begin_compute_pass(&descriptor::compute_pass("dupla.dd_jitter.measure"));
        pass.set_pipeline(&pipelines.compute);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(frames.div_ceil(256), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, result_size);
    {
        let mut pass = encoder.color_pass(
            "dupla.dd_jitter.render_pass",
            &[Some(color_attachment(
                &view,
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            ))],
        );
        draw_fullscreen(&mut pass, &pipelines.render, &bind_group);
    }
    timing.end(&mut encoder, timing_scope, 2);

    timing.submit(&queue, encoder);
    crate::core::gpu::wait_for_device_idle(&device);
    crate::core::shader_registry::record_shader_use(LABEL);
    apply_if!(!timing.record_into_certificate() =>
        crate::core::certificate::record_pass("dupla.dd_jitter", 0.0, 2));
    let measured = read_measurements(device, &readback, frames)?;
    let dd_hash_a = hash_render(device, queue, &target, 64, 64)?;
    let mut second = labeled_encoder(device, "dupla.dd_jitter.second_render");
    {
        let mut pass = second.color_pass(
            "dupla.dd_jitter.second_render_pass",
            &[Some(color_attachment(
                &view,
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
            ))],
        );
        draw_fullscreen(&mut pass, &pipelines.render, &bind_group);
    }
    queue.submit(Some(second.finish()));
    crate::core::gpu::wait_for_device_idle(&device);
    let dd_hash_b = hash_render(device, queue, &target, 64, 64)?;

    let metrics = reduce_measurements(&measured, &model)?;
    super::jitter_model::validate_acceptance(&metrics, frames, (&dd_hash_a, &dd_hash_b))?;
    let shader_hash = crate::core::shader_registry::shader_hashes_snapshot()
        .get(LABEL)
        .cloned()
        .unwrap_or_default();
    crate::core::certificate::record_jitter_evidence(jitter_evidence(
        &capability,
        frames,
        &metrics,
        shader_hash,
        (&dd_hash_a, &dd_hash_b),
    ));
    context.check_live()?;
    crate::core::certificate::observe_gpu_generation(&context, false);
    capture.finish();
    let certificate_json = crate::core::certificate::execution_report_json()?;
    Ok(DdJitterReport {
        dd_errors_px: metrics.dd_errors_px,
        f32_errors_px: metrics.f32_errors_px,
        dd_max_error_px: metrics.dd_max_error_px,
        f32_max_error_px: metrics.f32_max_error_px,
        raw_over_one_px: metrics.raw_over_one_px,
        dd_hash_a,
        dd_hash_b,
        backend: capability.backend,
        shader_label: LABEL.to_string(),
        certificate_json,
    })
}
