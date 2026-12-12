//! GI composition orchestration for P5.4.
//!
//! This module provides the `GiPass` type that owns compute pipelines for
//! `gi/composite.wgsl` and `gi/debug.wgsl`, orchestrating AO, SSGI, and SSR
//! texture composition into the final lighting buffer.

use crate::core::gpu_types::DeviceSetup as _;
mod bind_groups;
mod params;

pub use params::{GiCompositeParams, GiCompositeParamsStd140};

use crate::core::{error::RenderResult, gpu_timing::GpuTimingManager, gpu_types::binding};
use crate::core::resource_tracker::TrackedBuffer;
use wgpu::{
    BindGroupLayout, CommandEncoder, ComputePipeline,
    Device, TextureView,
};

pub struct GiPass {
    pipeline: ComputePipeline,
    bind_group_layout: BindGroupLayout,
    debug_pipeline: ComputePipeline,
    debug_bind_group_layout: BindGroupLayout,
    params_buffer: TrackedBuffer,
    width: u32,
    height: u32,
    params: GiCompositeParams,
    last_composite_ms: f32,
    last_debug_ms: f32,
}

impl GiPass {
    #[cfg(all(test, windows))]
    pub(crate) fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub(crate) fn resize(&mut self, width: u32, height: u32) {
        assign_fields!(self; locals => width, height);
    }

    pub fn new(device: &Device, width: u32, height: u32) -> RenderResult<Self> {
        repeat_calls! { bind [function crate::core::shader_registry::create_labeled_shader_module];
            shader => (device, "p5.gi.composite", include_str!("../../shaders/gi/composite.wgsl")),
            debug_shader => (device, "p5.gi.debug", include_str!("../../shaders/gi/debug.wgsl")),
        };

        let bind_group_layout = bind_groups::create_composite_bind_group_layout(device);
        let pipeline = create_compute_pipeline(device, &shader, &bind_group_layout, "composite");

        let debug_bind_group_layout = bind_groups::create_debug_bind_group_layout(device);
        let debug_pipeline =
            create_compute_pipeline(device, &debug_shader, &debug_bind_group_layout, "debug");

        let params = GiCompositeParams::default();
        let params_std: GiCompositeParamsStd140 = params.into();
        let params_buffer = device.tracked_updatable_uniform("p5.gi.composite.params", &params_std)?;

        Ok(Self {
            pipeline,
            bind_group_layout,
            debug_pipeline,
            debug_bind_group_layout,
            params_buffer,
            width,
            height,
            params,
            last_composite_ms: 0.0,
            last_debug_ms: 0.0,
        })
    }

    field_getters! {
        pub fn params(&self) -> &GiCompositeParams = &params;

        pub fn composite_ms(&self) -> f32 = last_composite_ms;

        pub fn debug_ms(&self) -> f32 = last_debug_ms;
    }

    pub fn update_params<F: FnOnce(&mut GiCompositeParams)>(&mut self, queue: &wgpu::Queue, f: F) {
        f(&mut self.params);
        let std140: GiCompositeParamsStd140 = self.params.into();
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&std140));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        baseline_lighting: &TextureView,
        diffuse_view: &TextureView,
        spec_view: &TextureView,
        ao_view: &TextureView,
        ssgi_view: &TextureView,
        ssr_view: &TextureView,
        normal_view: &TextureView,
        material_view: &TextureView,
        output_view: &TextureView,
        mut timing: Option<&mut GpuTimingManager>,
    ) -> RenderResult<()> {
        use crate::core::gpu_types::descriptor;
        let bind_group = device.bind_group("p5.gi.composite.bg", &self.bind_group_layout, &[
            binding::texture(0, baseline_lighting),
            binding::texture(1, diffuse_view),
            binding::texture(2, spec_view),
            binding::texture(3, ao_view),
            binding::texture(4, ssgi_view),
            binding::texture(5, ssr_view),
            binding::texture(6, normal_view),
            binding::texture(7, material_view),
            binding::texture(8, output_view),
            binding::resource(9, self.params_buffer.as_entire_binding()),
        ]);

        let t0 = std::time::Instant::now();
        let timing_scope = timing
            .as_deref_mut()
            .map(|t| t.begin_scope(encoder, "p5.composite"));

        let mut pass =
            encoder.begin_compute_pass(&descriptor::compute_pass("p5.gi.composite.pass"));
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((self.width + 7) / 8, (self.height + 7) / 8, 1);
        drop(pass);

        if let Some(scope_id) = timing_scope {
            apply_if!(let Some(t) = timing.as_deref_mut() => t.end_scope(encoder, scope_id))
        }

        self.last_composite_ms = t0.elapsed().as_secs_f32() * 1000.0;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_debug(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        ao_view: &TextureView,
        ssgi_view: &TextureView,
        ssr_view: &TextureView,
        debug_output_view: &TextureView,
    ) -> RenderResult<()> {
        use crate::core::gpu_types::descriptor;
        let bind_group = device.bind_group("p5.gi.debug.bg", &self.debug_bind_group_layout, &[
            binding::texture(0, ao_view),
            binding::texture(1, ssgi_view),
            binding::texture(2, ssr_view),
            binding::texture(3, debug_output_view),
        ]);

        let t0 = std::time::Instant::now();
        let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass("p5.gi.debug.pass"));
        pass.set_pipeline(&self.debug_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((self.width + 7) / 8, (self.height + 7) / 8, 1);
        drop(pass);
        self.last_debug_ms = t0.elapsed().as_secs_f32() * 1000.0;
        Ok(())
    }
}

fn create_compute_pipeline(
    device: &Device,
    shader: &wgpu::ShaderModule,
    bind_group_layout: &BindGroupLayout,
    kind: &str,
) -> ComputePipeline {
    let entry_point = match kind {
        "composite" => "cs_gi_composite",
        "debug" => "cs_gi_debug",
        _ => "cs_gi_composite",
    };
    device.compute_entry(
        &format!("p5.gi.{}.pipeline", kind),
        &device.pipeline_layout(&format!("p5.gi.{}.layout", kind), &[bind_group_layout]),
        shader,
        entry_point,
    )
}
