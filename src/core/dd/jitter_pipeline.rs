use crate::core::gpu_types::{DeviceSetup as _, layout as gpu_layout};
use super::gpu_exec::assemble_with_entry;
use super::gpu_report::TwoProdVariant;
use crate::core::error::{RenderError, RenderResult};
use crate::core::shader_registry::create_labeled_shader_module;
use wgpu::{BindGroupLayoutEntry, ShaderStages};

const SHADER: &str = include_str!("../../shaders/dd_jitter.wgsl");

pub(super) struct JitterPipelines {
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub compute: wgpu::ComputePipeline,
    pub render: wgpu::RenderPipeline,
}

pub(super) fn create_pipelines(
    device: &wgpu::Device,
    variant: TwoProdVariant,
) -> RenderResult<JitterPipelines> {
    let source = assemble_with_entry(variant, SHADER);
    let parsed = naga::front::wgsl::parse_str(&source)
        .map_err(|error| RenderError::render(format!("DD jitter WGSL parse failed: {error}")))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&parsed)
    .map_err(|error| RenderError::render(format!("DD jitter WGSL validation failed: {error}")))?;
    let module = create_labeled_shader_module(device, super::jitter::LABEL, &source);
    let bind_group_layout = device.bind_group_layout(
        "dupla.dd_jitter.layout",
        &repeat_calls! { array using [function storage_entry];
            (0, true, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::COMPUTE),
            (1, true, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::COMPUTE),
            (2, false, wgpu::ShaderStages::COMPUTE),
            ; after [
                uniform_entry(3, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::COMPUTE)
            ]
        },
    );
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("dupla.dd_jitter.pipeline_layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let compute = device.compute_entry(
        "dupla.dd_jitter.compute",
        &pipeline_layout,
        &module,
        "measure_jitter",
    );
    repeat_calls! { bind [function render_pipeline; before (device, &pipeline_layout, &module)];
        render => ("dupla.dd_jitter.render", "vs_dd"),
        _raw => ("dupla.dd_jitter.raw_render", "vs_raw_f32"),
    };
    apply_if! {
        let Some(validation) = crate::core::degradation::degradations_snapshot()
            .into_iter()
            .find(|item| {
                item.kind == "validation_error"
                    && matches!(
                        item.name.as_str(),
                        "dupla.dd_jitter.compute"
                            | "dupla.dd_jitter.render"
                            | "dupla.dd_jitter.raw_render"
                    )
            }) => return Err(RenderError::render(format!(
            "DD jitter pipeline validation failed for {}: {}",
            validation.name, validation.consequence
        ))),
    }
    Ok(JitterPipelines {
        bind_group_layout,
        compute,
        render,
    })
}

fn storage_entry(binding: u32, read_only: bool, visibility: ShaderStages) -> BindGroupLayoutEntry {
    gpu_layout::buffer(
        binding,
        visibility,
        wgpu::BufferBindingType::Storage { read_only },
    )
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    gpu_layout::uniform(binding, visibility)
}

fn render_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    label: &str,
    entry: &str,
) -> wgpu::RenderPipeline {
    use crate::core::gpu_types::descriptor;
    descriptor::fullscreen_pipeline(
        device, label,
        Some(layout), module,
        entry, "fs_main",
        wgpu::TextureFormat::Rgba8Unorm,
    )
}
