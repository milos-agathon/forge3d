use super::*;
use crate::core::resource_tracker::{tracked_updatable_uniform_buffer, TrackedBuffer};
use crate::terrain::pipeline::heightfield;

type PipelineResources = (wgpu::ComputePipeline, wgpu::BindGroupLayout, TrackedBuffer);

// Both kernels use the same four slots. Keep diagnostic labels static and the
// includes literal so the build-time shader registry sees both modules.
macro_rules! resources {
    ($device:expr, $name:literal, $label:literal, $source:expr, $defaults:expr) => {{
        let shader = crate::core::shader_registry::create_labeled_shader_module($device, $label, $source);
        let layout = heightfield::bind_group_layout($device, concat!($name, ".bind_group_layout"));
        let pipeline = heightfield::pipeline(
            $device, &layout, &shader,
            concat!($name, ".pipeline_layout"), concat!($name, ".compute_pipeline"),
        );
        let buffer = tracked_updatable_uniform_buffer(
            $device, concat!($name, ".uniform_buffer"), bytemuck::bytes_of(&$defaults),
        )?;
        Ok((pipeline, layout, buffer))
    }};
}

pub(super) fn create_height_ao_pipeline_resources(device: &wgpu::Device) -> Result<PipelineResources> {
    resources!(device, "height_ao", "heightfield_ao.wgsl",
        include_str!("../../../shaders/heightfield_ao.wgsl"),
        HeightAoUniforms {
            params0: [6.0, 16.0, 200.0, 1.0],
            params1: [1.0, 1.0, 1.0, 0.0],
            params2: [1.0, 1.0, 1.0, 1.0],
        }
    )
}

pub(super) fn create_sun_vis_pipeline_resources(device: &wgpu::Device) -> Result<PipelineResources> {
    resources!(device, "sun_vis", "heightfield_sun_vis.wgsl",
        include_str!("../../../shaders/heightfield_sun_vis.wgsl"),
        SunVisUniforms {
            params0: [4.0, 24.0, 400.0, 1.0],
            params1: [1.0, 1.0, 1.0, 0.0],
            params2: [1.0, 1.0, 1.0, 1.0],
            params3: [0.0, 1.0, 0.0, 0.01],
        }
    )
}
