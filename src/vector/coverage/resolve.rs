use crate::core::{error::{OrError as _, RenderError}, gpu_types::DeviceSetup as _};
use crate::core::gpu_types::layout::compute::{storage as storage_entry, uniform as uniform_entry};
use super::binning::CoverageBins;
use super::raster::CoverageRasterResources;
use super::types::CoverageGeometry;
use crate::core::resource_tracker::{
    StorageBufferUsage, TrackedBuffer,
};
use bytemuck::{Pod, Zeroable};

const COVERAGE_MEMORY_BUDGET: u64 = 512 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ResolveParams {
    extent_layers: [u32; 4],
    dispatch: [u32; 4],
}

pub struct CoverageResolveResources {
    /// Premultiplied linear RGBA, one `vec4<f32>` per pixel.
    pub output: TrackedBuffer,
    pub output_bytes: u64,
    pub allocation_bytes: u64,
    pub active_pixel_count: u32,
    _colors: TrackedBuffer,
    _params: TrackedBuffer,
    bind_group: wgpu::BindGroup,
}

pub struct CoverageResolver {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl CoverageResolver {
    pub fn new(device: &wgpu::Device) -> Self {
        let source = resolve_shader_source();
        let shader = device.registered_shader("vector_coverage_resolve.wgsl", &source);
        let bind_group_layout = device.bind_group_layout("vf.Vector.Coverage.Resolve.BindGroupLayout", &[
            storage_entry(0, true),
            storage_entry(1, true),
            uniform_entry(2),
            storage_entry(3, false),
            storage_entry(4, false),
            storage_entry(5, true),
        ]);
        let pipeline_layout =
            device.layout_for("vf.Vector.Coverage.Resolve.PipelineLayout", &bind_group_layout);
        let pipeline = device.compute_entry(
            "vf.Vector.Coverage.Resolve.Pipeline",
            &pipeline_layout,
            &shader,
            "main",
        );
        Self {
            pipeline,
            bind_group_layout,
        }
    }

    pub fn prepare(
        &self,
        device: &wgpu::Device,
        geometry: &CoverageGeometry,
        bins: &CoverageBins,
        raster: &CoverageRasterResources,
    ) -> Result<CoverageResolveResources, RenderError> {
        reject_if!(bins.layout.layer_count as usize != geometry.layers.len() => RenderError::upload(
            "vector_coverage_resolve_layout: bin and geometry layer counts differ",
        ));
        let pixel_count = u64::from(geometry.width).checked_mul(u64::from(geometry.height))
            .or_budget_error("vector_coverage_resolve_budget: pixel-count overflow")?;
        let output_bytes = pixel_count.checked_mul(16)
            .or_budget_error("vector_coverage_resolve_budget: output-byte overflow")?;
        let color_bytes = (geometry.layers.len() as u64).checked_mul(16)
            .or_budget_error("vector_coverage_resolve_budget: color-byte overflow")?;
        let allocation_bytes = raster
            .allocation_bytes
            .checked_add(output_bytes)
            .and_then(|bytes| bytes.checked_add(color_bytes))
            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<ResolveParams>() as u64))
            .or_budget_error("vector_coverage_resolve_budget: total-byte overflow")?;
        if allocation_bytes > COVERAGE_MEMORY_BUDGET {
            return Err(RenderError::Budget(format!(
                "vector_coverage_resolve_budget: required={allocation_bytes} \
                 budget={COVERAGE_MEMORY_BUDGET}; refusing to truncate"
            )));
        }

        let colors: Vec<[f32; 4]> = geometry.layers.iter().map(|layer| layer.color).collect();
        let color_buffer = StorageBufferUsage::NO_COPY
            .initialize(device, "vf.Vector.Coverage.LayerColors", bytemuck::cast_slice(&colors))?;
        let params_value = ResolveParams {
            extent_layers: [
                geometry.width,
                geometry.height,
                bins.layout.layer_count,
                u32::try_from(pixel_count)
                    .or_budget_error("vector_coverage_resolve_budget: pixel count exceeds u32")?,
            ],
            dispatch: [raster.resolve_pixel_count, 0, 0, 0],
        };
        let params = device.tracked_uniform("vf.Vector.Coverage.ResolveParams", &params_value)?;
        let output = StorageBufferUsage::COPY_SRC_DST
            .allocate(device, "vf.Vector.Coverage.ResolvedLinearRgba", output_bytes)?;
        let bind_group = device.bind_group(
            "vf.Vector.Coverage.Resolve.BindGroup", &self.bind_group_layout,
            &[
                entry(0, &raster.coverage),
                entry(1, &color_buffer),
                entry(2, &params),
                entry(3, &output),
                entry(4, &bins.overflow),
                entry(5, &raster.resolve_pixels),
            ],
        );
        Ok(CoverageResolveResources {
            output,
            output_bytes,
            allocation_bytes,
            active_pixel_count: raster.resolve_pixel_count,
            _colors: color_buffer,
            _params: params,
            bind_group,
        })
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, resources: &CoverageResolveResources) {
        use crate::core::gpu_types::descriptor;
        encoder.clear_buffer(&resources.output, 0, None);
        return_if!(resources.active_pixel_count == 0);
        crate::core::shader_registry::record_shader_use("vector_coverage_resolve.wgsl");
        let mut pass = encoder
            .begin_compute_pass(&descriptor::compute_pass("vf.Vector.Coverage.Resolve.Pass"));
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &resources.bind_group, &[]);
        pass.dispatch_workgroups(resources.active_pixel_count.div_ceil(64), 1, 1);
    }
}

/// Fixed-order CPU mirror of the resolve kernel.
///
/// Coverage is already the union/conflation result for a whole layer, so each
/// layer is composited exactly once. Layer order is ascending input order,
/// matching the existing vector submission convention: later layers are over.
#[cfg(test)]
pub(super) fn resolve_coverage_cpu(geometry: &CoverageGeometry, coverage: &[f32]) -> Vec<[f32; 4]> {
    let pixel_count = geometry.width as usize * geometry.height as usize;
    assert_eq!(coverage.len(), pixel_count * geometry.layers.len());
    let mut output = vec![[0.0_f32; 4]; pixel_count];
    for pixel in 0..pixel_count {
        let mut accumulated = [0.0_f32; 4];
        for (layer_index, layer) in geometry.layers.iter().enumerate() {
            let alpha =
                (layer.color[3] * coverage[layer_index * pixel_count + pixel]).clamp(0.0, 1.0);
            let remaining = 1.0 - alpha;
            accumulated[0] = layer.color[0] * alpha + accumulated[0] * remaining;
            accumulated[1] = layer.color[1] * alpha + accumulated[1] * remaining;
            accumulated[2] = layer.color[2] * alpha + accumulated[2] * remaining;
            accumulated[3] = alpha + accumulated[3] * remaining;
        }
        output[pixel] = accumulated;
    }
    output
}

fn entry<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    crate::core::gpu_types::binding::resource(binding, buffer.as_entire_binding())
}

pub(super) fn resolve_shader_source() -> String {
    crate::shader_sources::vector_coverage_resolve()
}
