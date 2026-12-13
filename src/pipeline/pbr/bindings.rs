use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::core::gpu_types::binding;

impl PbrPipelineWithShadows {
    pub(super) fn create_globals_bind_group_layout(device: &Device) -> BindGroupLayout {
        use crate::core::gpu_types::layout;
        device.bind_group_layout("pbr_globals_bind_group_layout", &[
            layout::uniform(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
            layout::uniform(1, wgpu::ShaderStages::FRAGMENT),
            // M2: ShadingParamsGPU (BRDF selection)
            layout::uniform(2, wgpu::ShaderStages::FRAGMENT),
            // P1-06: Binding 3 - Light array SSBO (read-only storage)
            layout::read_only_storage(3, wgpu::ShaderStages::FRAGMENT),
            // P1-06: Binding 4 - Light metadata uniform (count, frame, seeds)
            layout::uniform(4, wgpu::ShaderStages::FRAGMENT),
            // P1-06: Binding 5 - Environment params uniform (zeroed until P4 IBL)
            layout::uniform(5, wgpu::ShaderStages::FRAGMENT),
        ])
    }

    pub(super) fn ensure_globals_bind_group(&mut self, device: &Device) -> &BindGroup {
        self.globals_bind_group.get_or_insert_with(|| {
            let [lights, count, environment] = self.light_buffer.current_bindings();
            device.bind_group("pbr_globals_bind_group", &self.globals_bind_group_layout, &[
                binding::resource(0, self.scene_uniform_buffer.as_entire_binding()),
                binding::resource(1, self.lighting_uniform_buffer.as_entire_binding()),
                binding::resource(2, self.shading_uniform_buffer.as_entire_binding()),
                lights,
                count,
                environment,
            ])
        })
    }

    pub(super) fn ensure_ibl_bind_group(&mut self, device: &Device) -> &BindGroup {
        self.ibl_bind_group.get_or_insert_with(|| {
            device.bind_group("pbr_ibl_bind_group", &self.ibl_bind_group_layout, &[
                binding::texture(0, &self.ibl_resources.prefilter_view),
                binding::texture(1, &self.ibl_resources.irradiance_view),
                binding::sampler(2, &self.ibl_resources.irradiance_sampler),
                binding::texture(3, &self.ibl_resources.brdf_lut_view),
            ])
        })
    }

    pub(super) fn create_material_bind_group_layout(device: &Device) -> BindGroupLayout {
        use crate::core::gpu_types::layout;
        device.bind_group_layout("pbr_material_bind_group_layout", &[
            layout::uniform(0, wgpu::ShaderStages::FRAGMENT),
            layout::filterable_texture_2d(1, wgpu::ShaderStages::FRAGMENT),
            layout::filterable_texture_2d(2, wgpu::ShaderStages::FRAGMENT),
            layout::filterable_texture_2d(3, wgpu::ShaderStages::FRAGMENT),
            layout::filterable_texture_2d(4, wgpu::ShaderStages::FRAGMENT),
            layout::filterable_texture_2d(5, wgpu::ShaderStages::FRAGMENT),
            layout::filtering_sampler(6, wgpu::ShaderStages::FRAGMENT),
        ])
    }

    pub(super) fn create_ibl_bind_group_layout(device: &Device) -> BindGroupLayout {
        use crate::core::gpu_types::layout;
        // P4 spec: group(2) bindings - cubemaps for env/spec/irr, 2D for BRDF LUT
        device.bind_group_layout("pbr_ibl_bind_group_layout", &[
            // @group(2) @binding(0) envSpecular : texture_cube<f32>
            layout::filterable_cubemap(0, wgpu::ShaderStages::FRAGMENT),
            // @group(2) @binding(1) envIrradiance : texture_cube<f32>
            layout::filterable_cubemap(1, wgpu::ShaderStages::FRAGMENT),
            // @group(2) @binding(2) envSampler : sampler (filtering + clamp-to-edge)
            layout::filtering_sampler(2, wgpu::ShaderStages::FRAGMENT),
            // @group(2) @binding(3) brdfLUT : texture_2d<f32>
            layout::filterable_texture_2d(3, wgpu::ShaderStages::FRAGMENT),
        ])
    }
}
