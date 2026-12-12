use crate::core::gpu_types::DeviceSetup as _;
use super::*;

impl PbrPipelineWithShadows {
    pub fn new(
        device: &Device,
        queue: &Queue,
        material: PbrMaterial,
        enable_shadows: bool,
    ) -> RenderResult<Self> {
        let material_gpu = PbrMaterialGpu::new(device, material)?;
        let scene_uniforms = PbrSceneUniforms::default();
        let scene_uniform_buffer = device
            .tracked_updatable_uniform("pbr_scene_uniforms_buffer", &scene_uniforms)?;
        let lighting_uniforms = PbrLighting::default();
        let lighting_uniform_buffer = device
            .tracked_updatable_uniform("pbr_lighting_uniforms_buffer", &lighting_uniforms)?;

        // P2-06: Shading (BRDF selection) uniforms using MaterialShading
        let shading_uniforms = MaterialShading::default();
        let shading_uniform_buffer = device
            .tracked_updatable_uniform("pbr_shading_uniforms_buffer", &shading_uniforms)?;

        let mut shadow_config = ShadowManagerConfig::default();
        shadow_config.technique = ShadowTechnique::PCF;
        shadow_config.csm.cascade_count = 3;
        shadow_config.csm.shadow_map_size = 2048;
        shadow_config.csm.max_shadow_distance = 200.0;
        shadow_config.csm.pcf_kernel_size = 3;
        shadow_config.csm.depth_bias = 0.005;
        shadow_config.csm.slope_bias = 0.01;
        shadow_config.csm.peter_panning_offset = 0.001;
        shadow_config.csm.debug_mode = 0;

        let globals_bind_group_layout = Self::create_globals_bind_group_layout(device);
        let material_bind_group_layout = Self::create_material_bind_group_layout(device);
        let ibl_bind_group_layout = Self::create_ibl_bind_group_layout(device);
        let ibl_resources = create_fallback_ibl_resources(device, queue)?;

        // P1-06: Initialize light buffer for multi-light support
        let light_buffer = LightBuffer::new(device)?;
        let mut pipeline = Self {
            material: material_gpu,
            scene_uniforms,
            scene_uniform_buffer,
            lighting_uniforms,
            lighting_uniform_buffer,
            shading_uniforms,
            shading_uniform_buffer,
            globals_bind_group: None,
            ibl_resources,
            ibl_bind_group: None,
            shadow_config,
            shadow_manager: None,
            shadow_bind_group: None,
            shadow_bind_group_layout: None,
            globals_bind_group_layout,
            material_bind_group_layout,
            ibl_bind_group_layout,
            render_pipeline: None,
            instanced_pipeline: None,
            pipeline_format: None,
            tone_mapping: ToneMappingConfig::new(ToneMappingMode::Reinhard, 1.0),
            light_buffer,
        };
        pipeline.ensure_ibl_bind_group(device);
        pipeline.ensure_globals_bind_group(device);
        if enable_shadows {
            let manager = ShadowManager::new(device, pipeline.shadow_config.clone())?;
            pipeline.shadow_config = manager.config().clone();
            pipeline.shadow_bind_group_layout = Some(manager.create_bind_group_layout(device));
            pipeline.shadow_manager = Some(manager);
        }
        Ok(pipeline)
    }

    pub fn set_shadow_enabled(&mut self, device: &Device, enabled: bool) {
        if enabled {
            apply_if!(self.shadow_manager.is_none() => self.rebuild_shadow_resources(device))
        } else if self.shadow_manager.is_some() {
            self.drop_shadow_resources();
        }
    }

    pub fn configure_shadows(
        &mut self,
        device: &Device,
        pcf_kernel_size: u32,
        shadow_map_size: u32,
        debug_mode: u32,
    ) {
        self.shadow_config.csm.pcf_kernel_size = pcf_kernel_size;
        self.shadow_config.csm.shadow_map_size = shadow_map_size;
        self.shadow_config.csm.debug_mode = debug_mode;

        apply_if!(self.shadow_manager.is_some() => self.rebuild_shadow_resources(device));
        self.shadow_bind_group = None;
    }

    pub fn set_shadow_technique(&mut self, device: &Device, technique: ShadowTechnique) {
        return_if!(self.shadow_config.technique == technique);

        self.shadow_config.technique = technique;
        apply_if!(self.shadow_manager.is_some() =>
            self.rebuild_shadow_resources(device); otherwise self.shadow_bind_group_layout = None);

        self.shadow_bind_group = None;
    }
}
