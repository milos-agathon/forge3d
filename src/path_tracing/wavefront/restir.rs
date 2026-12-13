use crate::core::gpu_types::DeviceSetup as _;
use super::*;

impl WavefrontScheduler {
    pub(super) fn dispatch_restir_for_primary(
        &mut self,
        encoder: &mut CommandEncoder,
        uniforms_buffer: &Buffer,
        scene_bind_group: &BindGroup,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.dispatch_restir_init(encoder, uniforms_buffer, scene_bind_group)?;
        let bytes = self.restir_prev.size();
        if self.restir_temporal_enabled && self.frame_index > 0 {
            self.dispatch_restir_temporal(encoder, uniforms_buffer, scene_bind_group)?;
            encoder.copy_buffer_to_buffer(&self.restir_out, 0, &self.restir_prev, 0, bytes);
        } else {
            encoder.copy_buffer_to_buffer(&self.restir_reservoirs, 0, &self.restir_prev, 0, bytes);
        }
        if self.restir_spatial_enabled {
            self.dispatch_restir_spatial(encoder, uniforms_buffer, scene_bind_group)?;
            encoder.copy_buffer_to_buffer(&self.restir_out, 0, &self.restir_prev, 0, bytes);
            self.restir_spatial_dispatches += 1;
        }
        Ok(())
    }

    fn create_restir_spatial_bind_group(&self) -> Result<BindGroup, Box<dyn std::error::Error>> {
        Ok(self.device.bind_buffers(
            "restir-spatial-bind-group", &self.pipelines.restir_spatial_bind_group_layout,
            [(0, &self.restir_prev), (1, &self.restir_out)],
        ))
    }

    pub fn init_restir_scene_spatial_bind_group(
        &mut self,
        area_lights: &Buffer,
        directional_lights: &Buffer,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let bg = self.device.bind_buffers(
            "restir-scene-spatial-bind-group", &self.pipelines.restir_scene_spatial_bind_group_layout,
            [
                (4, area_lights),
                (5, directional_lights),
                (10, &self.restir_gbuffer),
                (11, &self.restir_gbuffer_pos),
            ],
        );
        self.restir_scene_spatial_bind_group = Some(bg);
        Ok(())
    }

    pub(super) fn dispatch_restir_spatial(
        &self,
        encoder: &mut CommandEncoder,
        uniforms_buffer: &Buffer,
        _scene_bind_group: &BindGroup,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use crate::core::gpu_types::descriptor;
        let uniforms_bind_group = self.create_uniforms_bind_group(uniforms_buffer)?;
        let spatial_bind_group = self.create_restir_spatial_bind_group()?;
        let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass("restir-spatial-pass"));
        pass.set_pipeline(&self.pipelines.restir_spatial);
        pass.set_bind_group(0, &uniforms_bind_group, &[]);
        if let Some(ref scene_spatial_bg) = self.restir_scene_spatial_bind_group {
            pass.set_bind_group(1, scene_spatial_bg, &[]);
        } else {
            return Err("ReSTIR spatial dispatch requires a scene binding".into());
        }
        crate::core::shader_registry::record_shader_use("pt-restir-spatial-shader");
        pass.set_bind_group(2, &spatial_bind_group, &[]);
        let num_pixels = self.width * self.height;
        let workgroups = (num_pixels + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
        pass.dispatch_workgroups(workgroups, 1, 1);
        Ok(())
    }

    pub(super) fn dispatch_restir_temporal(
        &self,
        encoder: &mut CommandEncoder,
        uniforms_buffer: &Buffer,
        scene_bind_group: &BindGroup,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use crate::core::gpu_types::descriptor;
        let uniforms_bind_group = self.create_uniforms_bind_group(uniforms_buffer)?;
        let temporal_bind_group = self.create_restir_temporal_bind_group()?;
        let mut pass =
            encoder.begin_compute_pass(&descriptor::compute_pass("restir-temporal-pass"));
        pass.set_pipeline(&self.pipelines.restir_temporal);
        pass.set_bind_group(0, &uniforms_bind_group, &[]);
        pass.set_bind_group(1, scene_bind_group, &[]);
        pass.set_bind_group(2, &temporal_bind_group, &[]);
        let num_pixels = self.width * self.height;
        let workgroups = (num_pixels + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
        pass.dispatch_workgroups(workgroups, 1, 1);
        Ok(())
    }

    fn create_restir_bind_group(&self) -> Result<BindGroup, Box<dyn std::error::Error>> {
        Ok(self.device.bind_buffers("restir-bind-group", &self.pipelines.restir_bind_group_layout, [
            (0, &self.restir_reservoirs),
            (1, &self.restir_light_samples),
            (2, &self.restir_alias_entries),
            (3, &self.restir_light_probs),
        ]))
    }

    fn create_restir_temporal_bind_group(&self) -> Result<BindGroup, Box<dyn std::error::Error>> {
        Ok(self.device.bind_buffers(
            "restir-temporal-bind-group", &self.pipelines.restir_temporal_bind_group_layout,
            [
                (0, &self.restir_prev),
                (1, &self.restir_reservoirs),
                (2, &self.restir_out),
            ],
        ))
    }

    pub(super) fn dispatch_restir_init(
        &self,
        encoder: &mut CommandEncoder,
        uniforms_buffer: &Buffer,
        scene_bind_group: &BindGroup,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use crate::core::gpu_types::descriptor;
        let uniforms_bind_group = self.create_uniforms_bind_group(uniforms_buffer)?;
        let restir_bind_group = self.create_restir_bind_group()?;
        let mut pass = encoder.begin_compute_pass(&descriptor::compute_pass("restir-init-pass"));
        pass.set_pipeline(&self.pipelines.restir_init);
        pass.set_bind_group(0, &uniforms_bind_group, &[]);
        pass.set_bind_group(1, scene_bind_group, &[]);
        pass.set_bind_group(2, &restir_bind_group, &[]);
        let num_pixels = self.width * self.height;
        let workgroups = (num_pixels + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
        pass.dispatch_workgroups(workgroups, 1, 1);
        Ok(())
    }
}
