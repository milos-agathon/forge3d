use crate::core::gpu_types::{QueueUpload as _, DeviceSetup as _};
use super::*;
use crate::core::resource_tracker::StorageBufferUsage;

impl WavefrontScheduler {
    pub fn set_restir_enabled(&mut self, enabled: bool) {
        self.restir_enabled = enabled;
        self.queue.write_buffer(
            &self.restir_settings,
            12,
            bytemuck::bytes_of(&u32::from(enabled)),
        );
    }

    pub fn set_restir_temporal_enabled(&mut self, enabled: bool) {
        self.restir_temporal_enabled = enabled;
    }

    pub fn restir_spatial_dispatches(&self) -> u32 {
        self.restir_spatial_dispatches
    }

    pub fn set_restir_spatial_enabled(&mut self, enabled: bool) {
        self.restir_spatial_enabled = enabled;
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), Box<dyn std::error::Error>> {
        assign_fields!(self; locals => width, height);
        let queue_capacity = width * height * QUEUE_CAPACITY_SCALE;
        self.queue_buffers = QueueBuffers::new(&self.device, queue_capacity)?;
        self.restir_reservoirs =
            create_reservoir_buffer(&self.device, (width as usize) * (height as usize))?;
        self.restir_light_samples = empty_light_samples_buffer(&self.device)?;
        self.restir_alias_entries = empty_alias_entries_buffer(&self.device)?;
        self.restir_light_probs =
            crate::path_tracing::restir::empty_light_probs_buffer(&self.device)?;
        self.restir_prev =
            create_reservoir_buffer(&self.device, (width as usize) * (height as usize))?;
        self.restir_out =
            create_reservoir_buffer(&self.device, (width as usize) * (height as usize))?;
        self.restir_diag_flags =
            create_diag_flags_buffer(&self.device, (width as usize) * (height as usize))?;
        self.restir_debug_aov =
            create_debug_aov_buffer(&self.device, (width as usize) * (height as usize))?;
        self.restir_gbuffer =
            create_restir_gbuffer(&self.device, (width as usize) * (height as usize))?;
        self.restir_gbuffer_pos =
            create_restir_gbuffer_pos(&self.device, (width as usize) * (height as usize))?;
        self.restir_scene_spatial_bind_group = None;
        let mat_zero: Vec<u32> = vec![0u32; (width as usize) * (height as usize)];
        self.restir_gbuffer_mat = StorageBufferUsage::COPY_SRC_DST
            .initialize(&self.device, "restir-gbuffer-mat", bytemuck::cast_slice(&mat_zero))?;
        let px_count = (width as usize) * (height as usize);
        let aov_bytes: u64 = (px_count * std::mem::size_of::<[f32; 4]>()) as u64;
        self.aov_albedo = StorageBufferUsage::COPY_SRC_DST
            .allocate(&self.device, "aov-albedo", aov_bytes)?;
        self.aov_depth = StorageBufferUsage::COPY_SRC_DST
            .allocate(&self.device, "aov-depth", aov_bytes)?;
        self.aov_normal = StorageBufferUsage::COPY_SRC_DST
            .allocate(&self.device, "aov-normal", aov_bytes)?;
        let medium_init: [f32; 4] = [0.0, 0.0, 0.0, 0.0];
        self.medium_params =
            self.device.tracked_updatable_uniform("medium-params-uniform", &medium_init)?;
        Ok(())
    }

    pub fn set_restir_light_data(
        &mut self,
        light_samples: TrackedBuffer,
        alias_entries: TrackedBuffer,
    ) {
        self.restir_light_samples = light_samples;
        self.restir_alias_entries = alias_entries;
    }

    pub fn set_restir_light_probs(&mut self, light_probs: TrackedBuffer) {
        self.restir_light_probs = light_probs;
    }

    pub fn frame_index(&self) -> u32 {
        self.frame_index
    }

    pub fn reset_frame_index(&mut self) {
        self.frame_index = 0;
    }

    pub fn set_medium_params(&self, g: f32, sigma_t: f32, density: f32, enable: bool) {
        let val: [f32; 4] = [g, sigma_t, density, if enable { 1.0 } else { 0.0 }];
        self.queue.write_slice(&self.medium_params, &val);
    }

    pub fn set_environment_params(
        &self,
        environment: &crate::path_tracing::reference_scene::ReferenceEnvironmentRaw,
    ) {
        self.queue.write_value(&self.environment_params, environment);
    }

    pub fn set_hair_segments_buffer(&mut self, buffer: TrackedBuffer) {
        self.hair_segments = buffer;
    }

    pub fn set_restir_debug_aov_mode(&self, enabled: bool) {
        let val: [u32; 4] = [
            if enabled { 1 } else { 0 },
            0,
            0,
            u32::from(self.restir_enabled),
        ];
        self.queue.write_slice(&self.restir_settings, &val);
    }

    pub fn set_qmc_mode(&self, mode: u32) {
        self.queue
            .write_buffer(&self.restir_settings, 4, bytemuck::cast_slice(&[mode]));
    }

    pub fn set_adaptive_rr_threshold(&self, threshold: f32) {
        self.queue.write_buffer(
            &self.restir_settings,
            8,
            bytemuck::cast_slice(&[threshold.to_bits()]),
        );
    }

    pub fn set_adaptive_spp_limit(&self, limit: u32) {
        self.queue
            .write_buffer(&self.restir_settings, 8, bytemuck::cast_slice(&[limit]));
    }

    field_setters! {
        pub fn set_instances_buffer(&mut self, buffer: TrackedBuffer) => instances_buffer;

        pub fn set_blas_descs_buffer(&mut self, buffer: TrackedBuffer) => blas_descs;
    }

    /// Whether the ReSTIR scene-spatial bind group has been initialized
    /// (i.e. `dispatch_restir_spatial` would not early-return for a missing
    /// scene binding).
    pub fn restir_scene_bound(&self) -> bool {
        self.restir_scene_spatial_bind_group.is_some()
    }
}
