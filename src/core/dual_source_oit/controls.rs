use super::*;

impl DualSourceOITRenderer {
    pub fn set_mode(&mut self, mode: DualSourceOITMode) {
        self.mode = mode;
        self.update_compose_uniforms();
    }

    pub fn mode(&self) -> DualSourceOITMode {
        self.mode
    }

    pub fn set_quality(&mut self, quality: DualSourceOITQuality) {
        self.quality = quality;
        self.update_uniforms_for_quality();
    }

    pub fn quality(&self) -> DualSourceOITQuality {
        self.quality
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        self.update_compose_uniforms();
    }

    field_getters! {
        pub fn is_enabled(&self) -> bool = enabled;

        pub fn is_dual_source_supported(&self) -> bool = dual_source_supported;
    }

    pub fn get_operating_mode(&self) -> DualSourceOITMode {
        return_if!(!self.enabled => DualSourceOITMode::Disabled);

        match self.mode {
            DualSourceOITMode::Disabled | DualSourceOITMode::WBOITFallback => self.mode,
            DualSourceOITMode::DualSource | DualSourceOITMode::Automatic => {
                DualSourceOITMode::supported(self.dual_source_supported)
            }
        }
    }

    fn update_uniforms_for_quality(&mut self) {
        let (alpha_correction, depth_weight_scale, max_fragments) = match self.quality {
            DualSourceOITQuality::Low => (1.0, 0.5, 4.0),
            DualSourceOITQuality::Medium => (1.1, 1.0, 8.0),
            DualSourceOITQuality::High => (1.2, 1.5, 16.0),
            DualSourceOITQuality::Ultra => (1.3, 2.0, 32.0),
        };
        self.uniforms.alpha_correction = alpha_correction;
        self.uniforms.depth_weight_scale = depth_weight_scale;
        self.uniforms.max_fragments = max_fragments;
        self.uniforms.premultiply_factor = 1.0;
    }

    fn update_compose_uniforms(&mut self) {
        self.compose_uniforms.use_dual_source = match self.get_operating_mode() {
            DualSourceOITMode::DualSource => 1,
            _ => 0,
        };
    }

    pub fn upload_uniforms(&self, queue: &wgpu::Queue) {
        repeat_calls! { run [method queue => write_buffer];
            (&self.uniforms_buffer, 0, bytemuck::bytes_of(&self.uniforms)),
            (&self.compose_uniforms_buffer, 0, bytemuck::bytes_of(&self.compose_uniforms)),
        };
    }

    pub fn get_stats(&self) -> DualSourceOITStats {
        self.frame_stats
    }
}
