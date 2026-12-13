use super::*;

impl WaterSurfaceRenderer {
    pub(super) fn update_uniforms(&mut self) {
        let enabled = flag_value!(float self.enabled && self.params.mode != WaterSurfaceMode::Disabled);
        let foam = select_value!(self.params.foam_enabled => self.params.foam_intensity; otherwise 0.0);
        let mut next = WaterSurfaceUniforms::from_params(&self.params, enabled, foam);

        // These slots belong to the camera, animation and debug controls.
        next.view_proj = self.uniforms.view_proj;
        next.wave_params[3] = self.uniforms.wave_params[3];
        next.foam_params[3] = self.uniforms.foam_params[3];
        next.debug_params = self.uniforms.debug_params;
        self.uniforms = next;
        self.uniforms.debug_params[0] = self.params.debug_mode as f32;
    }

    pub fn upload_uniforms(&self, queue: &Queue) {
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&self.uniforms));
    }

    pub fn get_params(&self) -> (f32, f32, f32, f32) {
        field_values!(tuple self.params; height, alpha, hue_shift, tint_strength)
    }

    pub fn create_ocean_water() -> WaterSurfaceParams {
        WaterSurfaceParams {
            mode: WaterSurfaceMode::Animated,
            base_color: Vec3::new(0.05, 0.2, 0.4),
            tint_color: Vec3::new(0.0, 0.5, 0.8),
            tint_strength: 0.3,
            wave_amplitude: 0.3,
            wave_frequency: 1.5,
            wave_speed: 1.2,
            reflection_strength: 1.0,
            alpha: 0.8,
            ..Default::default()
        }
    }

    pub fn create_lake_water() -> WaterSurfaceParams {
        WaterSurfaceParams {
            mode: WaterSurfaceMode::Reflective,
            base_color: Vec3::new(0.1, 0.3, 0.5),
            tint_color: Vec3::new(0.2, 0.6, 0.4),
            tint_strength: 0.2,
            wave_amplitude: 0.05,
            wave_frequency: 3.0,
            wave_speed: 0.5,
            reflection_strength: 0.6,
            alpha: 0.7,
            ..Default::default()
        }
    }

    pub fn create_river_water() -> WaterSurfaceParams {
        WaterSurfaceParams {
            mode: WaterSurfaceMode::Animated,
            base_color: Vec3::new(0.2, 0.4, 0.3),
            tint_color: Vec3::new(0.3, 0.5, 0.3),
            tint_strength: 0.4,
            wave_amplitude: 0.02,
            wave_frequency: 8.0,
            wave_speed: 2.0,
            flow_direction: Vec2::new(1.0, 0.0),
            reflection_strength: 0.3,
            alpha: 0.6,
            ..Default::default()
        }
    }
}
