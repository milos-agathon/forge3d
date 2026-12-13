use crate::core::gpu_types::RenderPassExt as _;
use wgpu::CommandEncoder;
impl Scene {
    pub(super) fn render_clouds(&mut self, encoder: &mut CommandEncoder) -> Result<(), String> {
        use crate::core::gpu_types::color_attachment;
        return_if!(!self.clouds_enabled => Ok(()));

        let camera_pos = self.extract_camera_position();
        let view_proj = self.scene.proj * self.scene.view;
        let sun_dir = self.scene.globals.sun_dir.normalize_or_zero();
        let sun_intensity = self.scene.globals.exposure.max(0.1);
        let sky_color = glam::Vec3::new(0.58, 0.72, 0.92);

        let_or!(Some(ref mut renderer) = self.cloud_renderer => return Ok(()));

        let g = self.gpu_generation.checked_lease().map_err(|e| e.to_string())?;
        renderer.prepare_frame(&g.device, &g.queue)?;
        renderer.set_camera(view_proj, camera_pos);
        renderer.set_sky_params(sky_color, sun_dir, sun_intensity);
        renderer.upload_uniforms(&g.queue);

        let mut pass = encoder.color_pass(
            "scene-clouds-pass",
            &[Some(color_attachment(&self.color_view, wgpu::LoadOp::Load))],
        );
        crate::core::shader_registry::record_shader_use("cloud_shader");
        renderer.draw(&mut pass);

        Ok(())
    }
}
