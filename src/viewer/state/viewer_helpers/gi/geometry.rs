use crate::core::gpu_types::labeled_encoder;
use crate::viewer::Viewer;

impl Viewer {
    pub(crate) fn render_geometry_to_gbuffer_once(&mut self) -> anyhow::Result<()> {
        return_if! {
            self.geom_vb.is_none()
                || self.geometry.geom_pipeline.is_none()
                || self.gi.is_none()
                || self.geometry.z_view.is_none() => Ok(()),
        }

        let frame = self.current_frame_camera();
        let proj = frame.projection(self.config.width, self.config.height);
        let view_mat = frame.view();
        let model_view = view_mat * self.anchored_object_model(frame);
        let cam_pack = [model_view.to_cols_array_2d(), proj.to_cols_array_2d()];

        {
            let cam_buf = self.geometry.geom_camera_buffer.as_ref().unwrap();
            self.queue
                .write_buffer(cam_buf, 0, bytemuck::cast_slice(&cam_pack));
        }

        {
            if let Some(ref mut gi_mgr) = self.gi {
                let inv_proj = proj.inverse();
                let eye = frame.render_eye();
                let inv_model_view = model_view.inverse();
                let view_proj = proj * model_view;
                let cam = crate::core::screen_space_effects::CameraParams {
                    view_matrix: model_view.to_cols_array_2d(),
                    inv_view_matrix: inv_model_view.to_cols_array_2d(),
                    proj_matrix: proj.to_cols_array_2d(),
                    inv_proj_matrix: inv_proj.to_cols_array_2d(),
                    prev_view_proj_matrix: self.prev_view_proj.to_cols_array_2d(),
                    camera_pos: [eye.x, eye.y, eye.z],
                    frame_index: self.frame_count as u32,
                    jitter_offset: self.taa_jitter.offset_array(),
                    _pad_jitter: [0.0, 0.0],
                };
                gi_mgr.update_camera(&self.queue, &cam);
                self.prev_view_proj = view_proj;
            }
        }

        if self.geometry.geom_bind_group.is_none() {
            if let Err(err) = self.ensure_geom_bind_group() {
                eprintln!("[viewer] failed to build geometry bind group for P5.1: {err}");
            }
        }

        self.prepare_geometry_fallback_albedo(
            "viewer.geom.albedo.fallback.p51",
            "viewer.gbuf.geom.bg.p51",
        )?;

        let zv = self.geometry.z_view.as_ref().unwrap();
        let gi = self.gi.as_ref().unwrap();
        let mut encoder = labeled_encoder(&self.device, "p51.cornell.geom.encoder");
        self.encode_geometry_gbuffer(&mut encoder, gi, zv, "viewer.geom.p51");
        self.queue.submit(std::iter::once(encoder.finish()));

        Ok(())
    }
}
