use crate::core::gpu_types::RenderPassExt as _;
use crate::core::resource_tracker::{tracked_sampled_texel, tracked_texture_2d, TrackedTexture};
use crate::core::screen_space_effects::{CameraParams, ScreenSpaceEffectsManager};
use crate::viewer::Viewer;

use super::mat4_to_array;

impl Viewer {
    pub(super) fn render_geometry_pass(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        gi: &mut ScreenSpaceEffectsManager,
        zv: &wgpu::TextureView,
    ) {
        // Skip geometry pass when no geometry is loaded (e.g. terrain-only mode)
        return_if!(self.geom_vb.is_none());
        let cam_buf = self.geometry.geom_camera_buffer.as_ref().unwrap();
        let frame = self.current_frame_camera();
        let proj_base = frame.projection(self.config.width, self.config.height);

        let proj = if self.taa_jitter.enabled {
            crate::core::jitter::apply_jitter(
                proj_base,
                self.taa_jitter.offset.0,
                self.taa_jitter.offset.1,
                self.config.width,
                self.config.height,
            )
        } else {
            proj_base
        };

        let view_mat = frame.view();
        let model_view = view_mat * self.anchored_object_model(frame);
        self.log_snapshot_geometry_transform();

        let cam_pack = [mat4_to_array(model_view), mat4_to_array(proj)];
        self.queue
            .write_buffer(cam_buf, 0, bytemuck::cast_slice(&cam_pack));

        let inv_proj = proj.inverse();
        let eye = frame.render_eye();
        let inv_model_view = model_view.inverse();
        let view_proj = proj * model_view;
        let cam = CameraParams {
            view_matrix: mat4_to_array(model_view),
            inv_view_matrix: mat4_to_array(inv_model_view),
            proj_matrix: mat4_to_array(proj),
            inv_proj_matrix: mat4_to_array(inv_proj),
            prev_view_proj_matrix: mat4_to_array(self.prev_view_proj),
            camera_pos: [eye.x, eye.y, eye.z],
            frame_index: self.frame_count as u32,
            jitter_offset: self.taa_jitter.offset_array(),
            _pad_jitter: [0.0, 0.0],
        };
        gi.update_camera(&self.queue, &cam);
        self.prev_view_proj = view_proj;
        self.taa_jitter.advance();

        self.ensure_geometry_bind_group_fallback();
        self.encode_geometry_gbuffer(encoder, gi, zv, "viewer.geom");
    }

    pub(in crate::viewer) fn encode_geometry_gbuffer(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        gi: &ScreenSpaceEffectsManager,
        zv: &wgpu::TextureView,
        label: &str,
    ) {
        use crate::core::gpu_types::{color_attachment, depth_attachment};
        let pipe = self.geometry.geom_pipeline.as_ref().unwrap();
        let vb = self.geom_vb.as_ref().unwrap();
        let bg_ref = self.geometry.geom_bind_group.as_ref().unwrap();
        let mut pass = encoder.render_pass(
            label,
            &[
                Some(color_attachment(
                    &gi.gbuffer().normal_view,
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                )),
                Some(color_attachment(
                    &gi.gbuffer().material_view,
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                )),
                Some(color_attachment(
                    &gi.gbuffer().depth_view,
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                )),
            ],
            Some(depth_attachment(zv, wgpu::LoadOp::Clear(1.0))),
        );
        self.draw_bound_geometry(&mut pass, pipe, vb, bg_ref);
    }

    fn draw_bound_geometry<'pass>(
        &'pass self,
        pass: &mut wgpu::RenderPass<'pass>,
        pipe: &'pass wgpu::RenderPipeline,
        vb: &'pass wgpu::Buffer,
        bg: &'pass wgpu::BindGroup,
    ) {
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.set_vertex_buffer(0, vb.slice(..));
        if let Some(ib) = self.geom_ib.as_ref() {
            pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.geom_index_count, 0, 0..1);
        } else {
            pass.draw(0..self.geom_index_count, 0..1);
        }
    }

    fn log_snapshot_geometry_transform(&self) {
        if self.snapshot_request.is_some() {
            let t = self.object_translation;
            let s = self.object_scale;
            let msg = format!(
                "[D1-GEOM] frame={} transform_identity={} index_count={} trans=[{:.3},{:.3},{:.3}] scale=[{:.3},{:.3},{:.3}]\n",
                self.frame_count,
                self.object_transform_is_identity(),
                self.geom_index_count,
                t.x,
                t.y,
                t.z,
                s.x,
                s.y,
                s.z
            );
            let _ = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open("examples/out/d1_debug.log")
                .and_then(|mut f| {
                    use std::io::Write;
                    f.write_all(msg.as_bytes())
                });
        }
    }

    pub(in crate::viewer::render::main_loop) fn ensure_geometry_bind_group_fallback(&mut self) {
        if let Err(e) = self.prepare_geometry_fallback_albedo(
            "viewer.geom.albedo.fallback2",
            "viewer.gbuf.geom.bg.autogen",
        ) {
            eprintln!("[viewer] failed to allocate fallback albedo texture: {e}");
            crate::core::degradation::record_degradation(
                "allocation_fallback",
                "viewer.geometry_albedo",
                "geometry bind group missing fallback albedo; geometry pass skipped this frame",
            );
        }
    }

    pub(in crate::viewer) fn prepare_geometry_fallback_albedo(
        &mut self,
        texture_label: &str,
        group_label: &str,
    ) -> crate::core::error::RenderResult<()> {
        use crate::core::gpu_types::binding;
        return_if!(self.geometry.geom_bind_group.is_some() => Ok(()));
        let cam_buf = self.geometry.geom_camera_buffer.as_ref().unwrap();
        let sampler = self.geometry.albedo_sampler.get_or_insert_with(|| {
            self.device
                .create_sampler(&wgpu::SamplerDescriptor::default())
        });
        let white_tex = tracked_sampled_texel(
            &self.device,
            &self.queue,
            texture_label,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            &[255; 4],
        )?;
        let view = white_tex.create_view(&wgpu::TextureViewDescriptor::default());
        self.geometry.albedo_texture = Some(white_tex);
        let layout = self.geometry.geom_bind_group_layout.as_ref().unwrap();
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(group_label),
            layout,
            entries: &binding::buffer_texture_sampler(&cam_buf, &view, sampler),
        });
        self.geometry.albedo_view = Some(view);
        self.geometry.geom_bind_group = Some(bg);
        Ok(())
    }

    pub(in crate::viewer::render::main_loop) fn render_object_overlay(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        depth_load: wgpu::LoadOp<f32>,
        width: u32,
        height: u32,
    ) {
        use crate::core::gpu_types::{color_attachment, depth_attachment};
        return_if! {
            self.geom_vb.is_none() || self.object_transform_is_identity(),
            self.geometry.geom_bind_group.is_none(),
        }
        let_or! {
            Some(cam_buf) = self.geometry.geom_camera_buffer.as_ref() => return,
            Some(pipe) = self.geometry.object_overlay_pipeline.as_ref() => return,
            Some(vb) = self.geom_vb.as_ref() => return,
            Some(bg_ref) = self.geometry.geom_bind_group.as_ref() => return,
        }

        let frame = self.current_frame_camera();
        let model_view = frame.view() * self.anchored_object_model(frame);
        let proj = frame.projection(width, height);
        let cam_pack = [mat4_to_array(model_view), mat4_to_array(proj)];
        self.queue
            .write_buffer(cam_buf, 0, bytemuck::cast_slice(&cam_pack));

        let mut pass = encoder.render_pass(
            "viewer.object_overlay",
            &[Some(color_attachment(target, wgpu::LoadOp::Load))],
            Some(depth_attachment(depth, depth_load)),
        );
        self.draw_bound_geometry(&mut pass, pipe, vb, bg_ref);
    }

    pub(in crate::viewer::render::main_loop) fn create_object_overlay_depth(
        &self,
        width: u32,
        height: u32,
    ) -> Option<TrackedTexture> {
        match tracked_texture_2d(
            &self.device,
            "viewer.object_overlay.snapshot_depth",
            width,
            height,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        ) {
            Ok(texture) => Some(texture),
            Err(err) => {
                eprintln!("[viewer] failed to allocate object overlay snapshot depth: {err}");
                None
            }
        }
    }
}
