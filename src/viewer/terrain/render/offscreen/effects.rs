use super::TerrainRenderState;
use crate::core::resource_tracker::TrackedTexture;
use crate::viewer::terrain::ViewerTerrainScene;

impl ViewerTerrainScene {
    pub(super) fn apply_snapshot_effects(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        depth_texture: &TrackedTexture,
        depth_view: &wgpu::TextureView,
        color_tex: TrackedTexture,
        color_view: wgpu::TextureView,
        state: &TerrainRenderState,
    ) -> anyhow::Result<TrackedTexture> {
        let mut out_tex = color_tex;
        let mut out_view = color_view;
        let canonical_media = self.canonical_media.is_some();
        let scene_format = self.scene_color_format_for(target_format);

        if let Some(medium) = self.canonical_media.clone() {
            apply_if!(self.post_process.is_none() => self.init_post_process());
            let mut pass = self.take_viewer_media_pass((width, height), medium)?;
            let output = self.encode_viewer_media(
                &mut pass,
                encoder,
                state,
                Some((depth_texture, depth_view)),
                &out_view,
            )?;
            self.canonical_media_diagnostics = Some(pass.diagnostics(self.adapter.as_ref()));
            self.canonical_media_pass = Some(pass);
            out_view = output;
        }
        let needs_volumetrics =
            self.canonical_media.is_none() && self.pbr_config.volumetrics.is_effectively_enabled();
        if needs_volumetrics {
            apply_if!(self.volumetrics_pass.is_none() => self.init_volumetrics_pass());

            let vol_target = super::super::report_snapshot_target(
                self.create_snapshot_target(
                    "terrain_viewer.snapshot_vol_output",
                    target_format,
                    width,
                    height,
                ),
                "volumetrics target",
                "viewer.volumetrics",
                "volumetric lighting skipped; snapshot rendered without volumetrics",
            )
            .ok();
            if let (Some((vol_output_tex, vol_output_view)), Some(ref mut vol_pass)) =
                (vol_target, self.volumetrics_pass.as_mut())
            {
                let terrain = self.terrain.as_ref().unwrap();

                if let Err(e) = vol_pass.apply(
                    encoder,
                    &self.queue,
                    &out_view,
                    depth_view,
                    &vol_output_view,
                    state.view_proj.inverse().to_cols_array_2d(),
                    terrain,
                    state,
                    &self.pbr_config.volumetrics,
                ) {
                    eprintln!("[terrain] volumetrics apply failed: {e}");
                }

                out_tex = vol_output_tex;
                out_view = vol_output_view;
            }
        }

        let needs_dof = self.pbr_config.dof.enabled;
        if needs_dof {
            apply_if!(self.dof_pass.is_none() => self.init_dof_pass());

            let dof_target = super::super::report_snapshot_target(
                self.create_snapshot_target(
                    "terrain_viewer.snapshot_dof_output",
                    scene_format,
                    width,
                    height,
                ),
                "DoF target",
                "viewer.dof",
                "depth-of-field skipped; snapshot rendered fully in focus",
            )
            .ok();
            if let (Some((dof_output_tex, dof_output_view)), Some(ref mut dof)) =
                (dof_target, self.dof_pass.as_mut())
            {
                let _ = dof.get_input_view(width, height, scene_format);

                if let Err(e) = dof.apply(
                    encoder,
                    &self.queue,
                    &out_view,
                    depth_view,
                    &dof_output_view,
                    width,
                    height,
                    scene_format,
                    &self.pbr_config.dof,
                    state.near,
                    state.far,
                ) {
                    eprintln!("[terrain] DoF apply failed: {e}");
                }

                out_tex = dof_output_tex;
                out_view = dof_output_view;
            }
        }

        let needs_post_process = self.pbr_config.lens_effects.is_effectively_enabled();
        if canonical_media {
            let (output_tex, output_view) = self.create_snapshot_target(
                "terrain_viewer.snapshot_nephele_resolve",
                target_format,
                width,
                height,
            )?;
            let lens = &self.pbr_config.lens_effects;
            self.post_process
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("canonical media post-process pass is unavailable"))?
                .apply_from_linear_hdr(
                    encoder,
                    &self.queue,
                    &out_view,
                    &output_view,
                    (width, height),
                    lens,
                );
            return Ok(output_tex);
        }
        if needs_post_process {
            apply_if!(self.post_process.is_none() => self.init_post_process());

            let lens_target = super::super::report_snapshot_target(
                self.create_snapshot_target(
                    "terrain_viewer.snapshot_lens_output",
                    target_format,
                    width,
                    height,
                ),
                "lens target",
                "viewer.lens",
                "lens post-process skipped; snapshot missing distortion/vignette",
            )
            .ok();
            if let (Some((lens_output_tex, lens_output_view)), Some(ref mut pp)) =
                (lens_target, self.post_process.as_mut())
            {
                let lens = &self.pbr_config.lens_effects;

                pp.apply_from_input(
                    encoder,
                    &self.queue,
                    &out_view,
                    &lens_output_view,
                    (width, height),
                    lens,
                );
                return Ok(lens_output_tex);
            }
        }

        Ok(out_tex)
    }
}
