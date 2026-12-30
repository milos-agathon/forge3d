use crate::core::error::OrError as _;
use super::{ScreenRenderFlags, TerrainRenderState};
use crate::viewer::terrain::ViewerTerrainScene;

impl ViewerTerrainScene {
    fn execute_canonical_screen_media(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        width: u32,
        height: u32,
        state: &TerrainRenderState,
    ) -> anyhow::Result<()> {
        let medium = self.canonical_media.clone()
            .or_failure("canonical media attachment disappeared")?;
        let mut pass = self.take_viewer_media_pass((width, height), medium)?;
        let input_view = self
            .post_process
            .as_mut()
            .and_then(|post| post.intermediate_view.take())
            .or_failure("canonical media input target is unavailable")?;
        let result = (|| {
            let output =
                self.encode_viewer_media(&mut pass, encoder, state, None, &input_view)?;
            let lens = &self.pbr_config.lens_effects;
            self.post_process.as_mut()
                .or_failure("canonical media post-process pass is unavailable")?
                .apply_from_linear_hdr(
                    encoder,
                    &self.queue,
                    &output,
                    view,
                    (width, height),
                    lens,
                );
            self.canonical_media_diagnostics = Some(pass.diagnostics(self.adapter.as_ref()));
            Ok(())
        })();
        self.canonical_media_pass = Some(pass);
        self.post_process.as_mut().or_failure("canonical media post-process pass is unavailable")?
            .intermediate_view = Some(input_view);
        result
    }

    pub(super) fn apply_screen_effects(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        width: u32,
        height: u32,
        flags: &ScreenRenderFlags,
        state: &TerrainRenderState,
    ) -> anyhow::Result<()> {
        return_if!(flags.needs_canonical_media =>
            self.execute_canonical_screen_media(encoder, view, width, height, state));
        if flags.needs_volumetrics {
            if let Some(ref mut vol_pass) = self.volumetrics_pass {
                let terrain = self.terrain.as_ref().unwrap();
                let depth_view = self.depth_view.as_ref().unwrap();
                let taa_input = self
                    .taa_renderer
                    .as_ref()
                    .filter(|_| flags.needs_taa)
                    .map(crate::core::taa::TaaRenderer::history_view);
                let post_input = self
                    .post_process
                    .as_ref()
                    .and_then(|pp| pp.intermediate_view.as_ref());
                let color_input = taa_input.or(post_input).unwrap();
                let vol_output = select_value!(flags.needs_dof || flags.needs_post_process =>
                    self.dof_pass.as_ref().unwrap().input_view.as_ref().unwrap(); otherwise view);

                if let Err(e) = vol_pass.apply(
                    encoder,
                    &self.queue,
                    color_input,
                    depth_view,
                    vol_output,
                    state.view_proj.inverse().to_cols_array_2d(),
                    terrain,
                    state,
                    &self.pbr_config.volumetrics,
                ) {
                    eprintln!("[terrain] volumetrics apply failed: {e}");
                }
            }
        }

        if flags.needs_dof {
            let dof_output = if flags.needs_post_process {
                self.post_process
                    .as_ref()
                    .unwrap()
                    .intermediate_view
                    .as_ref()
                    .unwrap()
            } else {
                view
            };

            if let Some(ref mut dof) = self.dof_pass {
                let depth_view = self.depth_view.as_ref().unwrap();
                let taa_input = self
                    .taa_renderer
                    .as_ref()
                    .filter(|_| flags.needs_taa && !flags.needs_volumetrics)
                    .map(crate::core::taa::TaaRenderer::history_view);
                let result = if let Some(input_view) = taa_input {
                    dof.apply(
                        encoder,
                        &self.queue,
                        input_view,
                        depth_view,
                        dof_output,
                        width,
                        height,
                        self.surface_format,
                        &self.pbr_config.dof,
                        state.near,
                        state.far,
                    )
                } else {
                    dof.apply_from_input(
                        encoder,
                        &self.queue,
                        depth_view,
                        dof_output,
                        width,
                        height,
                        self.surface_format,
                        &self.pbr_config.dof,
                        state.near,
                        state.far,
                    )
                };
                if let Err(e) = result {
                    eprintln!("[terrain] DoF apply failed: {e}");
                }
            }
        }

        if flags.needs_post_process
            || (flags.needs_taa && !flags.needs_volumetrics && !flags.needs_dof)
        {
            let external_input = select_value! {
                !flags.needs_dof && flags.needs_volumetrics => self.dof_pass
                    .as_ref()
                    .and_then(|dof| dof.input_view.as_ref()),
                flags.needs_taa && !flags.needs_dof => self.taa_renderer
                    .as_ref()
                    .map(crate::core::taa::TaaRenderer::history_view);
                otherwise None,
            };

            if let Some(ref mut pp) = self.post_process {
                let lens = &self.pbr_config.lens_effects;
                if let Some(input_view) = external_input {
                    pp.apply_from_input(
                        encoder,
                        &self.queue,
                        input_view,
                        view,
                        (width, height),
                        lens,
                    );
                } else {
                    pp.apply(
                        encoder,
                        &self.queue,
                        view,
                        (width, height),
                        lens,
                    );
                }
            }
        }
        Ok(())
    }
}
