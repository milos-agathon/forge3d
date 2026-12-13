use crate::core::error::OrError as _;
use super::{ScreenRenderFlags, TerrainRenderState};
use crate::viewer::terrain::{pbr_renderer::LensEffectsConfig, post_process::PostProcessPass};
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
        if flags.needs_denoise {
            let (iterations, sigma_color) = {
                let config = &self.pbr_config.denoise;
                (config.iterations, config.sigma_color)
            };

            let ViewerTerrainScene {
                denoise_pass,
                post_process,
                dof_pass,
                depth_view,
                queue,
                device,
                surface_format,
                ..
            } = self;

            if let Some(denoise) = denoise_pass.as_mut() {
                let depth_view = depth_view.as_ref().unwrap();
                exit_if!(let Err(e) = denoise.apply(encoder, depth_view, iterations, sigma_color) =>
                    eprintln!("[terrain] denoise apply failed: {e}"); return Ok(()));

                let denoise_result = denoise
                    .get_last_result_view(iterations)
                    .unwrap_or(denoise.view_a.as_ref().unwrap());

                if post_process.is_none() {
                    match PostProcessPass::new(device.clone(), *surface_format) {
                        Ok(pass) => *post_process = Some(pass),
                        Err(e) => {
                            eprintln!(
                                "[terrain] failed to initialize post-process pass for denoise: {e}"
                            );
                            return Ok(());
                        }
                    }
                }

                let post_process = post_process.as_mut().unwrap();
                let mut intermediate_view = None;
                let next_target = if flags.needs_volumetrics {
                    intermediate_view = post_process.intermediate_view.take();
                    intermediate_view.as_ref().unwrap()
                } else if flags.needs_dof {
                    dof_pass.as_ref().unwrap().input_view.as_ref().unwrap()
                } else if flags.needs_post_process {
                    intermediate_view = post_process.intermediate_view.take();
                    intermediate_view.as_ref().unwrap()
                } else {
                    view
                };

                post_process.apply_from_input(
                    encoder,
                    queue,
                    denoise_result,
                    next_target,
                    (width, height),
                    &LensEffectsConfig {
                        enabled: false,
                        distortion: 0.0,
                        chromatic_aberration: 0.0,
                        vignette_strength: 0.0,
                        vignette_radius: 0.0,
                        vignette_softness: 0.0,
                    },
                );

                apply_if!(let Some(view) = intermediate_view =>
                    post_process.intermediate_view = Some(view));
            }
        }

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
