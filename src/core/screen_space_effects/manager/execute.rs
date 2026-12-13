use super::*;

impl ScreenSpaceEffectsManager {
    /// Encode one existing effect at its fixed CONCORDIA stage, preserving the
    /// manager's enabled set even if pipeline execution fails.
    pub(crate) fn execute_effect(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        effect: ScreenSpaceEffect,
        timing: Option<&mut GpuTimingManager>,
    ) -> RenderResult<()> {
        reject_if!(!self.enabled_effects.contains(&effect) =>
            crate::core::error::RenderError::Render(format!(
                "requested GPU effect {effect:?} is unavailable"
            )));
        let enabled = std::mem::replace(&mut self.enabled_effects, vec![effect]);
        let result = self.execute(device, encoder, None, timing);
        self.enabled_effects = enabled;
        result
    }

    pub fn execute(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        ssr_stats: Option<&mut SsrStats>,
        mut timing: Option<&mut GpuTimingManager>,
    ) -> RenderResult<()> {
        let mut ssr_stats_opt = ssr_stats;
        for effect in &self.enabled_effects {
            match effect {
                ScreenSpaceEffect::SSAO => {
                    if let (Some(ssao), Some(hzb)) =
                        (self.ssao_renderer.as_mut(), self.hzb.as_ref())
                    {
                        let hzb_view = hzb.texture_view();
                        timed_effect(encoder, timing.as_deref_mut(), "p5.ssao", |encoder| {
                            ssao.execute(device, encoder, &self.gbuffer, &hzb_view)
                        })?;
                    }
                }
                ScreenSpaceEffect::SSGI => {
                    apply_if!(let Some(ref mut ssgi) = self.ssgi_renderer =>
                        timed_effect(encoder, timing.as_deref_mut(), "p5.ssgi", |encoder| {
                            if let Some(ref hzb) = self.hzb {
                                let hzb_view = hzb.texture_view();
                                ssgi.execute(device, encoder, &self.gbuffer, &hzb_view)
                            } else {
                                ssgi.execute(
                                    device,
                                    encoder,
                                    &self.gbuffer,
                                    &self.gbuffer.depth_view,
                                )
                            }
                        })?);
                }
                ScreenSpaceEffect::SSR => {
                    if self.ssr_params.ssr_enable {
                        apply_if!(let Some(ref mut ssr) = self.ssr_renderer =>
                            timed_effect(encoder, timing.as_deref_mut(), "p5.ssr", |encoder| {
                                ssr.execute(
                                    device,
                                    encoder,
                                    &self.gbuffer,
                                    ssr_stats_opt.as_deref_mut(),
                                )
                            })?);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn update_camera(&mut self, queue: &Queue, camera: &CameraParams) {
        apply_if! {
            let Some(ref mut ssao) = self.ssao_renderer => ssao.update_camera(queue, camera),
            let Some(ref mut ssgi) = self.ssgi_renderer => ssgi.update_camera(queue, camera),
        }
        apply_if!(let Some(ref mut ssr) = self.ssr_renderer => ssr.update_camera(queue, camera))
    }

    pub fn advance_frame(&mut self, queue: &Queue) {
        apply_if!(let Some(ref mut ssgi) = self.ssgi_renderer => ssgi.advance_frame(queue))
    }

    pub fn hzb_ms(&self) -> f32 {
        self.last_hzb_ms
    }

    pub fn set_gi_seed(&mut self, _device: &Device, queue: &Queue, seed: u32) -> RenderResult<()> {
        apply_if! {
            let Some(ref mut ssao) = self.ssao_renderer => ssao.set_seed(queue, seed),
            let Some(ref mut ssgi) = self.ssgi_renderer => ssgi.set_seed(queue, seed),
        }
        self.ssgi_reset_history();
        Ok(())
    }
}

fn timed_effect(
    encoder: &mut CommandEncoder,
    timing: Option<&mut GpuTimingManager>,
    label: &str,
    encode: impl FnOnce(&mut CommandEncoder) -> RenderResult<()>,
) -> RenderResult<()> {
    if let Some(timer) = timing {
        let scope = timer.begin_scope(encoder, label);
        encode(encoder)?;
        timer.end_scope(encoder, scope);
        Ok(())
    } else {
        encode(encoder)
    }
}
