use crate::core::gpu_types::{DeviceSetup as _, labeled_encoder, dispatch_single_group};
use crate::core::screen_space_effects::ScreenSpaceEffect as SSE;
use crate::passes::{gi::{GiCompositeParams, GiPass}, ssr::SsrStats};
use crate::viewer::Viewer;
use anyhow::{anyhow, Context};

impl Viewer {
    pub(crate) fn reexecute_gi(&mut self, ssr_stats: Option<&mut SsrStats>) -> anyhow::Result<()> {
        use crate::core::gpu_types::{descriptor, binding};
        let depth_view = self.geometry.z_view.as_ref().context("Depth view unavailable")?;
        if let Some(ref mut gi) = self.gi {
            let mut enc = labeled_encoder(&self.device, "p5.gi.reexec");
            gi.advance_frame(&self.queue);

            let mut timing_opt = self.gi_timing.as_mut().filter(|t| t.is_supported());

            if let Some(timer) = timing_opt.as_deref_mut() {
                let scope_id = timer.begin_scope(&mut enc, "p5.hzb");
                gi.build_hzb(&self.device, &mut enc, depth_view, false);
                timer.end_scope(&mut enc, scope_id);
            } else {
                gi.build_hzb(&self.device, &mut enc, depth_view, false);
            }

            gi.execute(&self.device, &mut enc, ssr_stats, timing_opt.as_deref_mut())?;

            let env_view = self
                .ibl_env_view
                .as_ref()
                .context("IBL env view unavailable")?;
            let env_samp = self
                .ibl_sampler
                .as_ref()
                .context("IBL sampler unavailable")?;

            let lit_bg = self.device.bind_group("viewer.lit.bg.gi_baseline", &self.lit.layout, &[
                binding::texture(0, &gi.gbuffer().normal_view),
                binding::texture(1, &gi.gbuffer().material_view),
                binding::texture(2, &gi.gbuffer().depth_view),
                binding::texture(3, &self.lit.output.view),
                binding::texture(4, env_view),
                binding::sampler(5, env_samp),
                binding::resource(6, self.lit.uniform.as_entire_binding()),
            ]);

            let gx = (self.config.width + 7) / 8;
            let gy = (self.config.height + 7) / 8;

            let baseline_bg = binding::group!(
                self.device, "viewer.gi.baseline.bg", &self.gi_targets.gi_baseline_bgl;
                texture 0 => &self.lit.output.view, texture 1 => &self.gi_targets.gi_baseline.view,
            );

            {
                let mut cpass =
                    enc.begin_compute_pass(&descriptor::compute_pass("viewer.lit.baseline"));
                dispatch_single_group(&mut cpass, &self.lit.pipeline, &lit_bg, [gx, gy, 1]);
            }

            {
                let mut cpass =
                    enc.begin_compute_pass(&descriptor::compute_pass("viewer.gi.baseline.copy"));
                cpass.set_pipeline(&self.gi_targets.gi_baseline_pipeline);
                cpass.set_bind_group(0, &baseline_bg, &[]);
                cpass.dispatch_workgroups(gx, gy, 1);
            }

            let split_bg = binding::group!(
                self.device, "viewer.gi.baseline.split.bg", &self.gi_targets.gi_split_bgl;
                texture 0 => &self.lit.output.view,
                texture 1 => &gi.gbuffer().normal_view,
                texture 2 => &gi.gbuffer().material_view,
                texture 3 => &self.gi_targets.gi_diffuse.view,
                texture 4 => &self.gi_targets.gi_specular.view,
            );

            {
                let mut cpass =
                    enc.begin_compute_pass(&descriptor::compute_pass("viewer.gi.baseline.split"));
                dispatch_single_group(&mut cpass, &self.gi_targets.gi_split_pipeline, &split_bg, [gx, gy, 1]);
            }

            let (w, h) = (self.config.width, self.config.height);
            if self.gi_pass.is_none() {
                match GiPass::new(&self.device, w, h) {
                    Ok(pass) => {
                        self.gi_pass = Some(pass);
                    }
                    Err(e) => {
                        return Err(anyhow!("Failed to create GiPass: {}", e));
                    }
                }
            }

            if let Some(ref mut gi_pass) = self.gi_pass {
                let ao_view = gi.ao_resolved_view().unwrap_or(&gi.gbuffer().material_view);
                let ssgi_view = gi
                    .ssgi_output_for_display_view()
                    .unwrap_or(&gi.gbuffer().material_view);
                let ssr_view = gi.ssr_final_view().unwrap_or(&self.lit.output.view);

                let params = GiCompositeParams {
                    ao_enable: gi.is_enabled(SSE::SSAO),
                    ssgi_enable: gi.is_enabled(SSE::SSGI),
                    ssr_enable: gi.is_enabled(SSE::SSR) && self.ssr_params.ssr_enable,
                    ao_weight: self.gi_ao_weight,
                    ssgi_weight: self.gi_ssgi_weight,
                    ssr_weight: self.gi_ssr_weight,
                    energy_cap: 1.05,
                };

                gi_pass.update_params(&self.queue, |p| {
                    *p = params;
                });

                gi_pass.execute(
                    &self.device,
                    &mut enc,
                    &self.gi_targets.gi_baseline.view,
                    &self.gi_targets.gi_diffuse.view,
                    &self.gi_targets.gi_specular.view,
                    ao_view,
                    ssgi_view,
                    ssr_view,
                    &gi.gbuffer().normal_view,
                    &gi.gbuffer().material_view,
                    &self.gi_targets.gi_output.view,
                    timing_opt.as_deref_mut(),
                )?;

                gi_pass.execute_debug(
                    &self.device,
                    &mut enc,
                    ao_view,
                    ssgi_view,
                    ssr_view,
                    &self.gi_targets.gi_debug.view,
                )?;
            }

            apply_if!(let Some(timer) = timing_opt =>
                timer.submit(enc); otherwise self.queue.submit(std::iter::once(enc.finish())));

            if let Some(timer) = self.gi_timing.as_mut() {
                if timer.is_supported() {
                    match timer.try_get_results() {
                        Ok(results) => {
                            assign_fields!(self; value 0.0 =>
                                gi_gpu_hzb_ms, gi_gpu_ssao_ms, gi_gpu_ssgi_ms, gi_gpu_ssr_ms,
                                gi_gpu_composite_ms,
                            );
                            for r in results {
                                continue_if!(!r.timestamp_valid);
                                match r.name.as_str() {
                                    "p5.hzb" => self.gi_gpu_hzb_ms = r.gpu_time_ms,
                                    "p5.ssao" => self.gi_gpu_ssao_ms = r.gpu_time_ms,
                                    "p5.ssgi" => self.gi_gpu_ssgi_ms = r.gpu_time_ms,
                                    "p5.ssr" => self.gi_gpu_ssr_ms = r.gpu_time_ms,
                                    "p5.composite" => self.gi_gpu_composite_ms = r.gpu_time_ms,
                                    _ => {}
                                }
                            }
                        }
                        Err(e) => {
                            eprintln!("[P5.6] GPU timing readback failed: {e}");
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
