// src/viewer/p5/gi_ablation.rs
// P5.4 GI stack ablation capture methods
// Split from gi.rs as part of the viewer refactoring

use anyhow::Context;
use serde_json::json;
use std::{fs, path::Path};

use crate::core::screen_space_effects::ScreenSpaceEffect as SSE;
use crate::util::image_write;

use super::super::Viewer;

const GI_CAPTURE_EFFECTS: [SSE; 3] = [SSE::SSAO, SSE::SSGI, SSE::SSR];

pub(super) struct GiCaptureState {
    effects: [bool; 3],
    weights: [f32; 3],
    ssr_enabled: bool,
}

impl Viewer {
    pub(crate) fn capture_p54_gi_stack_ablation(&mut self) -> anyhow::Result<()> {
        let out_dir = Path::new("reports/p5");
        fs::create_dir_all(out_dir)?;

        let capture_w = self.config.width.max(1);
        let capture_h = self.config.height.max(1);

        let original = self.gi_capture_state()?;

        // 1) Baseline: all GI effects off
        self.render_gi_capture_stage(&[])?;
        let baseline_bytes = self.capture_gi_output_tonemapped_rgba8()?;

        let [ao_bytes, ao_ssgi_bytes, ao_ssgi_ssr_bytes] =
            self.capture_gi_progression(Self::capture_gi_output_tonemapped_rgba8)?;

        // Assemble 4-column ablation image
        let out_w = capture_w * 4;
        let out_h = capture_h;
        let combined = super::comparison_strip(
            capture_w,
            capture_h,
            [
                &baseline_bytes,
                &ao_bytes,
                &ao_ssgi_bytes,
                &ao_ssgi_ssr_bytes,
            ],
        );

        let out_path = out_dir.join("p5_gi_stack_ablation.png");
        image_write::write_png_rgba8_small(&out_path, &combined, out_w, out_h)?;
        println!("[P5] Wrote {}", out_path.display());

        // Record GI composition parameters and timings into p5_meta.json
        self.write_gi_composition_meta()?;

        // Restore original GI state and re-render
        self.restore_gi_capture(original)?;

        self.compute_p54_gi_verification()?;
        Ok(())
    }

    fn write_gi_composition_meta(&mut self) -> anyhow::Result<()> {
        let gi = self.gi.as_ref().context("GI manager not available")?;
        let ao_enable = gi.is_enabled(SSE::SSAO);
        let ssgi_enable = gi.is_enabled(SSE::SSGI);
        let ssr_enable = gi.is_enabled(SSE::SSR) && self.ssr_params.ssr_enable;

        let (ao_kernel_ms, ao_blur_ms, ao_temporal_ms) =
            gi.ssao_timings_ms().unwrap_or((0.0, 0.0, 0.0));
        let ao_total_ms = ao_kernel_ms + ao_blur_ms + ao_temporal_ms;

        let (ssgi_trace_ms, ssgi_shade_ms, ssgi_temporal_ms, ssgi_upsample_ms) =
            gi.ssgi_timings_ms().unwrap_or((0.0, 0.0, 0.0, 0.0));
        let ssgi_total_ms = ssgi_trace_ms + ssgi_shade_ms + ssgi_temporal_ms + ssgi_upsample_ms;

        let (ssr_trace_ms, ssr_shade_ms, ssr_fallback_ms) =
            gi.ssr_timings_ms().unwrap_or((0.0, 0.0, 0.0));
        let ssr_total_ms = ssr_trace_ms + ssr_shade_ms + ssr_fallback_ms;

        let composite_ms = self
            .gi_pass
            .as_ref()
            .map(|p| p.composite_ms())
            .unwrap_or(0.0);
        let hzb_ms = gi.hzb_ms();

        let gpu_hzb_ms = self.gi_gpu_hzb_ms;
        let gpu_ssao_ms = self.gi_gpu_ssao_ms;
        let gpu_ssgi_ms = self.gi_gpu_ssgi_ms;
        let gpu_ssr_ms = self.gi_gpu_ssr_ms;
        let gpu_composite_ms = self.gi_gpu_composite_ms;

        let measured_ms = |gpu: f32, fallback| if gpu > 0.0 { gpu } else { fallback };
        let hzb_measured_ms = measured_ms(gpu_hzb_ms, hzb_ms);
        let ssao_measured_ms = measured_ms(gpu_ssao_ms, ao_total_ms);
        let ssgi_measured_ms = measured_ms(gpu_ssgi_ms, ssgi_total_ms);
        let ssr_measured_ms = measured_ms(gpu_ssr_ms, ssr_total_ms);
        let composite_measured_ms = measured_ms(gpu_composite_ms, composite_ms);

        // P5.6 performance budgets (RTX 3060 / 1080p)
        let ssao_budget_ms: f32 = 1.6;
        let ssgi_budget_ms: f32 = 2.8;
        let ssr_budget_ms: f32 = 2.2;
        let hzb_budget_ms: f32 = 0.5;
        let btc_budget_ms: f32 = 1.2;

        let budget_report = |measured: f32, budget: f32| {
            json!({
                "budget_ms": budget, "measured_ms": measured,
                "delta_ms": measured - budget, "within_budget": measured <= budget,
            })
        };
        let btc_measured_ms = ao_blur_ms + ao_temporal_ms + composite_measured_ms;

        let p56_status = if hzb_measured_ms <= hzb_budget_ms
            && ssao_measured_ms <= ssao_budget_ms
            && ssgi_measured_ms <= ssgi_budget_ms
            && ssr_measured_ms <= ssr_budget_ms
            && btc_measured_ms <= btc_budget_ms
        {
            "OK"
        } else {
            "REGRESSION"
        };

        let gpu_timing_supported = self
            .gi_timing
            .as_ref()
            .map(|t| t.is_supported())
            .unwrap_or(false);

        self.write_p5_meta(|meta| {
            meta.insert("gi_composition".to_string(), json!({
                "order": ["baseline", "ao", "ssgi", "ssr"],
                "weights": { "ao_weight": self.gi_ao_weight, "ssgi_weight": self.gi_ssgi_weight, "ssr_weight": self.gi_ssr_weight },
                "toggles": { "ao_enable": ao_enable, "ssgi_enable": ssgi_enable, "ssr_enable": ssr_enable },
                "timings_ms": { "ao": ao_total_ms, "ssgi": ssgi_total_ms, "ssr": ssr_total_ms, "composite": composite_ms, "hzb": hzb_ms },
                "gpu_ms": { "hzb": gpu_hzb_ms, "ssao": gpu_ssao_ms, "ssgi": gpu_ssgi_ms, "ssr": gpu_ssr_ms, "composite": gpu_composite_ms },
                "gpu_timing": { "supported": gpu_timing_supported },
                "perf_budgets": {
                    "hzb": budget_report(hzb_measured_ms, hzb_budget_ms),
                    "ssao": budget_report(ssao_measured_ms, ssao_budget_ms),
                    "ssgi": budget_report(ssgi_measured_ms, ssgi_budget_ms),
                    "ssr": budget_report(ssr_measured_ms, ssr_budget_ms),
                    "bilateral_temporal_composite": budget_report(btc_measured_ms, btc_budget_ms),
                },
            }));
            meta.insert("p56_status".to_string(), json!(p56_status));
        })?;
        Ok(())
    }

    pub(super) fn gi_capture_state(&self) -> anyhow::Result<GiCaptureState> {
        let gi = self.gi.as_ref().context("GI manager not available")?;
        Ok(GiCaptureState {
            effects: GI_CAPTURE_EFFECTS.map(|effect| gi.is_enabled(effect)),
            weights: [self.gi_ao_weight, self.gi_ssgi_weight, self.gi_ssr_weight],
            ssr_enabled: self.ssr_params.ssr_enable,
        })
    }

    fn set_gi_capture_effects(&mut self, enabled: [bool; 3]) -> anyhow::Result<()> {
        let gi = self.gi.as_mut().context("GI manager not available")?;
        for (effect, enabled) in GI_CAPTURE_EFFECTS.into_iter().zip(enabled) {
            apply_if!(enabled =>
                gi.enable_effect(&self.device, effect)?; otherwise gi.disable_effect(effect));
        }
        Ok(())
    }

    pub(super) fn render_gi_capture_stage(&mut self, effects: &[SSE]) -> anyhow::Result<()> {
        self.set_gi_capture_effects(GI_CAPTURE_EFFECTS.map(|effect| effects.contains(&effect)))?;
        self.ssr_params.set_enabled(effects.contains(&SSE::SSR));
        self.sync_ssr_params_to_gi();
        self.reexecute_gi(None)
    }

    pub(super) fn capture_gi_progression<T>(
        &mut self,
        capture: impl Fn(&Self) -> anyhow::Result<T>,
    ) -> anyhow::Result<[T; 3]> {
        let mut stage = |count| {
            self.render_gi_capture_stage(&GI_CAPTURE_EFFECTS[..count])?;
            capture(self)
        };
        Ok([stage(1)?, stage(2)?, stage(3)?])
    }

    pub(super) fn restore_gi_capture(&mut self, state: GiCaptureState) -> anyhow::Result<()> {
        self.set_gi_capture_effects(state.effects)?;
        [self.gi_ao_weight, self.gi_ssgi_weight, self.gi_ssr_weight] = state.weights;
        self.ssr_params.set_enabled(state.ssr_enabled);
        self.sync_ssr_params_to_gi();
        self.reexecute_gi(None)
    }
}
