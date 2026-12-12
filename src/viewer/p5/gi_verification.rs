// src/viewer/p5/gi_verification.rs
// P5.4 GI verification methods
// Split from gi.rs as part of the viewer refactoring

use serde_json::json;

use super::super::{image_analysis::read_texture_rgba16_to_rgb_f32, Viewer};

impl Viewer {
    pub(crate) fn compute_p54_gi_verification(&mut self) -> anyhow::Result<()> {
        let original = self.gi_capture_state()?;
        let dims = (self.config.width.max(1), self.config.height.max(1));

        let read_hdr = |viewer: &Self, texture: &wgpu::Texture| {
            read_texture_rgba16_to_rgb_f32(&viewer.device, &viewer.queue, texture, dims)
        };

        // Baseline: all GI effects disabled
        self.render_gi_capture_stage(&[])?;
        let baseline_hdr = read_hdr(self, &self.gi_targets.gi_output.texture)?;
        let baseline_diffuse = read_hdr(self, &self.gi_targets.gi_diffuse.texture)?;
        let baseline_spec = read_hdr(self, &self.gi_targets.gi_specular.texture)?;

        let [ao_hdr, ao_ssgi_hdr, ao_ssgi_ssr_hdr] =
            self.capture_gi_progression(|viewer| read_hdr(viewer, &viewer.gi_targets.gi_output.texture))?;

        // Restore original GI state
        self.restore_gi_capture(original)?;

        // Compute and write verification metrics
        self.compute_gi_verification_metrics(
            &baseline_hdr,
            &baseline_diffuse,
            &baseline_spec,
            &ao_hdr,
            &ao_ssgi_hdr,
            &ao_ssgi_ssr_hdr,
            dims,
        )
    }

    fn compute_gi_verification_metrics(
        &mut self,
        baseline_hdr: &[[f32; 3]],
        baseline_diffuse: &[[f32; 3]],
        baseline_spec: &[[f32; 3]],
        ao_hdr: &[[f32; 3]],
        ao_ssgi_hdr: &[[f32; 3]],
        ao_ssgi_ssr_hdr: &[[f32; 3]],
        dims: (u32, u32),
    ) -> anyhow::Result<()> {
        let count = (dims.0 as usize) * (dims.1 as usize);

        // Energy check in HDR
        let mut max_luminance_ratio = 0.0f32;
        let mut luminance_violations = 0u64;
        let mut luminance_samples = 0u64;
        let eps_base = 1e-6f32;

        for i in 0..count {
            let [br, bg, bb] = baseline_hdr[i];
            let [gr, gg, gb] = ao_ssgi_ssr_hdr[i];
            let yb = 0.2126 * br + 0.7152 * bg + 0.0722 * bb;
            let ya = 0.2126 * gr + 0.7152 * gg + 0.0722 * gb;
            if yb > eps_base {
                let ratio = ya / yb.max(eps_base);
                if ratio.is_finite() {
                    luminance_samples += 1;
                    apply_if!(ratio > max_luminance_ratio => max_luminance_ratio = ratio);
                    apply_if!(ratio > 1.05 + 1e-4 => luminance_violations += 1)
                }
            }
        }

        let violation_fraction = if luminance_samples > 0 {
            luminance_violations as f32 / luminance_samples as f32
        } else {
            0.0
        };

        // Component isolation metrics in HDR
        let mut max_diffuse_delta_ao = 0.0f32;
        let mut max_diffuse_delta_ssgi = 0.0f32;
        let mut max_spec_delta_ssr = 0.0f32;
        let mut max_unintended_diffuse_delta_ssr = 0.0f32;
        let mut max_unintended_spec_delta_ao = 0.0f32;
        let mut max_unintended_spec_delta_ssgi = 0.0f32;

        for i in 0..count {
            let diffuse = baseline_diffuse[i];
            let specular = baseline_spec[i];
            let ao = ao_hdr[i];
            let ssgi = ao_ssgi_hdr[i];
            let ssr = ao_ssgi_ssr_hdr[i];

            // Isolate each pass against the diffuse and specular components of its input.
            for c in 0..3 {
                let diffuse_ao = ao[c] - specular[c];
                let specular_ao = ao[c] - diffuse_ao;
                let diffuse_ssgi = ssgi[c] - specular[c];
                let specular_ssgi = ssgi[c] - diffuse_ssgi;
                let specular_ssr = ssr[c] - diffuse_ssgi;
                let diffuse_ssr = ssr[c] - specular_ssr;

                max_diffuse_delta_ao = max_diffuse_delta_ao.max((diffuse_ao - diffuse[c]).abs());
                max_unintended_spec_delta_ao =
                    max_unintended_spec_delta_ao.max((specular_ao - specular[c]).abs());
                max_diffuse_delta_ssgi =
                    max_diffuse_delta_ssgi.max((diffuse_ssgi - diffuse_ao).abs());
                max_unintended_spec_delta_ssgi =
                    max_unintended_spec_delta_ssgi.max((specular_ssgi - specular_ao).abs());
                max_spec_delta_ssr = max_spec_delta_ssr.max((specular_ssr - specular[c]).abs());
                max_unintended_diffuse_delta_ssr =
                    max_unintended_diffuse_delta_ssr.max((diffuse_ssr - diffuse_ssgi).abs());
            }
        }

        let max_unintended_component_delta = max_unintended_diffuse_delta_ssr
            .max(max_unintended_spec_delta_ao.max(max_unintended_spec_delta_ssgi));
        let tolerance = 1.0f32 / 255.0f32;

        self.write_p5_meta(|meta| {
            meta.insert("gi_verification".to_string(), json!({
                "luminance": { "max_ratio": max_luminance_ratio, "violation_count": luminance_violations, "violation_fraction": violation_fraction },
                "component_isolation": {
                    "ao": { "max_diffuse_delta": max_diffuse_delta_ao, "max_unintended_spec_delta": max_unintended_spec_delta_ao },
                    "ssgi": { "max_diffuse_delta": max_diffuse_delta_ssgi, "max_unintended_spec_delta": max_unintended_spec_delta_ssgi },
                    "ssr": { "max_spec_delta": max_spec_delta_ssr, "max_unintended_diffuse_delta": max_unintended_diffuse_delta_ssr },
                },
                "max_unintended_component_delta": max_unintended_component_delta,
                "tolerance_1_over_255": tolerance,
            }));
        })?;
        Ok(())
    }
}
