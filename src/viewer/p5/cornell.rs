// src/viewer/viewer_p5_cornell.rs
// P5.1 Cornell box SSAO capture methods
// RELEVANT FILES: src/viewer/mod.rs, src/viewer/viewer_p5.rs

use crate::core::gpu_types::labeled_encoder;
use anyhow::Context;
use serde_json::json;
use std::{fs, path::Path};

use super::super::{viewer_constants::P51_MAX_MEGAPIXELS, Viewer};

impl Viewer {
    pub(crate) fn capture_p51_cornell_with_scene(&mut self) -> anyhow::Result<()> {
        let state = self.setup_p51_cornell_scene()?;
        // Render Cornell geometry into the GI GBuffer and depth, then let the
        // SSAO path rebuild its AO AOVs from this scene before capturing.
        self.render_geometry_to_gbuffer_once()?;
        let result = self.capture_p51_cornell_split();
        self.restore_p51_cornell_scene(state);
        result
    }

    pub(crate) fn capture_p51_cornell_split(&mut self) -> anyhow::Result<()> {
        let out_dir = Path::new("reports/p5");
        fs::create_dir_all(out_dir)?;
        // Ensure SSAO has up-to-date buffers for the current view before capturing ON/OFF.
        apply_if!(let Some(technique) = self.gi.as_ref().map(|gi| gi.ssao_settings().technique) =>
            self.reexecute_ssao_with(technique)?);
        let (off_bytes, on_bytes, w, h) = {
            let gi = self.gi.as_ref().context("GI manager not available")?;
            let (w, h) = gi.gbuffer().dimensions();
            let far = self.viz_depth_max_override.unwrap_or(self.view_config.zfar);
            let off_bytes = self.capture_composite_view(
                &gi.gbuffer().material_view,
                &gi.gbuffer().depth_view,
                (self.config.width, self.config.height),
                far,
                0,
            )?;
            let on_view = gi
                .material_with_ao_view()
                .unwrap_or(&gi.gbuffer().material_view);
            let on_bytes = self.capture_composite_view(
                on_view,
                &gi.gbuffer().depth_view,
                (self.config.width, self.config.height),
                far,
                0,
            )?;
            (off_bytes, on_bytes, w, h)
        };
        // Assemble side-by-side
        let out = super::comparison_strip(w, h, [&off_bytes, &on_bytes]);
        // Downscale if the composite exceeds the pixel budget
        let out_w = w * 2;
        let out_h = h;
        super::write_comparison(
            out_dir,
            "p5_ssao_cornell.png",
            "[P5.1] downscaled Cornell capture",
            &out,
            (out_w, out_h),
            P51_MAX_MEGAPIXELS,
        )?;

        // Derive specular preservation metric from OFF vs ON split
        // Use top-1% brightest pixels by luma in OFF image then compare delta with ON
        let mut off_lumas: Vec<f32> = Vec::with_capacity((w * h) as usize);
        let mut on_lumas: Vec<f32> = Vec::with_capacity((w * h) as usize);
        for (y, x) in crate::util::grid_indices(0..h as usize, 0..w as usize) {
            let i = (y * w as usize + x) * 4;
            let lo = 0.2126 * (off_bytes[i] as f32)
                + 0.7152 * (off_bytes[i + 1] as f32)
                + 0.0722 * (off_bytes[i + 2] as f32);
            let ln = 0.2126 * (on_bytes[i] as f32)
                + 0.7152 * (on_bytes[i + 1] as f32)
                + 0.0722 * (on_bytes[i + 2] as f32);
            off_lumas.push(lo / 255.0);
            on_lumas.push(ln / 255.0);
        }
        let mut idxs: Vec<usize> = (0..off_lumas.len()).collect();
        idxs.sort_by(|&a, &b| {
            off_lumas[b]
                .partial_cmp(&off_lumas[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let top_n = (off_lumas.len() as f32 * 0.01).ceil() as usize;
        let top_n = top_n.max(1).min(off_lumas.len());
        let mut sum_off = 0.0;
        let mut sum_on = 0.0;
        for k in 0..top_n {
            let i = idxs[k];
            sum_off += off_lumas[i];
            sum_on += on_lumas[i];
        }
        let mean_off = sum_off / top_n as f32;
        let mean_on = sum_on / top_n as f32;
        let spec_delta = (mean_on - mean_off).abs();
        let specular_preservation = if spec_delta <= 0.01 { "PASS" } else { "FAIL" };
        self.write_p5_meta(|meta| {
            meta.insert(
                "specular_preservation".to_string(),
                json!(format!("{specular_preservation} (delta={spec_delta:.4})")),
            );
        })?;
        Ok(())
    }

    pub(crate) fn reexecute_ssao_with(&mut self, technique: u32) -> anyhow::Result<()> {
        if let Some(ref mut gi) = self.gi {
            // Ensure SSAO is enabled so AO AOVs are allocated
            if !gi.is_enabled(crate::core::screen_space_effects::ScreenSpaceEffect::SSAO) {
                let _ = gi.enable_effect(
                    &self.device,
                    crate::core::screen_space_effects::ScreenSpaceEffect::SSAO,
                );
            }
            gi.update_ssao_settings(&self.queue, |s| {
                s.technique = technique;
            });
            // Rebuild HZB and execute
            let mut enc = labeled_encoder(&self.device, "p51.ssao.reexec");
            gi.build_hzb(&self.device, &mut enc, self.geometry.z_view.as_ref().unwrap(), false);
            let _ = gi.execute(&self.device, &mut enc, None, None);
            self.queue.submit(std::iter::once(enc.finish()));
        }
        Ok(())
    }
}
