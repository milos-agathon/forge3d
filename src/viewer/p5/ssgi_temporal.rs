// src/viewer/p5/ssgi_temporal.rs
// P5.2 SSGI temporal comparison capture methods
// Split from core.rs as part of the viewer refactoring

use anyhow::Context;
use serde_json::json;
use std::{fs, path::Path};

use crate::core::screen_space_effects::ScreenSpaceEffect as SSE;

use super::super::{image_analysis::{compute_ssim, rgba16_to_luma}, Viewer};
use super::super::viewer_constants::{P52_MAX_MEGAPIXELS, P5_SSGI_DIFFUSE_SCALE};

impl Viewer {
    pub(crate) fn capture_p52_ssgi_temporal(&mut self) -> anyhow::Result<()> {
        let out_dir = Path::new("reports/p5");
        fs::create_dir_all(out_dir)?;

        let state = self.setup_p51_cornell_scene()?;
        self.render_geometry_to_gbuffer_once()?;

        let (w, h) = (self.config.width.max(1), self.config.height.max(1));

        let was_enabled = {
            let gi = self.gi.as_ref().context("GI manager not available")?;
            gi.is_enabled(SSE::SSGI)
        };
        if !was_enabled {
            let gi = self.gi.as_mut().context("GI manager not available")?;
            gi.enable_effect(&self.device, SSE::SSGI)?;
        }

        let original_settings = {
            let gi = self.gi.as_ref().context("GI manager not available")?;
            gi.ssgi_settings().context("SSGI settings unavailable")?
        };

        {
            let gi = self.gi.as_mut().context("GI manager not available")?;
            gi.set_ssgi_composite_intensity(&self.queue, P5_SSGI_DIFFUSE_SCALE);
        }

        {
            let gi = self.gi.as_mut().context("GI manager not available")?;
            gi.update_ssgi_settings(&self.queue, |s| {
                s.temporal_alpha = 0.0;
            });
            gi.ssgi_reset_history();
        }
        self.reexecute_gi(None)?;
        let single_bytes = self.capture_material_rgba8()?;

        {
            let gi = self.gi.as_mut().context("GI manager not available")?;
            gi.update_ssgi_settings(&self.queue, |s| {
                *s = original_settings;
            });
            gi.ssgi_reset_history();
        }

        let mut frame8_luma = Vec::new();
        let mut frame9_luma = Vec::new();

        for frame in 0..16 {
            self.reexecute_gi(None)?;
            if frame == 7 || frame == 8 {
                let (bytes, _) = self.read_ssgi_filtered_bytes()?;
                let luma = rgba16_to_luma(&bytes);
                apply_if!(frame == 7 => frame8_luma = luma; otherwise frame9_luma = luma);
            }
        }

        let accum_bytes = self.capture_material_rgba8()?;

        // Combine side-by-side
        let out_w = w * 2;
        let out_h = h;
        let combined = super::comparison_strip(w, h, [&single_bytes, &accum_bytes]);

        super::write_comparison(
            out_dir,
            "p5_ssgi_temporal_compare.png",
            "[P5.2] downscaled SSGI temporal capture",
            &combined,
            (out_w, out_h),
            P52_MAX_MEGAPIXELS,
        )?;

        let ssim = if !frame8_luma.is_empty() && frame8_luma.len() == frame9_luma.len() {
            compute_ssim(&frame8_luma, &frame9_luma)
        } else {
            1.0
        };

        self.write_p5_meta(|meta| {
            let entry = meta.entry("ssgi_temporal".to_string()).or_insert(json!({}));
            if let Some(obj) = entry.as_object_mut() {
                obj.insert("ssim_frame8_9".to_string(), json!(ssim));
                obj.insert("accumulation_frames".to_string(), json!(16));
            }
        })?;

        // Restore settings
        {
            let gi = self.gi.as_mut().context("GI manager not available")?;
            gi.update_ssgi_settings(&self.queue, |s| {
                *s = original_settings;
            });
            gi.ssgi_reset_history();
            gi.set_ssgi_composite_intensity(&self.queue, 1.0);
        }
        if !was_enabled {
            apply_if!(let Some(ref mut gi) = self.gi => gi.disable_effect(SSE::SSGI))
        }

        self.restore_p51_cornell_scene(state);
        Ok(())
    }
}
