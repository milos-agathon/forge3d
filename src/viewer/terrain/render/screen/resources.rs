use crate::core::gpu_types::{QueueUpload as _, DeviceSetup as _};
use super::{OverlayTarget, ScreenRenderFlags};
use crate::viewer::terrain::ViewerTerrainScene;

impl ViewerTerrainScene {
    pub(super) fn prepare_screen_resources(
        &mut self,
        width: u32,
        height: u32,
    ) -> anyhow::Result<ScreenRenderFlags> {
        self.ensure_depth(width, height)?;

        let needs_canonical_media = self.canonical_media.is_some();
        let needs_categorical = self.categorical_overlay_visible();
        let scene_format = self.scene_color_format();
        let use_pbr = self.prepare_terrain_frame_pipelines(
            scene_format,
            needs_canonical_media || needs_categorical,
            OverlayTarget::Screen,
        )?;
        let needs_taa = self
            .taa_renderer
            .as_ref()
            .is_some_and(crate::core::taa::TaaRenderer::is_enabled);
        let needs_dof = self.pbr_config.dof.enabled;
        let needs_post_process = self.pbr_config.lens_effects.is_effectively_enabled();
        let needs_volumetrics =
            self.canonical_media.is_none() && self.pbr_config.volumetrics.is_effectively_enabled();
        let denoise_requested = self.pbr_config.denoise.enabled;
        let needs_denoise = false;
        let needs_dof_scratch = needs_volumetrics && needs_post_process && !needs_dof;

        if denoise_requested {
            static WARN_SCREEN_DENOISE_DISABLED: std::sync::Once = std::sync::Once::new();
            WARN_SCREEN_DENOISE_DISABLED.call_once(|| {
                eprintln!(
                    "[terrain] Screen-space denoise is currently disabled on the viewer path; skipping interactive denoise"
                );
            });
        }

        apply_if!(let Some(taa) = self.taa_renderer.as_mut() =>
            taa.resize(&self.device, width, height)?);
        apply_if! {
            needs_taa => self.ensure_taa_velocity_texture(width, height)?,

            (needs_taa || needs_post_process || needs_volumetrics || needs_canonical_media)
                && self.post_process.is_none() => self.init_post_process(),
            (needs_dof || needs_dof_scratch) && self.dof_pass.is_none() => self.init_dof_pass(),
            needs_volumetrics && self.volumetrics_pass.is_none() => self.init_volumetrics_pass(),
            needs_denoise && self.denoise_pass.is_none() => self.init_denoise_pass(),
        }

        if needs_denoise {
            if let Some(ref mut denoise) = self.denoise_pass {
                let _ = denoise.get_input_view(width, height);
            }
        }
        if needs_dof || needs_dof_scratch {
            if let Some(ref mut dof) = self.dof_pass {
                let _ = dof.get_input_view(width, height, scene_format);
            }
        }

        let has_vector_overlays_early = self
            .vector_overlay_stack
            .as_ref()
            .map(|s| s.visible_layer_count() > 0)
            .unwrap_or(false);
        if has_vector_overlays_early && self.oit_enabled {
            apply_if!(self.wboit_compose_bind_group.is_none() || self.wboit_size != (width, height) =>
                self.init_wboit(width, height));
        }

        if needs_taa || needs_post_process || needs_volumetrics || needs_canonical_media {
            if let Some(ref mut pp) = self.post_process {
                let _ = pp.get_intermediate_view(width, height, scene_format);
            }
        }

        Ok(ScreenRenderFlags {
            use_pbr,
            needs_taa,
            needs_dof,
            needs_post_process,
            needs_volumetrics,
            needs_canonical_media,
            needs_denoise,
        })
    }

    fn ensure_taa_velocity_texture(&mut self, width: u32, height: u32) -> anyhow::Result<()> {
        return_if!(self.taa_velocity_view.is_some() && self.taa_velocity_size == (width, height) =>
            Ok(()));

        let texture = self.device.tracked_sampled_upload(
            "terrain_taa.zero_velocity", [width, height], wgpu::TextureFormat::Rg16Float,
        )?;

        let bytes_per_pixel = 4u32;
        let row_bytes = width.saturating_mul(bytes_per_pixel);
        let padded_row_bytes = row_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let data = vec![0u8; padded_row_bytes as usize * height as usize];
        self.queue.write_image_2d(&texture, &data, padded_row_bytes, width, height);

        self.taa_velocity_view = Some(texture.default_view());
        self.taa_velocity_texture = Some(texture);
        self.taa_velocity_size = (width, height);
        Ok(())
    }
}
