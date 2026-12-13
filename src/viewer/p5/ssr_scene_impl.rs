// src/viewer/p5/ssr_scene_impl.rs
// SSR scene helpers for the Viewer
// Extracted from mod.rs as part of the viewer refactoring

use crate::core::gpu_types::{QueueUpload as _, texture_usage, DeviceSetup as _};
use crate::core::resource_tracker::{tracked_create_buffer_from_bytes, tracked_single_level_texture};
use crate::p5::ssr::SsrScenePreset;
use crate::viewer::{event_loop::update_ipc_stats, Viewer};
use crate::viewer::viewer_ssr_scene::{build_ssr_albedo_texture, build_ssr_scene_mesh};

impl Viewer {
    pub(crate) fn upload_ssr_scene(&mut self, preset: &SsrScenePreset) -> anyhow::Result<()> {
        let mesh = build_ssr_scene_mesh(preset);
        if mesh.vertices.is_empty() || mesh.indices.is_empty() {
            anyhow::bail!("SSR scene mesh is empty");
        }

        let vertex_data = bytemuck::cast_slice(&mesh.vertices);
        repeat_calls! {
            bind [function tracked_create_buffer_from_bytes; before (&self.device) then (?)];
            vb => ("viewer.ssr.scene.vb", vertex_data, wgpu::BufferUsages::VERTEX),
            ib => (
                "viewer.ssr.scene.ib",
                bytemuck::cast_slice(&mesh.indices),
                wgpu::BufferUsages::INDEX,
            ),
        };
        self.geom_vb = Some(vb);
        self.geom_ib = Some(ib);
        self.geom_index_count = mesh.indices.len() as u32;
        self.geometry.geom_bind_group = None;

        update_ipc_stats(
            true,
            mesh.vertices.len() as u32,
            mesh.indices.len() as u32,
            true,
        );

        let tex_size = 1024u32;
        let pixels = build_ssr_albedo_texture(preset, tex_size);
        let texture = self.device.tracked_sampled_upload(
            "viewer.ssr.scene.albedo", [tex_size, tex_size], wgpu::TextureFormat::Rgba8UnormSrgb,
        )?;
        self.queue.write_image_2d(&texture, &pixels, tex_size * 4, tex_size, tex_size);
        self.geometry.albedo_view = Some(texture.default_view());
        self.geometry.albedo_texture = Some(texture);
        self.geometry.albedo_sampler.get_or_insert_with(|| {
            self.device.linear_sampler("viewer.ssr.scene.albedo.sampler", wgpu::FilterMode::Linear)
        });

        self.ensure_geom_bind_group()?;

        Ok(())
    }

    pub(crate) fn apply_ssr_scene_preset(&mut self) -> anyhow::Result<()> {
        let preset = self.ssr_scene_preset_or_default()?;
        apply_if!(self.ssr_scene_preset.is_none() => self.ssr_scene_preset = Some(preset.clone()));

        self.upload_ssr_scene(&preset)?;
        self.generate_stripe_env_map(&preset)?;
        self.ssr_scene_loaded = true;

        repeat_calls! { bind [function glam::DVec3::new; after (0.0)];
            eye => (f64::from(preset.camera_distance), f64::from(preset.camera_height)),
            target => (0.0, f64::from(preset.camera_height * 0.5)),
        };
        self.camera
            .set_look_at(&self.camera_anchor, eye, target, glam::Vec3::Y)
            .expect("SSR preset camera pose is renderable");

        Ok(())
    }

    pub(crate) fn generate_stripe_env_map(
        &mut self,
        preset: &SsrScenePreset,
    ) -> anyhow::Result<()> {
        use crate::core::gpu_types::{descriptor, extent_2d};
        let size = 256u32;
        let stripe_count = preset.stripe_count.max(1);
        let stripe_width = size / stripe_count;

        let mut pixels = vec![0u8; (size * size * 4) as usize];
        for (y, x) in crate::util::grid_indices(0..size, 0..size) {
            let stripe_idx = x / stripe_width;
            let is_bright = stripe_idx.is_multiple_of(2);
            let idx = ((y * size + x) * 4) as usize;

            let (r, g, b) = if is_bright {
                let bright = (preset.stripe_bright_intensity * 255.0) as u8;
                (bright, bright, bright)
            } else {
                let dark = (preset.stripe_dark_intensity * 255.0) as u8;
                (dark, dark, dark)
            };

            pixels[idx] = r;
            pixels[idx + 1] = g;
            pixels[idx + 2] = b;
            pixels[idx + 3] = 255;
        }

        let texture = tracked_single_level_texture(
            &self.device, "viewer.ssr.env.stripe", crate::core::texture_layout::extent_3d(size, size, 6),
            wgpu::TextureDimension::D2, wgpu::TextureFormat::Rgba8UnormSrgb, texture_usage::SAMPLED_UPLOAD,
        )?;

        for face in 0..6 {
            self.queue.write_texture(
                crate::core::gpu_types::descriptor::image_layer(&texture, 0, face),
                &pixels,
                descriptor::image_data_layout(size * 4, size),
                extent_2d(size, size),
            );
        }

        self.ssr_env_texture = Some(texture);

        if let Some(ref tex) = self.ssr_env_texture {
            apply_if!(let Some(ref mut gi) = self.gi => gi.set_ssr_env(&self.device, tex))
        }

        Ok(())
    }
}
