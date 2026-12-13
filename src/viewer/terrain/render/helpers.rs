use crate::core::error::OrError as _;
use crate::core::gpu_types::{DeviceSetup as _, QueueUpload as _, RenderPassExt as _};
use crate::core::gpu_types::descriptor::{cube_view_descriptor, labeled_view_descriptor};
use super::*;
use crate::core::ibl::{IBLQuality, IBLRenderer};
use crate::core::resource_tracker::{tracked_sampled_texel, tracked_empty_uniform_buffer};
use crate::viewer::terrain::overlay::OverlayStack;
use half::f16;
use glam::Vec3;

impl ViewerTerrainScene {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_canonical_media_frame(
        &mut self,
        viewport: (u32, u32),
        camera: glam::Vec3,
        view_projection: glam::Mat4,
        near: f32,
        far: f32,
        sun_direction: glam::Vec3,
        render_origin_span: [f32; 4],
        z_scale: f32,
    ) -> anyhow::Result<()> {
        let_or!(Some(medium) = self.canonical_media.clone() => return Ok(()));
        let mut pass = self.take_viewer_media_pass(viewport, medium)?;
        let result: anyhow::Result<()> = (|| {
            pass.prepare_viewer_frame(
                self.queue.as_ref(),
                camera,
                view_projection,
                near,
                far,
                sun_direction,
            )?;
            let terrain = self.terrain.as_ref()
                .or_failure("canonical media requires loaded terrain")?;
            self.prepare_viewer_media_trace(
                &mut pass, terrain, viewport, render_origin_span, z_scale,
            )?;
            pass.prepare_surface_cloudlight(
                self.device.as_ref(), self.queue.as_ref(), [terrain.sun_intensity; 3],
            )?;
            Ok(())
        })();
        self.canonical_media_pass = Some(pass);
        result
    }

    /// Froxel clip range fitted to the attached medium's scene: the terrain box
    /// plus the medium's own bounds (unbounded media use the terrain alone).
    ///
    /// The 64 logarithmic froxel slices span `near..far`; a camera-relative
    /// range such as `1..10*radius` puts slices thousands of units deep at the
    /// terrain, collapsing thin layers like valley mist into one or two slices.
    /// Every prepare and encode call for a frame must use this same range.
    pub(in crate::viewer::terrain) fn canonical_media_clip(
        &self,
        eye: glam::Vec3,
        render_origin_span: [f32; 4],
        z_scale: f32,
    ) -> (f32, f32) {
        // Legacy viewer near plane; also the fallback when the camera is inside the box.
        const MIN_NEAR: f32 = 1.0;
        let relief = self
            .terrain
            .as_ref()
            .map_or(0.0, |terrain| terrain.height_range() * z_scale);
        let mut min = glam::Vec3::new(render_origin_span[0], 0.0, render_origin_span[1]);
        let mut max = glam::Vec3::new(
            render_origin_span[0] + render_origin_span[2],
            relief,
            render_origin_span[1] + render_origin_span[3],
        );
        let medium_bounds = self.canonical_media.as_ref().and_then(|medium| {
            match medium.density() {
                crate::media::DensityField::Homogeneous(_) => None,
                crate::media::DensityField::PerlinWorley(field) => Some(field.transform.bounds),
                crate::media::DensityField::Grid3D(field) => Some(field.transform().bounds),
            }
        });
        if let Some(bounds) = medium_bounds {
            min = min.min(glam::Vec3::from_array(bounds.min));
            max = max.max(glam::Vec3::from_array(bounds.max));
        }
        canonical_media_clip_for_box(eye, min, max, MIN_NEAR)
    }

    fn ensure_media_light_transmittance_fallback(&mut self) -> anyhow::Result<()> {
        use crate::core::gpu_types::extent_2d;
        return_if!(self.media_light_transmittance_fallback.is_some() => Ok(()));
        let texture = self.device.tracked_sampled_upload(
            "terrain_viewer.media_light_transmittance_fallback",
            (extent_2d(1, 1), wgpu::TextureDimension::D3), wgpu::TextureFormat::Rgba16Float,
        )?;
        let one = half::f16::ONE.to_bits();
        self.queue.write_image_2d(&texture, bytemuck::cast_slice(&[one, one, one, one]), 8, 1, 1);
        self.media_light_transmittance_fallback_view =
            Some(texture.default_view());
        self.media_light_transmittance_fallback = Some(texture);
        Ok(())
    }

    fn clear_terrain_ibl(&mut self) {
        assign_fields!(self; value None =>
            terrain_ibl_renderer, terrain_ibl_hdr_path, terrain_ibl_specular_view,
            terrain_ibl_irradiance_view, terrain_ibl_brdf_view,
        );
        self.terrain_ibl_specular_mip_count = 1;
    }

    fn ensure_terrain_ibl_sampler(&mut self) {
        use crate::core::gpu_types::descriptor;
        apply_if!(self.terrain_ibl_sampler.is_none() =>
            self.terrain_ibl_sampler = Some(self.device.create_sampler(&descriptor::linear_sampler(
                "terrain_viewer_pbr.ibl_sampler",
                wgpu::FilterMode::Linear,
            ))));
    }

    fn ensure_terrain_ibl_fallback_resources(&mut self) -> anyhow::Result<()> {
        self.ensure_terrain_ibl_sampler();

        if self.terrain_ibl_fallback_cube.is_none() {
            let cube = self.device.tracked_sampled_upload(
                "terrain_viewer_pbr.ibl_fallback_cube",
                (crate::core::texture_layout::extent_3d(1, 1, 6), wgpu::TextureDimension::D2),
                wgpu::TextureFormat::Rgba16Float,
            )?;
            let zero = f16::from_f32(0.0).to_bits();
            let one = f16::from_f32(1.0).to_bits();
            let mut texels = Vec::with_capacity(24);
            extend_slices!(texels, for _ in 0..6 => &[zero, zero, zero, one]);
            self.queue.write_image(
                &cube, bytemuck::cast_slice(&texels),
                8, crate::core::texture_layout::extent_3d(1, 1, 6),
            );
            self.terrain_ibl_fallback_cube_view =
                Some(cube.create_view(&cube_view_descriptor(
                    "terrain_viewer_pbr.ibl_fallback_cube_view",
                    wgpu::TextureFormat::Rgba16Float,
                    Some(1),
                )));
            self.terrain_ibl_fallback_cube = Some(cube);
        }

        if self.terrain_ibl_fallback_brdf.is_none() {
            let brdf = self.device.tracked_sampled_upload(
                "terrain_viewer_pbr.ibl_fallback_brdf", [1, 1], wgpu::TextureFormat::Rgba16Float,
            )?;
            let zero = f16::from_f32(0.0).to_bits();
            let one = f16::from_f32(1.0).to_bits();
            let texels = [zero, zero, zero, one];
            self.queue.write_image_2d(&brdf, bytemuck::cast_slice(&texels), 8, 1, 1);
            self.terrain_ibl_fallback_brdf_view =
                Some(brdf.create_view(&labeled_view_descriptor(
                    "terrain_viewer_pbr.ibl_fallback_brdf_view",
                )));
            self.terrain_ibl_fallback_brdf = Some(brdf);
        }
        Ok(())
    }

    fn load_terrain_ibl(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        let hdr_img = crate::formats::hdr::load_hdr(path)
            .map_err(|e| anyhow::anyhow!("failed to load HDR '{}': {}", path.display(), e))?;
        let quality = IBLQuality::Low;
        let mut ibl = IBLRenderer::new(&self.device, quality)?;
        ibl.set_base_resolution(quality.base_environment_size());
        ibl.load_environment_map(
            &self.device,
            &self.queue,
            &hdr_img.data,
            hdr_img.width,
            hdr_img.height,
        )
        .map_err(anyhow::Error::msg)?;
        ibl.initialize(&self.device, &self.queue)
            .map_err(anyhow::Error::msg)?;

        let (irr_tex, spec_tex, brdf_tex) = ibl.textures();
        let irr_tex = irr_tex.or_failure("missing irradiance cube map")?;
        let spec_tex = spec_tex.or_failure("missing specular cube map")?;
        let brdf_tex = brdf_tex.or_failure("missing BRDF LUT")?;
        let specular_mip_count = quality.specular_mip_levels();

        self.terrain_ibl_specular_view = Some(spec_tex.create_view(&cube_view_descriptor(
            "terrain_viewer_pbr.ibl_specular_view",
            wgpu::TextureFormat::Rgba16Float,
            Some(specular_mip_count),
        )));
        self.terrain_ibl_irradiance_view =
            Some(irr_tex.create_view(&cube_view_descriptor(
                "terrain_viewer_pbr.ibl_irradiance_view",
                wgpu::TextureFormat::Rgba16Float,
                Some(1),
            )));
        self.terrain_ibl_brdf_view = Some(brdf_tex.create_view(&labeled_view_descriptor(
            "terrain_viewer_pbr.ibl_brdf_view",
        )));
        self.terrain_ibl_specular_mip_count = specular_mip_count;
        self.terrain_ibl_hdr_path = Some(path.to_path_buf());
        self.terrain_ibl_renderer = Some(ibl);
        Ok(())
    }

    pub(super) fn ensure_terrain_ibl_resources(&mut self) -> anyhow::Result<()> {
        self.ensure_terrain_ibl_fallback_resources()?;

        let desired_path = self.pbr_config.hdr_path.clone();
        match desired_path {
            Some(path) => {
                let needs_reload = self.terrain_ibl_hdr_path.as_ref() != Some(&path)
                    || self.terrain_ibl_renderer.is_none()
                    || self.terrain_ibl_specular_view.is_none()
                    || self.terrain_ibl_irradiance_view.is_none()
                    || self.terrain_ibl_brdf_view.is_none();
                if needs_reload {
                    if let Err(err) = self.load_terrain_ibl(&path) {
                        eprintln!(
                            "[terrain_pbr] Failed to load HDRI '{}': {}",
                            path.display(),
                            err
                        );
                        self.clear_terrain_ibl();
                    } else {
                        println!("[terrain_pbr] Loaded HDRI '{}'", path.display());
                    }
                }
            }
            None => {
                apply_if!(self.terrain_ibl_renderer.is_some() || self.terrain_ibl_hdr_path.is_some() =>
                    self.clear_terrain_ibl());
            }
        }
        Ok(())
    }

    pub(super) fn encode_terrain_mesh_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        class_id_view: Option<&wgpu::TextureView>,
        use_pbr: bool,
        label: &str,
    ) {
        use crate::core::gpu_types::{color_attachment, depth_attachment};
        let terrain = self.terrain.as_ref().unwrap();
        let bg = if self.canonical_media.is_some() {
            crate::viewer::terrain::post_process::linear_hdr_for_display(terrain.background_color)
        } else {
            terrain.background_color
        };
        let color_attachments = [
            Some(color_attachment(
                color_view,
                wgpu::LoadOp::Clear(crate::core::gpu_types::descriptor::rgb(
                    bg[0] as f64, bg[1] as f64, bg[2] as f64,
                )),
            )),
            class_id_view.map(|view| {
                color_attachment(view, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT))
            }),
        ];
        let mut pass = encoder.render_pass(
            label, &color_attachments[..if class_id_view.is_some() { 2 } else { 1 }],
            Some(depth_attachment(depth_view, wgpu::LoadOp::Clear(1.0))),
        );

        self.draw_terrain_mesh(&mut pass, terrain, use_pbr, class_id_view.is_some());
    }

    pub(super) fn draw_terrain_mesh<'pass>(
        &'pass self,
        pass: &mut wgpu::RenderPass<'pass>,
        terrain: &'pass crate::viewer::terrain::scene::ViewerTerrainData,
        use_pbr: bool,
        class_id: bool,
    ) {
        if let Some(pbr_bind_group) = self.pbr_bind_group.as_ref().filter(|_| use_pbr) {
            let pipeline = if class_id {
                &self
                    .class_id_pipeline
                    .as_ref()
                    .expect("class-ID pipeline was prepared")
                    .1
            } else {
                self.pbr_pipeline.as_ref().unwrap()
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, pbr_bind_group, &[]);
        } else {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &terrain.bind_group, &[]);
        }
        pass.set_vertex_buffer(0, terrain.vertex_buffer.slice(..));
        pass.set_index_buffer(terrain.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..terrain.index_count, 0, 0..1);
    }

    pub(super) fn terrain_ibl_uniform_params(&self) -> [f32; 4] {
        let theta = self.pbr_config.hdr_rotate_deg.to_radians();
        [
            if self.terrain_ibl_specular_view.is_some()
                && self.terrain_ibl_irradiance_view.is_some()
                && self.terrain_ibl_brdf_view.is_some()
            {
                1.0
            } else {
                0.0
            },
            self.terrain_ibl_specular_mip_count.saturating_sub(1) as f32,
            theta.sin(),
            theta.cos(),
        ]
    }

    /// Prepare PBR bind group with current uniforms (called before render pass)
    /// Gets heightmap_view internally from self.terrain to avoid borrow issues
    pub(super) fn prepare_pbr_bind_group_internal(
        &mut self,
        uniforms: &TerrainPbrUniforms,
    ) -> anyhow::Result<()> {
        use crate::core::gpu_types::{descriptor, binding};
        // Ensure fallback texture exists first (before any borrows)
        self.ensure_fallback_texture("terrain_viewer.fallback_texture")?;
        self.ensure_terrain_ibl_resources()?;
        self.ensure_media_light_transmittance_fallback()?;

        // Early return checks
        return_if!(self.pbr_bind_group_layout.is_none() || self.terrain.is_none() => Ok(()));

        // Create or update uniform buffer
        apply_if!(self.pbr_uniform_buffer.is_none() =>
            self.pbr_uniform_buffer = Some(tracked_empty_uniform_buffer::<TerrainPbrUniforms>(
                &self.device,
                "terrain_viewer_pbr.uniform_buffer",
            )?));

        // Recreate bind group
        let sampler = self.device.create_sampler(&descriptor::labeled_sampler("terrain_viewer_pbr.sampler"));

        // Ensure overlay stack exists with fallback texture BEFORE borrowing other fields
        apply_if!(self.overlay_stack.is_none() =>
            self.overlay_stack = Some(OverlayStack::new(self.device.clone(), self.queue.clone())));
        // Rebuild overlay composite if dirty, then ensure fallback exists
        if let Some(ref mut stack) = self.overlay_stack {
            if stack.is_dirty() {
                apply_if!(let Some(ref terrain) = self.terrain =>
                    stack.build_composite(terrain.dimensions.0, terrain.dimensions.1)?);
            }
            stack.ensure_fallback_texture()?;
            stack.ensure_categorical_fallback()?;
        }

        // Now borrow everything we need
        let layout = self.pbr_bind_group_layout.as_ref().unwrap();
        let terrain = self.terrain.as_ref().unwrap();
        let fallback_view = self.fallback_texture_view.as_ref().unwrap();
        let ao_view = self.height_ao_view.as_ref().unwrap_or(fallback_view);
        let sv_view = self.sun_vis_view.as_ref().unwrap_or(fallback_view);
        let ibl_specular_view = self
            .terrain_ibl_specular_view
            .as_ref()
            .or(self.terrain_ibl_fallback_cube_view.as_ref())
            .unwrap();
        let ibl_irradiance_view = self
            .terrain_ibl_irradiance_view
            .as_ref()
            .or(self.terrain_ibl_fallback_cube_view.as_ref())
            .unwrap();
        let ibl_brdf_view = self
            .terrain_ibl_brdf_view
            .as_ref()
            .or(self.terrain_ibl_fallback_brdf_view.as_ref())
            .unwrap();
        let ibl_sampler = self.terrain_ibl_sampler.as_ref().unwrap();
        let media_light_transmittance_view = match self.canonical_media_pass.as_ref() {
            Some(pass) => pass.light_transmittance_view(),
            None => self.media_light_transmittance_fallback.as_ref()
                .or_failure("media transmittance fallback is unavailable")?
                    .create_view(&wgpu::TextureViewDescriptor::default()),
        };
        let media_cloudlight_view = self.canonical_media_pass.as_ref()
            .map(crate::terrain::realtime_media::ViewerMediaPass::surface_cloudlight_view);

        // Get overlay view and sampler from stack
        // ensure_fallback_texture() guarantees composite_view is Some (either actual composite or RGBA fallback)
        let overlay_stack = self.overlay_stack.as_ref().unwrap();
        let overlay_view = overlay_stack
            .composite_view()
            .expect("overlay composite_view should exist after ensure_fallback_texture");
        let categorical = overlay_stack.categorical_bindings();
        let (ids_view, palette_view) = categorical.as_ref().map_or_else(
            || (overlay_stack.categorical_fallback(), overlay_view),
            |bindings| (bindings.ids, bindings.palette),
        );
        let mut uniforms = *uniforms;
        if let Some(bindings) = categorical.as_ref() {
            uniforms.categorical_extent = bindings.extent;
            uniforms.categorical_dimensions = bindings.dimensions;
            uniforms.categorical_opacity = bindings.opacity;
            uniforms.categorical_enabled = 1.0;
        }
        apply_if!(let Some(ref buf) = self.pbr_uniform_buffer =>
            self.queue.write_buffer(buf, 0, bytemuck::bytes_of(&uniforms)));
        // FORGE3D_TERRAIN_DRAPE_LINEAR=1 keeps the overlay's bilinear sampler in the
        // preserve-colours path (antialiased class edges; default stays nearest).
        let drape_linear = std::env::var("FORGE3D_TERRAIN_DRAPE_LINEAR")
            .map(|v| matches!(v.trim(), "1" | "true" | "on"))
            .unwrap_or(false);
        let overlay_sampler = select_value! {
            self.pbr_config.overlay.preserve_colors && !drape_linear => &sampler;
            otherwise overlay_stack.sampler(),
        };

        // Get CSM shadow resources - create fallbacks if they don't exist
        let (shadow_view, moment_view, shadow_sampler) =
            if let Some(csm) = self.csm_renderer.as_ref() {
                (
                    csm.shadow_texture_view(),
                    csm.moment_binding_view(),
                    &csm.shadow_sampler,
                )
            } else {
                eprintln!("[ERROR] CSM renderer not initialized - cannot create PBR bind group");
                return Ok(());
            };

        // Moment sampler (Filtering)
        // We can use the existing pbr sampler (linear) or create a new one.
        // csm_renderer doesn't expose a dedicated moment sampler, but it uses Linear/Linear.
        // Let's use the one we created above 'sampler' which is Linear/Nearest/Clamp.
        // Or better, creating a dedicated one matching CSM requirements.

        let moment_sampler =
            self.device.linear_sampler("csm.moment.sampler", wgpu::FilterMode::Nearest);

        let csm_buffer = if let Some(buf) = &self.csm_uniform_buffer {
            buf
        } else {
            return Ok(());
        };

        // P6.2: Write CSM uniforms with technique value from pbr_config
        let shadows_enabled = !self
            .pbr_config
            .shadow_technique
            .eq_ignore_ascii_case("none");
        let technique = ShadowTechnique::from_name(&self.pbr_config.shadow_technique)
            .filter(|technique| *technique != ShadowTechnique::CSM)
            .unwrap_or(ShadowTechnique::PCF);

        // Build CSM uniforms with current technique
        // Use cascade data from CSM renderer if shadow depth passes have been rendered
        let debug_mode = self.pbr_config.debug_mode;
        let technique_params = super::super::shader_pbr::default_viewer_pcss_technique_params();
        let csm_uniforms = if let Some(ref csm) = self.csm_renderer {
            // Copy uniforms from CSM renderer (populated by render_shadow_passes)
            let mut u = csm.uniforms;
            u.technique = technique.as_u32();
            apply_if!(!shadows_enabled => u.cascade_count = 0);
            u.pcf_kernel_size = match technique {
                ShadowTechnique::Hard => 1,
                ShadowTechnique::PCSS => 5,
                _ => 3,
            };
            u.technique_params = technique_params;
            u.debug_mode = debug_mode; // P6.2: Debug visualization from pbr_config
            u
        } else {
            // Fallback: no shadow depth passes, cascade_count=0 triggers soft shadow fallback
            let mut u = CsmUniforms::default();
            u.technique = technique.as_u32();
            u.cascade_count = 0;
            u.shadow_map_size = self.pbr_config.shadow_map_res as f32;
            u.pcf_kernel_size = match technique {
                ShadowTechnique::Hard => 1,
                ShadowTechnique::PCSS => 5,
                _ => 3,
            };
            u.depth_bias = 0.005;
            u.slope_bias = 0.01;
            u.peter_panning_offset = 0.001;
            u.evsm_positive_exp = crate::shadows::EVSM_MAX_EXPONENT_RGBA16F;
            u.evsm_negative_exp = crate::shadows::EVSM_MAX_EXPONENT_RGBA16F;
            u.technique_params = technique_params;
            u.debug_mode = debug_mode; // P6.2: Debug visualization from pbr_config

            // Set up default cascade far distances for cascade selection
            let terrain_scale = terrain.dimensions.0.max(terrain.dimensions.1) as f32;
            let base_distance = terrain_scale * 0.1;
            for (i, cascade) in u.cascades.iter_mut().enumerate() {
                cascade.far_distance = base_distance * (2.0_f32).powi(i as i32 + 1);
            }
            u
        };

        // Write CSM uniforms to buffer
        // Debug: log uniform values
        static CSM_ONCE: std::sync::Once = std::sync::Once::new();
        CSM_ONCE.call_once(|| {
            println!(
                "[csm_uniforms] cascade_count={}, technique={}, shadow_map_size={}",
                csm_uniforms.cascade_count, csm_uniforms.technique, csm_uniforms.shadow_map_size
            );
            for (i, c) in csm_uniforms
                .cascades
                .iter()
                .enumerate()
                .take(csm_uniforms.cascade_count as usize)
            {
                println!(
                    "[csm_uniforms] cascade[{}] far_distance={:.1}",
                    i, c.far_distance
                );
            }
        });
        self.queue.write_slice(csm_buffer, &[csm_uniforms]);

        apply_if!(let Some(ref buf) = self.pbr_uniform_buffer =>
            self.pbr_bind_group = Some(self.device.bind_group("terrain_viewer_pbr.bind_group", layout, &[
                binding::resource(0, buf.as_entire_binding()),
                binding::texture(1, &terrain.heightmap_view),
                binding::sampler(2, &sampler),
                binding::texture(3, ao_view),
                binding::texture(4, sv_view),
                binding::texture(5, overlay_view),
                binding::sampler(6, overlay_sampler),
                binding::texture(7, &shadow_view),
                binding::sampler(8, shadow_sampler),
                binding::texture(9, &moment_view),
                binding::sampler(10, &moment_sampler),
                binding::resource(11, csm_buffer.as_entire_binding()),
                binding::texture(12, ibl_specular_view),
                binding::texture(13, ibl_irradiance_view),
                binding::sampler(14, ibl_sampler),
                binding::texture(15, ibl_brdf_view),
                binding::texture(16, &media_light_transmittance_view),
                binding::texture(17, media_cloudlight_view.as_ref().unwrap_or(ibl_brdf_view)),
                binding::texture(18, ids_view),
                binding::texture(19, palette_view),
            ])));
        Ok(())
    }

    pub(super) fn prepare_vector_overlays(&mut self, target: OverlayTarget) -> bool {
        let format = self.scene_color_format();
        return_if!(!self.vector_overlay_stack.as_ref().is_some_and(|stack| {
            stack.is_enabled() && stack.visible_layer_count() > 0
        }) => false);

        let fallback_label = match target {
            OverlayTarget::Screen => "vector_overlay_fallback_texture",
            OverlayTarget::Snapshot => "vector_overlay_fallback_texture_snapshot",
        };
        exit_if!(let Err(e) = self.ensure_fallback_texture(fallback_label) =>
            eprintln!("[terrain] failed to allocate overlay fallback texture: {e}"); return false);
        if let Some(stack) = &mut self.vector_overlay_stack {
            if !stack.pipelines_ready() || (self.oit_enabled && !stack.oit_pipelines_ready()) {
                if let Err(e) = stack.init_pipelines(format) {
                    eprintln!("[terrain] overlay pipeline init failed: {e}");
                }
            }
            let texture = match target {
                OverlayTarget::Screen => self.sun_vis_view.as_ref()
                    .or(self.fallback_texture_view.as_ref()),
                OverlayTarget::Snapshot => self.fallback_texture_view.as_ref(),
            };
            stack.prepare_bind_group(texture.unwrap());
        }
        true
    }

    /// Ensure fallback 1x1 white texture exists for when AO/sun_vis are disabled
    pub(super) fn ensure_fallback_texture(&mut self, label: &'static str) -> anyhow::Result<()> {
        return_if!(self.fallback_texture.is_some() => Ok(()));

        // Write 1.0 (fully lit / no occlusion)
        let texture = tracked_sampled_texel(
            &self.device,
            &self.queue,
            label,
            wgpu::TextureFormat::R32Float,
            bytemuck::cast_slice(&[1.0f32]),
        )?;

        self.fallback_texture_view =
            Some(texture.default_view());
        self.fallback_texture = Some(texture);
        Ok(())
    }

    /// Dispatch compute passes for heightfield AO and sun visibility
    pub(super) fn dispatch_heightfield_compute(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        terrain_span: [f32; 2],
        sun_dir: glam::Vec3,
    ) {
        use crate::terrain::pipeline::heightfield;
        let terrain = value_or!(self.terrain.as_ref(), t => return);
        let (width, height) = terrain.dimensions;
        let terrain_width = terrain_span[0];
        let terrain_depth = terrain_span[1];
        let z_scale = terrain.z_scale;

        // Height AO compute pass
        if self.pbr_config.height_ao.enabled {
            if let (
                Some(ref pipeline),
                Some(ref layout),
                Some(ref uniform_buf),
                Some(ref ao_view),
                Some(ref sampler),
            ) = (
                &self.height_ao_pipeline,
                &self.height_ao_bind_group_layout,
                &self.height_ao_uniform_buffer,
                &self.height_ao_view,
                &self.sampler_nearest,
            ) {
                let ao_width = (width as f32 * self.pbr_config.height_ao.resolution_scale) as u32;
                let ao_height = (height as f32 * self.pbr_config.height_ao.resolution_scale) as u32;

                // Update uniforms
                let uniforms: [f32; 16] = [
                    self.pbr_config.height_ao.directions as f32,
                    self.pbr_config.height_ao.steps as f32,
                    self.pbr_config.height_ao.max_distance,
                    self.pbr_config.height_ao.strength,
                    terrain_width / width as f32,
                    terrain_depth / height as f32,
                    z_scale,
                    terrain.domain.0,
                    ao_width as f32,
                    ao_height as f32,
                    width as f32,
                    height as f32,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ];
                self.queue.write_slice(uniform_buf, &uniforms);

                let bind_group = heightfield::bind_group(
                    &self.device,
                    "terrain_viewer.height_ao_bind_group",
                    layout,
                    uniform_buf,
                    &terrain.heightmap_view,
                    sampler,
                    ao_view,
                );

                heightfield::dispatch(
                    encoder,
                    "terrain_viewer.height_ao_compute",
                    None,
                    pipeline,
                    &bind_group,
                    (ao_width, ao_height),
                );
            }
        }

        // Sun visibility compute pass
        if self.pbr_config.sun_visibility.enabled {
            if let (
                Some(ref pipeline),
                Some(ref layout),
                Some(ref uniform_buf),
                Some(ref sv_view),
                Some(ref sampler),
            ) = (
                &self.sun_vis_pipeline,
                &self.sun_vis_bind_group_layout,
                &self.sun_vis_uniform_buffer,
                &self.sun_vis_view,
                &self.sampler_nearest,
            ) {
                let sv_width =
                    (width as f32 * self.pbr_config.sun_visibility.resolution_scale) as u32;
                let sv_height =
                    (height as f32 * self.pbr_config.sun_visibility.resolution_scale) as u32;
                let hard_mode = self
                    .pbr_config
                    .sun_visibility
                    .mode
                    .eq_ignore_ascii_case("hard");
                let effective_samples = if hard_mode {
                    1.0
                } else {
                    self.pbr_config.sun_visibility.samples as f32
                };
                let effective_softness = select_value!(hard_mode =>
                    0.0; otherwise self.pbr_config.sun_visibility.softness);

                // Update uniforms - sun_dir should point toward sun (negate light direction)
                let uniforms: [f32; 16] = [
                    effective_samples,
                    self.pbr_config.sun_visibility.steps as f32,
                    self.pbr_config.sun_visibility.max_distance,
                    effective_softness,
                    terrain_width / width as f32,
                    terrain_depth / height as f32,
                    z_scale,
                    terrain.domain.0,
                    sv_width as f32,
                    sv_height as f32,
                    width as f32,
                    height as f32,
                    sun_dir.x,
                    sun_dir.y,
                    sun_dir.z,
                    self.pbr_config.sun_visibility.bias,
                ];
                self.queue.write_slice(uniform_buf, &uniforms);

                let bind_group = heightfield::bind_group(
                    &self.device,
                    "terrain_viewer.sun_vis_bind_group",
                    layout,
                    uniform_buf,
                    &terrain.heightmap_view,
                    sampler,
                    sv_view,
                );

                heightfield::dispatch(
                    encoder,
                    "terrain_viewer.sun_vis_compute",
                    None,
                    pipeline,
                    &bind_group,
                    (sv_width, sv_height),
                );
            }
        }
    }
}

/// Nearest and farthest distances from `eye` to the box `min..max`, as a froxel
/// clip range. `near` never drops below `min_near`, and `far` stays past it.
fn canonical_media_clip_for_box(eye: Vec3, min: Vec3, max: Vec3, min_near: f32) -> (f32, f32) {
    let nearest = eye.clamp(min, max);
    let farthest = glam::Vec3::select(
        (eye - min).cmpgt(max - eye),
        min,
        max,
    );
    let near = eye.distance(nearest).max(min_near);
    let far = eye.distance(farthest).max(near + min_near);
    (near, far)
}

#[cfg(test)]
mod canonical_media_clip_tests {
    use super::canonical_media_clip_for_box;
    use glam::Vec3;

    #[test]
    fn clip_hugs_the_box_seen_from_outside() {
        let (near, far) = canonical_media_clip_for_box(
            Vec3::new(0.0, 0.0, -100.0),
            Vec3::new(-10.0, -10.0, -10.0),
            Vec3::new(10.0, 10.0, 10.0),
            1.0,
        );
        assert!((near - 90.0).abs() < 1e-4, "near {near}");
        let expected_far = Vec3::new(10.0, 10.0, 110.0).length();
        assert!((far - expected_far).abs() < 1e-3, "far {far}");
    }

    #[test]
    fn camera_inside_box_keeps_minimum_near() {
        let (near, far) = canonical_media_clip_for_box(
            Vec3::ZERO,
            Vec3::splat(-10.0),
            Vec3::splat(10.0),
            1.0,
        );
        assert_eq!(near, 1.0);
        assert!((far - Vec3::splat(10.0).length()).abs() < 1e-4);
    }

    #[test]
    fn degenerate_box_still_orders_near_before_far() {
        let (near, far) =
            canonical_media_clip_for_box(Vec3::new(0.0, 0.0, 50.0), Vec3::ZERO, Vec3::ZERO, 1.0);
        assert!(far > near);
    }
}
