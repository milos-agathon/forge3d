use crate::core::{error::OrError as _, gpu_types::{DeviceSetup as _, layout as gpu_layout}};
use super::*;
use crate::core::resource_tracker::tracked_empty_uniform_buffer;
use crate::viewer::terrain::render::{OverlayTarget, WboitAttachment};

struct ShadowResources {
    csm_renderer: CsmRenderer,
    csm_uniform_buffer: crate::core::resource_tracker::TrackedBuffer,
    moment_pass: Option<crate::shadows::MomentGenerationPass>,
    moment_blur_pass: Option<crate::shadows::ShadowBlurPass>,
}

impl ViewerTerrainScene {
    pub fn init_wboit_pipeline(&mut self) {
        use crate::core::gpu_types::{descriptor, layout};
        if self.wboit_compose_pipeline.is_some() {
            return; // Already initialized
        }

        // Create sampler if not already created
        apply_if!(self.wboit_sampler.is_none() =>
            self.wboit_sampler = Some(self.device.create_sampler(&descriptor::linear_sampler(
                "terrain_viewer.wboit.sampler",
                wgpu::FilterMode::Nearest,
            ))));

        // Create compose bind group layout if not already created
        apply_if!(self.wboit_compose_bind_group_layout.is_none() =>
            self.wboit_compose_bind_group_layout = Some(self.device.bind_group_layout(
                "terrain_viewer.wboit.compose_bind_group_layout",
                &[
                    layout::filterable_texture_2d(0, wgpu::ShaderStages::FRAGMENT),
                    layout::filterable_texture_2d(1, wgpu::ShaderStages::FRAGMENT),
                    layout::filtering_sampler(2, wgpu::ShaderStages::FRAGMENT),
                ],
            )));

        // Create compose pipeline
        let shader = self.device.registered_shader(
            "terrain_viewer.wboit.compose_shader", WBOIT_COMPOSE_SHADER,
        );

        let pipeline_layout = self.device.pipeline_layout(
            "terrain_viewer.wboit.compose_pipeline_layout",
            &[self.wboit_compose_bind_group_layout.as_ref().unwrap()],
        );

        self.wboit_compose_pipeline =
            Some(descriptor::fullscreen_main(
                &self.device, "terrain_viewer.wboit.compose_pipeline",
                &pipeline_layout, &shader,
                descriptor::blended_color_target(
                    self.scene_color_format(),
                    wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
                ),
            ));
    }

    /// P6.2: Initialize Shadow Mapping (CSM) resources
    pub fn init_shadows(&mut self) -> Result<()> {
        let desired_shadow_map_size = self.pbr_config.shadow_map_res.clamp(512, 8192);
        let requires_moments =
            crate::viewer::terrain::pbr_renderer::shadow_technique_requires_moments(
                &self.pbr_config.shadow_technique,
            );
        self.init_shadows_for_config(desired_shadow_map_size, requires_moments)
    }

    pub(super) fn init_shadows_for_config(
        &mut self,
        desired_shadow_map_size: u32,
        requires_moments: bool,
    ) -> Result<()> {
        let desired_cascade_count = 4;

        if let Some(existing) = self.csm_renderer.as_ref() {
            return_if!(existing.config.shadow_map_size == desired_shadow_map_size
                && existing.config.cascade_count == desired_cascade_count
                && existing.config.enable_evsm == requires_moments
                && (!requires_moments
                    || (self.moment_pass.is_some() && self.moment_blur_pass.is_some())) => Ok(()));
        }

        // Create CSM renderer using the active PBR shadow resolution instead of
        // a hard-coded fallback so terrain shadows remain spatially stable at
        // large extents like the full Switzerland scene.
        let shadow_debug_mode = crate::core::shadows::parse_shadow_debug_env();
        let csm_config = CsmConfig {
            cascade_count: desired_cascade_count,
            shadow_map_size: desired_shadow_map_size,
            max_shadow_distance: 50000.0, // Large enough to cover terrain at any camera distance
            pcf_kernel_size: 3,
            depth_bias: 0.0005,
            slope_bias: 0.001,
            peter_panning_offset: 0.0002,
            enable_evsm: requires_moments,
            stabilize_cascades: true,
            cascade_blend_range: 0.1,
            debug_mode: shadow_debug_mode,
            ..Default::default()
        };

        let csm = CsmRenderer::new(&self.device, csm_config)?;
        println!(
            "[terrain_scene] CSM renderer created, shadow_map_size={}, has_moment_maps={}",
            csm.config.shadow_map_size,
            csm.evsm_maps.is_some()
        );

        // Create CSM uniform buffer - must match WGSL CsmUniforms struct size
        // ReadOnlyStorage in shader
        let buffer = self.device.tracked_storage_upload(
            "terrain_viewer.csm_uniforms", std::mem::size_of::<crate::shadows::CsmUniforms>() as u64,
        )?;

        // Initialize MomentGenerationPass for VSM/EVSM/MSM techniques
        let moment_pass = if requires_moments {
            Some(
                crate::shadows::MomentGenerationPass::new(&self.device).map_err(|e| {
                    anyhow::anyhow!("requested moment shadow technique is unavailable: {e}")
                })?,
            )
        } else {
            None
        };
        let moment_blur_pass = if requires_moments {
            Some(
                crate::shadows::ShadowBlurPass::new(&self.device).map_err(|e| {
                    anyhow::anyhow!("requested moment shadow filtering is unavailable: {e}")
                })?,
            )
        } else {
            None
        };

        let replacement = ShadowResources {
            csm_renderer: csm,
            csm_uniform_buffer: buffer,
            moment_pass,
            moment_blur_pass,
        };
        // Bind groups retain views into the current tracked textures. Release
        // the PBR and moment passes before dropping either atlas owner, then
        // rebuild them against the replacements.
        self.pbr_bind_group = None;
        self.moment_pass = None;
        self.moment_blur_pass = None;
        self.csm_renderer = Some(replacement.csm_renderer);
        self.csm_uniform_buffer = Some(replacement.csm_uniform_buffer);
        self.moment_pass = replacement.moment_pass;
        self.moment_blur_pass = replacement.moment_blur_pass;

        println!("[terrain_scene] Shadows initialized (moment_maps={requires_moments})");
        Ok(())
    }

    /// Initialize shadow depth render pipeline for CSM shadow passes
    fn shadow_uniform_layout(&self) -> wgpu::BindGroupLayout {
        use crate::core::gpu_types::layout;

        self.device.bind_group_layout(
            "terrain_viewer.shadow_depth.bind_group_layout",
            &[
                // Uniform buffer (ShadowPassUniforms)
                gpu_layout::uniform_with_size(
                    0, wgpu::ShaderStages::VERTEX, wgpu::BufferSize::new(128),
                ),
                // Heightmap texture (R32Float is non-filterable, use textureLoad in shader)
                layout::unfilterable_texture_2d(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                // Heightmap sampler (non-filtering for R32Float compatibility)
                layout::nonfiltering_sampler(2, wgpu::ShaderStages::VERTEX),
            ],
        )
    }

    pub fn init_shadow_depth_pipeline(&mut self) -> Result<()> {
        use crate::core::gpu_types::descriptor;
        return_if!(self.shadow_pipeline.is_some() => Ok(()));

        // Must have CSM renderer initialized first
        apply_if!(self.csm_renderer.is_none() => self.init_shadows()?);

        let csm = self.csm_renderer.as_ref()
            .or_failure("shadow resources unavailable after initialization")?;
        let cascade_count = csm.config.cascade_count as usize;

        // Create bind group layout for shadow depth pass
        let shadow_bind_group_layout = self.shadow_uniform_layout();

        // Create shader module
        let shader = crate::core::shader_registry::create_labeled_shader_module(
            &self.device,
            "terrain_viewer.shadow_depth.shader",
            include_str!("../shader_pbr/terrain_shadow_depth.wgsl"),
        );

        // Create pipeline layout
        let pipeline_layout = self.device.pipeline_layout(
            "terrain_viewer.shadow_depth.pipeline_layout", &[&shadow_bind_group_layout],
        );

        // Create depth-only render pipeline
        let make_pipeline = |entry_point, buffers: &[wgpu::VertexBufferLayout<'_>]| {
            crate::core::shader_registry::create_render_pipeline_scoped(
                &self.device,
                &wgpu::RenderPipelineDescriptor {
                    label: Some("terrain_viewer.shadow_depth.pipeline"),
                    layout: Some(&pipeline_layout),
                    vertex: descriptor::vertex_stage(&shader, entry_point, buffers),
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: "fs_shadow",
                        targets: &[], // Depth-only, no color attachments
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        strip_index_format: None,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: None, // Disable culling - light view may flip winding
                        polygon_mode: wgpu::PolygonMode::Fill,
                        unclipped_depth: false,
                        conservative: false,
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: true,
                        depth_compare: wgpu::CompareFunction::Less,
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState {
                            constant: 2, // Small bias to prevent shadow acne
                            slope_scale: 2.0,
                            clamp: 0.0,
                        },
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                },
            )
        };
        let dense = make_pipeline("vs_shadow", &[]);
        let masked = make_pipeline("vs_shadow_masked", &[TERRAIN_VERTEX_LAYOUT]);
        self.shadow_pipeline = Some((dense, masked));

        // Create per-cascade uniform buffers
        self.shadow_uniform_buffers.clear();
        for i in 0..cascade_count {
            let buffer = value_or!(
                tracked_empty_uniform_buffer::<crate::viewer::terrain::render::ShadowPassUniforms>(
                    &self.device,
                    &format!("terrain_viewer.shadow_uniforms_{}", i),
                ), b, e => {
                    eprintln!("[terrain_scene] failed to allocate shadow uniform buffer: {e}");
                    crate::core::degradation::record_degradation(
                        "allocation_fallback",
                        "viewer.shadow_uniform",
                        "shadow depth pass disabled; terrain renders without cast shadows",
                    );
                    self.shadow_uniform_buffers.clear();
                    self.shadow_pipeline = None;
                    return Err(e.into());
                },
            );
            self.shadow_uniform_buffers.push(buffer);
        }

        // Create sampler for heightmap (non-filtering for R32Float compatibility)
        let height_sampler = self.device.create_sampler(&descriptor::labeled_sampler("terrain_viewer.shadow_depth.height_sampler"));

        // Create per-cascade bind groups (will be recreated when terrain loads)
        // For now, store the layout for later use
        self.shadow_bind_groups.clear();

        // Store layout for bind group creation when terrain is available
        if let Some(ref terrain) = self.terrain {
            for i in 0..cascade_count {
                let bind_group = self.device.bind_buffer_texture(
                    &format!("terrain_viewer.shadow_bind_group_{}", i), &shadow_bind_group_layout,
                    &self.shadow_uniform_buffers[i], &terrain.heightmap_view, &height_sampler,
                );
                self.shadow_bind_groups.push(bind_group);
            }
        }

        println!("[terrain_scene] Shadow depth pipeline initialized ({cascade_count} cascades)");
        Ok(())
    }

    /// Recreate shadow bind groups when terrain is loaded/changed
    pub fn update_shadow_bind_groups(&mut self) {
        let terrain = value_or!(self.terrain.as_ref(), t => return);

        let revision = terrain.revision;
        let bind_groups = self.build_shadow_bind_groups_for(terrain);
        return_if!(bind_groups.is_empty());
        self.shadow_bind_groups = bind_groups;
        self.shadow_bind_group_revision = revision;
    }

    /// Build the complete shadow binding set against a candidate terrain.
    /// Callers may stage this before replacing `self.terrain`, so the old
    /// texture owner and its bind groups stay alive until the atomic swap.
    pub(super) fn build_shadow_bind_groups_for(
        &self,
        terrain: &ViewerTerrainData,
    ) -> Vec<wgpu::BindGroup> {
        use crate::core::gpu_types::descriptor;
        let csm = value_or!(self.csm_renderer.as_ref(), c => return Vec::new());

        return_if!(self.shadow_pipeline.is_none() || self.shadow_uniform_buffers.is_empty() =>
            Vec::new());

        let cascade_count = csm.config.cascade_count as usize;

        // Recreate bind group layout (needed for bind group creation)
        let shadow_bind_group_layout = self.shadow_uniform_layout();

        let height_sampler = self.device.create_sampler(&descriptor::labeled_sampler("terrain_viewer.shadow_depth.height_sampler"));

        let mut bind_groups = Vec::with_capacity(cascade_count);
        for i in 0..cascade_count {
            break_if!(i >= self.shadow_uniform_buffers.len());
            let bind_group = self.device.bind_buffer_texture(
                &format!("terrain_viewer.shadow_bind_group_{}", i), &shadow_bind_group_layout,
                &self.shadow_uniform_buffers[i], &terrain.heightmap_view, &height_sampler,
            );
            bind_groups.push(bind_group);
        }
        bind_groups
    }

    /// P0.1/M1: Initialize WBOIT resources for given dimensions
    /// Creates size-dependent textures and bind group for interactive rendering
    pub fn init_wboit(&mut self, width: u32, height: u32) {
        use crate::core::gpu_types::binding;
        if self.wboit_size == (width, height) && self.wboit_color_texture.is_some() {
            return; // Already initialized at correct size
        }

        // First ensure pipeline/layout/sampler exist
        self.init_wboit_pipeline();

        let_or! {
            Some((color_texture, color_view)) = self.create_wboit_target((width, height), OverlayTarget::Screen, WboitAttachment::Color) =>
                return,
            Some((reveal_texture, reveal_view)) = self.create_wboit_target((width, height), OverlayTarget::Screen, WboitAttachment::Reveal) =>
                return,
        }

        // Create compose bind group
        let bind_group = self.device.bind_group(
            "terrain_viewer.wboit.compose_bind_group",
            self.wboit_compose_bind_group_layout.as_ref().unwrap(),
            &[
                binding::texture(0, &color_view),
                binding::texture(1, &reveal_view),
                binding::sampler(2, self.wboit_sampler.as_ref().unwrap()),
            ],
        );

        // Create bind group with new textures

        self.wboit_color_texture = Some(color_texture);
        self.wboit_color_view = Some(color_view);
        self.wboit_reveal_texture = Some(reveal_texture);
        self.wboit_reveal_view = Some(reveal_view);
        self.wboit_compose_bind_group = Some(bind_group);
        self.wboit_size = (width, height);

        println!("[terrain_scene] WBOIT initialized: {}x{}", width, height);
    }

    /// Initialize post-process pass (called lazily when lens effects enabled)
    pub fn init_post_process(&mut self) {
        if self.post_process.is_none() {
            match crate::viewer::terrain::post_process::PostProcessPass::new(
                self.device.clone(),
                self.surface_format,
            ) {
                Ok(pass) => self.post_process = Some(pass),
                Err(e) => eprintln!("[terrain] failed to initialize post-process pass: {e}"),
            }
        }
    }

    /// Initialize DoF pass (called lazily when DoF enabled)
    pub fn init_dof_pass(&mut self) {
        if self.dof_pass.is_none() {
            match crate::viewer::terrain::dof::DofPass::new(
                self.device.clone(),
                self.scene_color_format(),
            ) {
                Ok(pass) => {
                    self.dof_pass = Some(pass);
                    println!("[terrain] DoF pass initialized");
                }
                Err(e) => eprintln!("[terrain] failed to initialize DoF pass: {e}"),
            }
        }
    }

    /// Initialize Denoise pass (called lazily when enabled)
    pub fn init_denoise_pass(&mut self) {
        if self.denoise_pass.is_none() {
            self.denoise_pass = Some(DenoisePass::new(self.device.clone()));
            println!("[terrain] Denoise pass initialized");
        }
    }

    /// Initialize motion blur pass (called lazily when motion blur enabled)
    pub fn init_motion_blur_pass(&mut self) {
        if self.motion_blur_pass.is_none() {
            match crate::viewer::terrain::motion_blur::MotionBlurAccumulator::new(
                self.device.clone(),
                self.surface_format,
            ) {
                Ok(pass) => self.motion_blur_pass = Some(pass),
                Err(e) => eprintln!("[terrain] failed to initialize motion blur pass: {e}"),
            }
        }
    }

    /// Initialize volumetrics pass (called lazily when volumetrics enabled)
    pub fn init_volumetrics_pass(&mut self) {
        if self.volumetrics_pass.is_none() {
            match crate::viewer::terrain::volumetrics::VolumetricsPass::new(
                self.device.clone(),
                self.surface_format,
            ) {
                Ok(pass) => self.volumetrics_pass = Some(pass),
                Err(e) => eprintln!("[terrain] failed to initialize volumetrics pass: {e}"),
            }
        }
    }
}
