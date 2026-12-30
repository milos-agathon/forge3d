use super::aov::AovPipelineKey;
use super::*;
use crate::core::gpu_types::{descriptor, DeviceSetup as _};
use crate::lighting::types::ShadowTechnique;
use crate::terrain::renderer::core::TERRAIN_DEPTH_FORMAT;
use wgpu::{BindGroupLayout, Device};

pub(super) fn needs_fxc_specialization(adapter: &wgpu::Adapter) -> bool {
    // wgpu 0.19 uses FXC for ordinary DX12 devices as well as deterministic ones.
    adapter.get_info().backend == wgpu::Backend::Dx12
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::terrain::renderer) enum ForwardShader {
    General,
    Local(Option<ShadowTechnique>),
}

impl ForwardShader {
    pub(in crate::terrain::renderer) fn label(self) -> &'static str {
        match self {
            Self::General => "terrain_pbr_pom.shader",
            Self::Local(None) => "terrain_pbr_pom.local_unshadowed.shader",
            Self::Local(Some(ShadowTechnique::Hard)) => "terrain_pbr_pom.local_hard.shader",
            Self::Local(Some(ShadowTechnique::PCF)) => "terrain_pbr_pom.local_pcf.shader",
            Self::Local(Some(ShadowTechnique::PCSS)) => "terrain_pbr_pom.local_pcss.shader",
            Self::Local(Some(ShadowTechnique::VSM)) => "terrain_pbr_pom.local_vsm.shader",
            Self::Local(Some(ShadowTechnique::EVSM)) => "terrain_pbr_pom.local_evsm.shader",
            Self::Local(Some(ShadowTechnique::MSM)) => "terrain_pbr_pom.local_msm.shader",
            Self::Local(Some(ShadowTechnique::CSM)) => unreachable!("CSM is not a terrain filter"),
        }
    }
    fn aov_label(self, history: bool) -> String {
        super::aov::AOV_SHADER_LABELS[usize::from(history)].replacen(
            "terrain_pbr_pom",
            self.label().trim_end_matches(".shader"),
            1,
        )
    }
    // FXC expands both sides of many uniform branches before compiling the
    // fragment. Specialize only facts established by the textures and uniforms
    // for this draw. All arithmetic and texture sampling come from the usual source.
    fn specialize(self, mut source: String) -> Result<String> {
        if let Self::Local(technique) = self {
            let dispatch;
            let shadow = if let Some(filter) = technique {
                dispatch = format!("let technique = {}u;", filter.as_u32());
                ("let technique = csm_uniforms.technique;", dispatch.as_str())
            } else {
                (
                    "return csm_uniforms.cascade_count != 0u && !orbis_globe_active();",
                    "return false;",
                )
            };
            for (expression, constant) in [
                ("height_pages.header.enabled", "0u"),
                ("textureNumLevels(height_tex)", "1u"),
                (
                    "u_overlay.params3.w > ORBIS_GLOBE_FRAME_FLAG_OFFSET * 0.5",
                    "false",
                ),
                ("u_overlay.params7.y > 0.5", "false"),
                // FXC otherwise traces streamed feedback writes into later fragment derivatives.
                ("u_overlay.params7.w > 1.5", "false"),
                ("water_reflection_uniforms.optics.x > 0.5", "false"),
                ("u32(u_overlay.params1.y + 0.5)", "0u"),
                ("terrain_vt_uniforms.config0.x > 0u", "false"),
                shadow,
                (
                    "density_raw > 0.0 && fog_uniforms.media_params.x < 0.5",
                    "false",
                ),
                ("fog_uniforms.sky_params0.x > 0.5", "false"),
                ("u_overlay.params4.x > 0.5", "false"),
                ("reflection_probe_grid.grid_origin,", "vec4<f32>(0.0),"),
            ] {
                anyhow::ensure!(
                    source.contains(expression),
                    "missing terrain shader expression: {expression}"
                );
                source = source.replace(expression, constant);
            }
        }
        Ok(source)
    }
}

pub(super) enum ForwardGeometry {
    Grid(ForwardShader),
    Clipmap,
}

// The physical pipeline layouts share these slots in WGSL group order.
pub(super) type TerrainLayouts<'a> = [&'a wgpu::BindGroupLayout; 7];

fn with_extra_group<'a>(
    base: TerrainLayouts<'a>,
    extra: &'a wgpu::BindGroupLayout,
) -> [&'a wgpu::BindGroupLayout; 8] {
    let mut groups = [extra; 8];
    groups[..base.len()].copy_from_slice(&base);
    groups
}

fn clipmap_vertex_buffers() -> [wgpu::VertexBufferLayout<'static>; 2] {
    [
        crate::terrain::clipmap::ClipmapVertex::desc(),
        crate::terrain::clipmap::gpu_lod::ClipmapDrawInstance::desc(),
    ]
}

fn terrain_vertex<'a>(
    shader: &'a wgpu::ShaderModule,
    clipmap: bool,
    buffers: &'a [wgpu::VertexBufferLayout<'a>; 2],
) -> wgpu::VertexState<'a> {
    select_value! {
        clipmap => descriptor::vertex_stage(shader, "vs_clipmap_main", buffers);
        otherwise descriptor::vertex_stage(shader, "vs_main", &[]),
    }
}

enum TerrainDepth {
    Write,
    Equal,
}

fn terrain_pipeline<'a>(
    label: &'a str,
    layout: &'a wgpu::PipelineLayout,
    vertex: wgpu::VertexState<'a>,
    fragment: wgpu::FragmentState<'a>,
    sample_count: u32,
    depth: TerrainDepth,
) -> wgpu::RenderPipelineDescriptor<'a> {
    let (depth_write_enabled, depth_compare) = match depth {
        TerrainDepth::Write => (true, wgpu::CompareFunction::Less),
        TerrainDepth::Equal => (false, wgpu::CompareFunction::Equal),
    };
    wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex,
        fragment: Some(fragment),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(descriptor::depth_test(
            TERRAIN_DEPTH_FORMAT,
            depth_write_enabled,
            depth_compare,
        )),
        multisample: wgpu::MultisampleState {
            count: sample_count,
            ..Default::default()
        },
        multiview: None,
    }
}

const BLIT_SHADER: &str = concat!(
    include_str!("../../shaders/includes/terrain_blit.wgsl"),
    include_str!("../../shaders/terrain_blit.wgsl"),
);

// Every blit uses the same fullscreen pass. Each entry supplies the shader,
// registry labels and depth contract for one renderer entry point.
macro_rules! blit_pipelines {
    ($(
        $(#[$attr:meta])* $vis:vis $name:ident {
            pipeline: $pipeline:literal,
            shader: $shader:literal,
            source: $source:expr,
            depth: $depth:expr,
        }
    )+) => {
        $(
            $(#[$attr])*
            $vis fn $name(
                device: &wgpu::Device,
                bind_group_layout: &wgpu::BindGroupLayout,
                color_format: wgpu::TextureFormat,
                sample_count: u32,
            ) -> wgpu::RenderPipeline {
                Self::create_fullscreen_blit_pipeline(
                    device, bind_group_layout, color_format, sample_count,
                    $pipeline, $shader, $source, $depth,
                )
            }
        )+
    };
}

impl TerrainScene {
    pub(super) fn terrain_layouts<'a>(&'a self, light: &'a BindGroupLayout) -> TerrainLayouts<'a> {
        [
            &self.bind_group_layout,
            light,
            &self.ibl_bind_group_layout,
            &self.shadow_bind_group_layout,
            &self.fog_bind_group_layout, // @group(4): dedicated shared atmosphere (bindings 0-2)
            &self.water_reflection_bind_group_layout,
            &self.material_layer_bind_group_layout,
        ]
    }

    fn create_fullscreen_blit_pipeline(
        device: &wgpu::Device,
        bind_group_layout: &wgpu::BindGroupLayout,
        color_format: wgpu::TextureFormat,
        sample_count: u32,
        pipeline_label: &'static str,
        shader_label: &'static str,
        shader_source: &str,
        depth_stencil: Option<wgpu::DepthStencilState>,
    ) -> wgpu::RenderPipeline {
        let shader = crate::core::shader_registry::create_labeled_shader_module(
            device,
            shader_label,
            shader_source,
        );

        let pipeline_layout = device.layout_for("terrain.blit.pipeline_layout", bind_group_layout);

        crate::core::shader_registry::with_error_scope(device, pipeline_label, || {
            crate::core::shader_registry::create_render_pipeline_scoped(
                device,
                &wgpu::RenderPipelineDescriptor {
                    label: Some(pipeline_label),
                    layout: Some(&pipeline_layout),
                    vertex: descriptor::vertex_stage(&shader, "vs_main", &[]),
                    fragment: Some(descriptor::fragment_stage(
                        &shader,
                        "fs_main",
                        &[Some(wgpu::ColorTargetState::from(color_format))],
                    )),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil,
                    multisample: wgpu::MultisampleState {
                        count: sample_count,
                        ..Default::default()
                    },
                    multiview: None,
                },
            )
        })
    }

    /// Assemble the forward terrain module. `shader_sources` owns the include
    /// expansion (WGSL has no preprocessor) and the two virtual-texture atlas
    /// variants; this layer only picks the variant the device can execute.
    pub(super) fn preprocess_terrain_shader(device: &Device, include_aov_depth: bool) -> String {
        Self::preprocess_terrain_shader_with_orbis(device, include_aov_depth, false)
    }

    pub(super) fn preprocess_terrain_shader_with_orbis(
        device: &wgpu::Device,
        include_aov_depth: bool,
        include_orbis_probe: bool,
    ) -> String {
        Self::assemble_terrain_source(
            Self::terrain_atlas_is_bindless(device),
            include_aov_depth,
            include_orbis_probe,
        )
    }

    /// Device-free half of [`Self::preprocess_terrain_shader_with_orbis`]:
    /// the production assembly for one atlas variant.
    pub(super) fn assemble_terrain_source(
        bindless: bool,
        include_aov_depth: bool,
        include_orbis_probe: bool,
    ) -> String {
        let mut source = select_value!(bindless =>
            crate::shader_sources::terrain_bindless(); otherwise crate::shader_sources::terrain());

        if !include_orbis_probe {
            for section in ["BINDINGS", "PROBE"] {
                let begin_marker = format!("// TERRAIN_ORBIS_{section}_BEGIN");
                let end_marker = format!("// TERRAIN_ORBIS_{section}_END");
                let begin = source.find(&begin_marker);
                assert!(
                    begin.is_some(),
                    "terrain shader must contain the ORBIS {section} begin marker"
                );
                let begin = begin.unwrap_or(0);
                let end_offset = source[begin..].find(&end_marker);
                assert!(
                    end_offset.is_some(),
                    "terrain shader must contain the ORBIS {section} end marker"
                );
                let end = begin + end_offset.unwrap_or(0) + end_marker.len();
                source.replace_range(begin..end, "// ORBIS probe is source-isolated.");
            }
        }

        if !include_aov_depth {
            const BEGIN: &str = "// TERRAIN_AOV_DEPTH_BEGIN";
            const END: &str = "// TERRAIN_AOV_DEPTH_END";
            let begin = source.find(BEGIN);
            assert!(
                begin.is_some(),
                "terrain shader must contain the AOV depth begin marker"
            );
            let begin = begin.unwrap_or(0);
            let end_offset = source[begin..].find(END);
            assert!(
                end_offset.is_some(),
                "terrain shader must contain the AOV depth end marker"
            );
            let end_offset = end_offset.unwrap_or(0);
            let end = begin + end_offset + END.len();
            source.replace_range(
                begin..end,
                "// AOV depth is source-isolated from ordinary beauty modules.",
            );

            const ENTRY_BEGIN: &str = "// TERRAIN_AOV_ENTRY_BEGIN";
            const ENTRY_END: &str = "// TERRAIN_AOV_ENTRY_END";
            let entry_begin = source.find(ENTRY_BEGIN);
            assert!(
                entry_begin.is_some(),
                "terrain shader must contain the AOV entry begin marker"
            );
            let entry_begin = entry_begin.unwrap_or(0);
            let entry_end_offset = source[entry_begin..].find(ENTRY_END);
            assert!(
                entry_end_offset.is_some(),
                "terrain shader must contain the AOV entry end marker"
            );
            let entry_end = entry_begin + entry_end_offset.unwrap_or(0) + ENTRY_END.len();
            source.replace_range(
                entry_begin..entry_end,
                "// AOV entry is source-isolated from ordinary beauty modules.",
            );
        }

        source
    }

    fn terrain_atlas_is_bindless(device: &wgpu::Device) -> bool {
        super::virtual_texture::bindless_bc_supported(device)
    }

    /// Record the atlas variant and shader used by this draw, including cached pipelines.
    pub(super) fn record_terrain_pipeline_use(granted: wgpu::Features, label: &str) {
        if !crate::core::capabilities::bindless_bc_atlas_supported(granted) {
            crate::core::degradation::record_degradation(
                "rendering_fallback",
                "terrain_vt_bindless_atlas",
                "adapter lacks required BC or descriptor indexing features; using the single-atlas compatibility path",
            );
        }
        crate::core::shader_registry::record_shader_use(label);
    }

    /// TESSELLA pass 1 module: terrain + `terrain_visbuffer_write.wgsl`.
    fn preprocess_visibility_write_shader(device: &wgpu::Device) -> String {
        crate::shader_sources::terrain_visbuffer_write(Self::terrain_atlas_is_bindless(device))
    }

    /// TESSELLA pass 2 module: terrain + visibility resolve helpers. The
    /// runtime entry point replays clipmap geometry at equal depth; keeping a
    /// distinct source from pass 1 gives the certificate two hashes instead of
    /// aliasing one module.
    fn preprocess_visibility_resolve_shader(device: &wgpu::Device) -> String {
        crate::shader_sources::terrain_visbuffer_resolve(Self::terrain_atlas_is_bindless(device))
    }

    pub(in crate::terrain::renderer) fn forward_shader_for_draw(
        &self,
        params: &crate::terrain::render_params::TerrainRenderParams,
        shadow_technique: Option<ShadowTechnique>,
        heightmap: &wgpu::Texture,
        overlay: &OverlayUniforms,
    ) -> ForwardShader {
        let decoded = params.decoded();
        if needs_fxc_specialization(&self.adapter)
            && self.height_streaming.is_none()
            && heightmap.mip_level_count() == 1
            && !is_clipmap_camera_mode(&params.camera_mode)
            && overlay.params3[3] <= super::upload::ORBIS_GLOBE_FRAME_FLAG_OFFSET * 0.5
            && overlay.params7[1] <= 0.5
            && overlay.params7[3] <= 1.5
            && overlay.params1[1] == 0.0
            && overlay.params4[0] <= 0.5
            && !params.water_optics.physical
            && !decoded.vt.enabled
            && decoded.fog.density <= 0.0
            && !decoded.sky.enabled
            && !decoded.reflection_probes.enabled
        {
            ForwardShader::Local(shadow_technique)
        } else {
            ForwardShader::General
        }
    }

    pub(super) fn shared_grid_pipeline(
        &self,
        light: &BindGroupLayout,
    ) -> Result<&Arc<wgpu::RenderPipeline>> {
        // Deterministic DX12 can first draw a specialized variant. Never let
        // that variant stand in for the general shader in the mirrored view.
        self.shared_grid_pipeline.get_or_try_init(|| {
            Self::create_forward_pipeline(
                &self.device,
                self.terrain_layouts(light),
                self.color_format,
                1,
                ForwardGeometry::Grid(ForwardShader::General),
            )
            .map(Arc::new)
        })
    }

    pub(super) fn create_forward_pipeline(
        device: &wgpu::Device,
        layouts: TerrainLayouts<'_>,
        color_format: wgpu::TextureFormat,
        sample_count: u32,
        geometry: ForwardGeometry,
    ) -> Result<wgpu::RenderPipeline> {
        // Optimizing FXC rejects the local beauty entry with a predicate error.
        // The MRT entry shades the same color and writes the same feedback.
        // Only location 0 is bound here. Keep deterministic builds on fs_main.
        let use_mrt_entry = matches!(geometry, ForwardGeometry::Grid(ForwardShader::Local(_)))
            && !crate::core::gpu::deterministic_mode();
        let entry = if use_mrt_entry { "fs_aov_main" } else { "fs_main" };
        let (shader, layout_label, pipeline_label) = match geometry {
            ForwardGeometry::Grid(forward_shader) => {
                let shader_source = forward_shader
                    .specialize(Self::preprocess_terrain_shader(device, use_mrt_entry))?;
                let shader = crate::core::shader_registry::create_labeled_shader_module(
                    device,
                    forward_shader.label(),
                    &shader_source,
                );
                (
                    shader,
                    "terrain_pbr_pom.pipeline_layout",
                    "terrain_pbr_pom.pipeline",
                )
            }
            ForwardGeometry::Clipmap => {
                let shader_source = Self::preprocess_terrain_shader(device, false);
                let shader = crate::core::shader_registry::create_labeled_shader_module(
                    device,
                    "terrain_pbr_pom.clipmap.shader",
                    &shader_source,
                );
                (
                    shader,
                    "terrain_pbr_pom.clipmap.pipeline_layout",
                    "terrain_pbr_pom.clipmap.pipeline",
                )
            }
        };
        let layout =
            device.create_pipeline_layout(&descriptor::pipeline_layout(layout_label, &layouts));
        let buffers = clipmap_vertex_buffers();
        let vertex = terrain_vertex(
            &shader,
            matches!(geometry, ForwardGeometry::Clipmap),
            &buffers,
        );
        crate::core::shader_registry::try_create_render_pipeline_scoped(
            device,
            &terrain_pipeline(
                pipeline_label,
                &layout,
                vertex,
                descriptor::fragment_stage(&shader, entry, &[Some(color_format.into())]),
                sample_count,
                TerrainDepth::Write,
            ),
        )
        .map_err(Into::into)
    }

    #[cfg(feature = "enable-globe")]
    pub(super) fn create_orbis_coverage_pipeline(
        device: &wgpu::Device,
        layouts: TerrainLayouts<'_>,
        color_format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        let source = Self::preprocess_terrain_shader(device, false);
        let shader = crate::core::shader_registry::create_labeled_shader_module(
            device,
            "orbis.terrain_coverage.shader",
            &source,
        );
        let layout = device.pipeline_layout("orbis.terrain_coverage.pipeline_layout", &layouts);
        let targets = [
            Some(wgpu::ColorTargetState::from(color_format)),
            None,
            None,
            None,
            None,
            Some(wgpu::ColorTargetState::from(wgpu::TextureFormat::R8Unorm)),
        ];
        crate::core::shader_registry::create_render_pipeline_scoped(
            device,
            &terrain_pipeline(
                "orbis.terrain_coverage.pipeline",
                &layout,
                terrain_vertex(&shader, true, &clipmap_vertex_buffers()),
                descriptor::fragment_stage(&shader, "fs_orbis_coverage", &targets),
                1,
                TerrainDepth::Write,
            ),
        )
    }

    pub(super) fn create_clipmap_visibility_write_pipeline(
        device: &wgpu::Device,
        bind_group_layout: &wgpu::BindGroupLayout,
    ) -> wgpu::RenderPipeline {
        let shader_source = Self::preprocess_visibility_write_shader(device);
        let shader = crate::core::shader_registry::create_labeled_shader_module(
            device,
            "terrain_visbuffer_write.shader",
            &shader_source,
        );
        let pipeline_layout =
            device.layout_for("terrain.visbuffer.write.pipeline_layout", bind_group_layout);
        crate::core::shader_registry::with_error_scope(
            device,
            "terrain.visbuffer.write.pipeline",
            || {
                crate::core::shader_registry::create_render_pipeline_scoped(
                    device,
                    &terrain_pipeline(
                        "terrain.visbuffer.write.pipeline",
                        &pipeline_layout,
                        descriptor::vertex_stage(
                            &shader,
                            "vs_clipmap_main",
                            &clipmap_vertex_buffers(),
                        ),
                        descriptor::fragment_stage(
                            &shader,
                            "fs_visibility",
                            &[Some(wgpu::TextureFormat::R32Uint.into())],
                        ),
                        1,
                        TerrainDepth::Write,
                    ),
                )
            },
        )
    }

    pub(super) fn create_clipmap_visibility_resolve_pipeline(
        device: &wgpu::Device,
        layouts: TerrainLayouts<'_>,
        visibility_resolve_bind_group_layout: &wgpu::BindGroupLayout,
        color_format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        let shader_source = Self::preprocess_visibility_resolve_shader(device);
        let shader = crate::core::shader_registry::create_labeled_shader_module(
            device,
            "terrain_visbuffer_resolve.shader",
            &shader_source,
        );
        let pipeline_layout = device.create_pipeline_layout(&descriptor::pipeline_layout(
            "terrain.visbuffer.resolve.pipeline_layout",
            &with_extra_group(layouts, visibility_resolve_bind_group_layout),
        ));
        crate::core::shader_registry::with_error_scope(
            device,
            "terrain.visbuffer.resolve.pipeline",
            || {
                crate::core::shader_registry::create_render_pipeline_scoped(
                    device,
                    &terrain_pipeline(
                        "terrain.visbuffer.resolve.pipeline",
                        &pipeline_layout,
                        wgpu::VertexState {
                            module: &shader,
                            entry_point: "vs_clipmap_main",
                            buffers: &clipmap_vertex_buffers(),
                        },
                        wgpu::FragmentState {
                            module: &shader,
                            entry_point: "fs_visibility_geometry",
                            targets: &[Some(color_format.into())],
                        },
                        1,
                        TerrainDepth::Equal,
                    ),
                )
            },
        )
    }

    blit_pipelines! {
        pub(super) create_blit_pipeline {
            pipeline: "terrain.blit.pipeline",
            shader: "terrain.blit.shader",
            source: BLIT_SHADER,
            depth: None,
        }
    }

    pub(super) fn create_media_tonemap_pipeline(
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
    ) -> (
        wgpu::BindGroupLayout,
        wgpu::RenderPipeline,
        wgpu::Sampler,
        wgpu::Sampler,
    ) {
        use crate::core::gpu_types::{descriptor, layout};
        let bind_group_layout = layout::for_stage!(
            device, "nephele.media.tonemap.bind_group_layout", wgpu::ShaderStages::FRAGMENT;
            0 => unfilterable_texture_2d,
            1 => sampler(wgpu::SamplerBindingType::NonFiltering),
            2 => uniform,
            3 => filterable_texture(wgpu::TextureViewDimension::D3),
            4 => filtering_sampler,
        );
        let source = format!(
            "{}\n{}\n{}",
            include_str!("../../shaders/includes/determinism.wgsl"),
            include_str!("../../shaders/includes/tonemap_common.wgsl"),
            include_str!("../../shaders/postprocess_tonemap.wgsl"),
        );
        let shader = crate::core::shader_registry::create_labeled_shader_module(
            device,
            "nephele.media.tonemap.shader",
            &source,
        );
        let layout = device.layout_for("nephele.media.tonemap.pipeline_layout", &bind_group_layout);
        let pipeline = descriptor::fullscreen_main(
            device,
            "nephele.media.tonemap.pipeline",
            &layout,
            &shader,
            color_format,
        );
        let hdr_sampler = device.create_sampler(&descriptor::labeled_sampler(
            "nephele.media.tonemap.hdr_sampler",
        ));
        let lut_sampler = device.linear_sampler(
            "nephele.media.tonemap.lut_sampler",
            wgpu::FilterMode::Nearest,
        );
        (bind_group_layout, pipeline, hdr_sampler, lut_sampler)
    }

    blit_pipelines! {
        // This pass clears depth for the terrain scene and draws only color, so it needs a
        // depth-compatible pipeline that never overwrites the cleared depth buffer.
        pub(super) create_depth_blit_pipeline {
            pipeline: "terrain.blit.depth.pipeline",
            shader: "terrain.blit.depth.shader",
            source: BLIT_SHADER,
            depth: Some(descriptor::depth_test(TERRAIN_DEPTH_FORMAT, false, wgpu::CompareFunction::Always)),
        }
        #[cfg(feature = "enable-globe")]
        pub(in crate::terrain::renderer) create_orbis_globe_background_pipeline {
            pipeline: "orbis.globe.background.pipeline",
            shader: "orbis.globe.background.shader",
            source: crate::shader_sources::orbis_globe_background(),
            depth: None,
        }
        pub(super) create_aether_depth_blit_pipeline {
            pipeline: "terrain.aether.blit.depth.pipeline",
            shader: "terrain.aether.blit.shader",
            source: &crate::shader_sources::aether_blit(),
            depth: Some(descriptor::depth_test(TERRAIN_DEPTH_FORMAT, false, wgpu::CompareFunction::Always)),
        }
        pub(super) create_normal_blit_pipeline {
            pipeline: "terrain.blit.normal.pipeline",
            shader: "terrain.blit.normal.shader",
            source: concat!(
                include_str!("../../shaders/includes/terrain_blit.wgsl"),
                include_str!("../../shaders/terrain_normal_blit.wgsl"),
            ),
            depth: None,
        }
    }

    /// M1: Create AOV-enabled render pipeline with multiple render targets
    /// This pipeline outputs to 4 color targets: beauty, albedo, normal, depth.
    /// VERITAS: with `include_source_id` a 5th `R32Uint` target carries the
    /// per-pixel VT source-id map (requires sample_count == 1 — R32Uint is
    /// not multisample-capable).
    pub(super) fn create_aov_render_pipeline(
        device: &wgpu::Device,
        layouts: TerrainLayouts<'_>,
        key: AovPipelineKey,
    ) -> Result<super::aov::CachedAovPipeline> {
        use crate::core::gpu_types::{descriptor, layout};
        let AovPipelineKey {
            shader,
            sample_count,
            color_format,
            output_mask,
            include_source_id,
            clipmap_geometry,
            categorical_history,
        } = key;
        let label = shader.aov_label(categorical_history);
        let mut shader_source = shader.specialize(Self::preprocess_terrain_shader(device, true))?;
        let history_layout = if categorical_history {
            anyhow::ensure!(
                device.limits().max_bind_groups >= 8,
                "categorical history requires terrain bind group 7"
            );
            shader_source = crate::shader_sources::with_terrain_categorical_history(shader_source)?;
            Some(device.bind_group_layout(
                "terrain.categorical_history",
                &[layout::uint_texture_2d(0, wgpu::ShaderStages::FRAGMENT)],
            ))
        } else {
            None
        };
        let shader = crate::core::shader_registry::create_labeled_shader_module(
            device,
            &label,
            &shader_source,
        );

        let groups;
        let layout_entries: &[_] = if let Some(history) = history_layout.as_ref() {
            groups = with_extra_group(layouts, history);
            &groups
        } else {
            &layouts
        };
        let pipeline_layout =
            device.pipeline_layout("terrain_pbr_pom.aov.pipeline_layout", layout_entries);

        // M1: AOV pipeline with beauty plus only the requested auxiliary
        // targets. `None` preserves WGSL location numbering without allocating,
        // clearing, writing, or resolving an unused RGBA16F texture.
        let mut targets = vec![Some(color_format.into())];
        targets.extend(
            [
                super::aov::AOV_ALBEDO_BIT,
                super::aov::AOV_NORMAL_BIT,
                super::aov::AOV_DEPTH_BIT,
            ]
            .map(|bit| (output_mask & bit != 0).then_some(wgpu::TextureFormat::Rgba16Float.into())),
        );
        apply_if!(include_source_id =>
            targets.push(Some(wgpu::ColorTargetState::from(wgpu::TextureFormat::R32Uint,))));
        let buffers = clipmap_vertex_buffers();
        let vertex = terrain_vertex(&shader, clipmap_geometry, &buffers);
        let pipeline_label = select_value!(clipmap_geometry =>
            "terrain_pbr_pom.aov.clipmap.pipeline"; otherwise "terrain_pbr_pom.aov.pipeline");
        let pipeline = crate::core::shader_registry::try_create_render_pipeline_scoped(
            device,
            &terrain_pipeline(
                pipeline_label,
                &pipeline_layout,
                vertex,
                descriptor::fragment_stage(&shader, "fs_aov_main", &targets),
                sample_count,
                TerrainDepth::Write,
            ),
        )?;
        Ok(super::aov::CachedAovPipeline { key, pipeline, label })
    }
}

impl TerrainScene {
    pub(super) fn create_concordia_pipeline(
        &self,
        params: &crate::terrain::render_params::TerrainRenderParams,
        frame_layout: &wgpu::BindGroupLayout,
    ) -> Result<wgpu::RenderPipeline> {
        let device = self.device.as_ref();
        let source = super::interactive::shaders::terrain_source(
            super::virtual_texture::bindless_bc_supported(device),
        )?;
        let shader = crate::core::shader_registry::create_labeled_shader_module(
            device,
            "concordia.geometry.shader",
            &source,
        );
        let light = lock_resource(&self.light_buffer, "light buffer mutex poisoned")?;
        let groups = with_extra_group(
            self.terrain_layouts(light.bind_group_layout()),
            frame_layout,
        );
        let layout = device.pipeline_layout("concordia.geometry.layout", &groups);
        let buffers = clipmap_vertex_buffers();
        let clipmap = is_clipmap_camera_mode(&params.camera_mode);
        Ok(crate::core::shader_registry::with_error_scope(
            device,
            "concordia.geometry.pipeline",
            || {
                crate::core::shader_registry::create_render_pipeline_scoped(
                    device,
                    &terrain_pipeline(
                        "concordia.geometry.pipeline",
                        &layout,
                        terrain_vertex(&shader, clipmap, &buffers),
                        descriptor::fragment_stage(
                            &shader,
                            "fs_concordia",
                            &crate::core::gbuffer::GBuffer::geometry_targets(
                                wgpu::TextureFormat::Rgba16Float,
                            ),
                        ),
                        1,
                        TerrainDepth::Write,
                    ),
                )
            },
        ))
    }
}

/// Production sources of the shader labels that committed recipe certificates
/// record, assembled without a device. A label lists every source a supported
/// adapter can compile: the bindless and single-atlas variants of the terrain
/// modules. The release drift check compares their hashes with the committed
/// certificates before any physical acceptance starts.
pub(crate) fn certificate_shader_sources() -> Result<Vec<(&'static str, Vec<String>)>> {
    use crate::core::taa::{TaaRenderer, SHARED_SHADER_LABEL};

    let variants = |include_aov_depth: bool| -> Vec<String> {
        [true, false]
            .into_iter()
            .map(|bindless| TerrainScene::assemble_terrain_source(bindless, include_aov_depth, false))
            .collect()
    };
    let general = variants(false)
        .into_iter()
        .map(|source| ForwardShader::General.specialize(source))
        .collect::<Result<Vec<_>>>()?;
    Ok(vec![
        (ForwardShader::General.label(), general),
        ("terrain_pbr_pom.clipmap.shader", variants(false)),
        (super::aov::AOV_SHADER_LABELS[0], variants(true)),
        ("terrain.shadow_depth.shader", vec![crate::shader_sources::terrain_shadow_depth()]),
        ("ibl.precompute.shader.equirect", vec![crate::shader_sources::ibl_equirect()]),
        ("ibl.precompute.shader.prefilter", vec![crate::shader_sources::ibl_prefilter()]),
        ("ibl.precompute.shader.brdf", vec![crate::shader_sources::ibl_brdf()]),
        (
            "concordia.geometry.shader",
            [true, false]
                .into_iter()
                .map(super::interactive::shaders::terrain_source)
                .collect::<Result<Vec<_>>>()?,
        ),
        (SHARED_SHADER_LABEL, vec![TaaRenderer::shared_geometry_source()?]),
        ("concordia.atmosphere.shader", vec![super::interactive::shaders::atmosphere_source()?]),
        (
            "concordia.compose.shader",
            vec![include_str!("../../shaders/concordia_compose.wgsl").to_string()],
        ),
    ])
}

#[cfg(test)]
mod forward_shader_tests {
    use super::{ForwardShader, ShadowTechnique, TerrainScene};

    #[test]
    fn terrain_pipeline_use_records_atlas_fallback_in_each_capture() {
        use crate::core::degradation::{begin_degradation_capture, finish_degradation_capture};
        use wgpu::Features;

        let label = ForwardShader::General.label();
        let fallback = Features::TEXTURE_COMPRESSION_BC;
        for _ in 0..2 {
            begin_degradation_capture();
            TerrainScene::record_terrain_pipeline_use(fallback, label);
            let captured = finish_degradation_capture();
            assert_eq!(captured.len(), 1);
            assert_eq!(captured[0].kind, "rendering_fallback");
            assert_eq!(captured[0].name, "terrain_vt_bindless_atlas");
        }

        let bindless = fallback
            | Features::TEXTURE_BINDING_ARRAY
            | Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING;
        begin_degradation_capture();
        TerrainScene::record_terrain_pipeline_use(bindless, label);
        assert!(finish_degradation_capture().is_empty());
    }

    #[test]
    fn aov_variants_keep_distinct_shader_identities() {
        let local = ForwardShader::Local(Some(ShadowTechnique::PCF));
        let other = ForwardShader::Local(None);
        assert_eq!(ForwardShader::General.aov_label(false), "terrain_pbr_pom.aov.shader");
        assert_ne!(local.aov_label(false), local.label());
        assert_ne!(local.aov_label(false), local.aov_label(true));
        assert_ne!(local.aov_label(false), other.aov_label(false));
        for bindless in [true, false] {
            let source = super::TerrainScene::assemble_terrain_source(bindless, true, false);
            let specialized = local.specialize(source).unwrap();
            assert!(specialized.contains("fn fs_aov_main("));
            assert!(!specialized.contains("height_pages.header.enabled"));
            crate::shader_sources::assert_valid_wgsl(&specialized);
        }
    }

    #[test]
    fn local_shadow_variants_validate_for_both_material_atlases() {
        use ShadowTechnique::*;
        for source in [
            crate::shader_sources::terrain(),
            crate::shader_sources::terrain_bindless(),
        ] {
            assert_eq!(
                ForwardShader::General.specialize(source.clone()).unwrap(),
                source
            );
            for filter in [
                None,
                Some(Hard),
                Some(PCF),
                Some(PCSS),
                Some(VSM),
                Some(EVSM),
                Some(MSM),
            ] {
                let shader = ForwardShader::Local(filter);
                let local = shader.specialize(source.clone()).unwrap();
                if let Some(filter) = filter {
                    assert!(local.contains(&format!("let technique = {}u;", filter.as_u32())));
                    assert!(!local.contains("let technique = csm_uniforms.technique;"));
                } else {
                    assert!(!local.contains(
                        "return csm_uniforms.cascade_count != 0u && !orbis_globe_active();"
                    ));
                }
                let module = naga::front::wgsl::parse_str(&local).expect("local terrain WGSL");
                naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .expect("valid local terrain pipeline");
            }
        }
    }
}
