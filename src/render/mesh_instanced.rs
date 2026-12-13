// src/render/mesh_instanced.rs
// GPU instanced mesh renderer (feature-gated by enable-gpu-instancing)

use crate::core::{gpu_types::{DeviceSetup as _, QueueUpload as _, binding}, error::RenderResult};
#[cfg(all(test, feature = "enable-gpu-instancing"))]
use crate::core::resource_tracker::{tracked_create_buffer, tracked_create_texture};
use crate::core::resource_tracker::{
    tracked_create_unmapped_buffer, tracked_empty_uniform_buffer,
    StorageBufferUsage, TrackedBuffer, TrackedTexture,
};
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use std::cell::Cell;
use wgpu::{
    BindGroup, BindGroupLayout, Buffer, BufferUsages, ColorTargetState,
    ColorWrites, Device, FragmentState, IndexFormat, PrimitiveState, Queue, RenderPass,
    RenderPipeline, RenderPipelineDescriptor, ShaderStages, TextureFormat,
};

const DRAW_BATCH_UNIFORM_SLOT_COUNT: usize = 512;
const FALLBACK_CSM_UNIFORM_BYTES: usize = 864;

settings_with_defaults! {
    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct ScatterBatchUniforms {
        view: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d(),
        proj: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d(),
        color: [f32; 4] = [1.0, 1.0, 1.0, 1.0],
        light_dir_ws: [f32; 4] = [0.0, -1.0, 0.0, 1.0], // xyz + intensity
        wind_phase: [f32; 4] = [0.0; 4],
        wind_vec_bounds: [f32; 4] = [0.0; 4],
        wind_bend_fade: [f32; 4] = [0.0; 4],
        terrain_blend: [f32; 4] = [0.0, 0.75, 2.5, 0.0],
        terrain_contact: [f32; 4] = [0.0, 3.0, 0.35, 0.65],
        identity: [u32; 4] = [0; 4],
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct TerrainContextUniforms {
    world_to_uv_scale_bias: [f32; 4],
    height_to_world: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct VertexPN {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

pub struct TerrainBlendContext<'a> {
    pub heightmap_view: &'a wgpu::TextureView,
    pub world_to_uv_scale_bias: [f32; 4],
    /// Height scale, height bias, Z-up flag (0 = viewer Y-up, 1 = offscreen Z-up), padding.
    pub height_to_world: [f32; 4],
}

pub struct MeshInstancedRenderer {
    #[cfg(all(feature = "enable-pbr", feature = "enable-tbn"))]
    pbr: Option<crate::pipeline::pbr::PbrPipelineWithShadows>,
    #[cfg(all(feature = "enable-pbr", feature = "enable-tbn"))]
    pbr_target: (TextureFormat, u32, Option<TextureFormat>),
    pipeline: RenderPipeline,
    shadow_pipeline: Option<RenderPipeline>,
    shader_label: &'static str,
    uniforms: ScatterBatchUniforms,
    uniforms_buf: TrackedBuffer,
    bind_group: BindGroup,
    shadow_bind_group: BindGroup,
    terrain_context: TerrainContextUniforms,
    terrain_context_buf: TrackedBuffer,
    terrain_bind_group_layout: BindGroupLayout,
    terrain_bind_group: BindGroup,
    _terrain_fallback_height_texture: TrackedTexture,
    terrain_fallback_height_view: wgpu::TextureView,
    per_draw_uniforms: Vec<TrackedBuffer>,
    per_draw_bind_groups: Vec<BindGroup>,
    per_draw_cursor: Cell<usize>,
    shadow_per_draw_uniforms: Vec<TrackedBuffer>,
    shadow_per_draw_bind_groups: Vec<BindGroup>,
    shadow_per_draw_cursor: Cell<usize>,
    vbuf: Option<TrackedBuffer>,
    ibuf: Option<TrackedBuffer>,
    instbuf: Option<TrackedBuffer>,
    index_count: u32,
    instance_capacity: usize,
}

impl MeshInstancedRenderer {
    pub fn new(
        device: &Device,
        color_format: TextureFormat,
        depth_format: Option<TextureFormat>,
    ) -> RenderResult<Self> {
        Self::new_with_sample_count(device, color_format, depth_format, 1)
    }

    pub fn new_with_sample_count(
        device: &Device,
        color_format: TextureFormat,
        depth_format: Option<TextureFormat>,
        sample_count: u32,
    ) -> RenderResult<Self> {
        Self::new_with_depth_state(
            device,
            color_format,
            depth_format,
            sample_count,
            wgpu::CompareFunction::Less,
            true,
        )
    }

    pub fn new_with_depth_state(
        device: &Device,
        color_format: TextureFormat,
        depth_format: Option<TextureFormat>,
        sample_count: u32,
        depth_compare: wgpu::CompareFunction,
        depth_write_enabled: bool,
    ) -> RenderResult<Self> {
        Self::new_with_depth_state_and_shadow_layout(
            device,
            color_format,
            depth_format,
            sample_count,
            depth_compare,
            depth_write_enabled,
            None,
        )
    }

    pub fn new_with_depth_state_and_shadow_layout(
        device: &Device,
        color_format: TextureFormat,
        depth_format: Option<TextureFormat>,
        sample_count: u32,
        depth_compare: wgpu::CompareFunction,
        depth_write_enabled: bool,
        shadow_bind_group_layout: Option<&BindGroupLayout>,
    ) -> RenderResult<Self> {
        Self::new_with_frame_layout(
            device,
            color_format,
            depth_format,
            sample_count,
            depth_compare,
            depth_write_enabled,
            shadow_bind_group_layout,
            None,
            false,
        )
    }

    #[cfg(feature = "extension-module")]
    pub(crate) fn new_concordia(
        device: &Device,
        shadow_layout: &BindGroupLayout,
        frame_layout: &BindGroupLayout,
    ) -> RenderResult<Self> {
        Self::new_with_frame_layout(
            device,
            TextureFormat::Rgba16Float,
            Some(TextureFormat::Depth32Float),
            1,
            wgpu::CompareFunction::LessEqual,
            true,
            Some(shadow_layout),
            Some(frame_layout),
            false,
        )
    }

    /// Optional C01 batch identity, co-written with the visible beauty fragment.
    pub(crate) fn new_with_identity_output(
        device: &Device,
        color_format: TextureFormat,
        depth_format: Option<TextureFormat>,
        sample_count: u32,
        depth_compare: wgpu::CompareFunction,
        depth_write_enabled: bool,
        shadow_bind_group_layout: Option<&BindGroupLayout>,
        identity_output: bool,
    ) -> RenderResult<Self> {
        Self::new_with_frame_layout(
            device, color_format, depth_format, sample_count, depth_compare,
            depth_write_enabled, shadow_bind_group_layout, None, identity_output,
        )
    }

    fn new_with_frame_layout(
        device: &Device,
        color_format: TextureFormat,
        depth_format: Option<TextureFormat>,
        sample_count: u32,
        depth_compare: wgpu::CompareFunction,
        depth_write_enabled: bool,
        shadow_bind_group_layout: Option<&BindGroupLayout>,
        frame_layout: Option<&BindGroupLayout>,
        identity_output: bool,
    ) -> RenderResult<Self> {
        use crate::core::gpu_types::layout;
        #[cfg(feature = "extension-module")]
        let concordia_source;
        let source = if frame_layout.is_some() {
            #[cfg(feature = "extension-module")]
            {
                concordia_source = crate::terrain::renderer::interactive::shaders::scatter_source()
                    .map_err(|error| crate::core::error::RenderError::Render(error.to_string()))?;
                concordia_source.as_str()
            }
            #[cfg(not(feature = "extension-module"))]
            {
                return Err(crate::core::error::RenderError::render(
                    "shared terrain GBuffer requires extension-module",
                ));
            }
        } else {
            include_str!("../shaders/mesh_instanced.wgsl")
        };
        let shader_label = select_value!(frame_layout.is_some() =>
            "concordia.scatter.shader"; otherwise "mesh_instanced_shader");
        let shader = device.registered_shader(shader_label, source);

        let bind_group_layout = device.bind_group_layout(
            "mesh_instanced_bgl", &[layout::uniform(0, ShaderStages::VERTEX | ShaderStages::FRAGMENT)],
        );

        let terrain_bind_group_layout =
            layout::for_stage!(device, "mesh_instanced_terrain_bgl", ShaderStages::FRAGMENT;
                0 => uniform, 1 => unfilterable_texture_2d,
            );

        let owned_shadow_bind_group_layout;
        let shadow_bind_group_layout = value_or!(
            shadow_bind_group_layout, layout => {
                owned_shadow_bind_group_layout =
                    Self::create_fallback_shadow_bind_group_layout(device);
                &owned_shadow_bind_group_layout
            },
        );
        let shadow_bind_group =
            Self::create_fallback_shadow_bind_group(device, shadow_bind_group_layout)?;

        let mut layouts = vec![
            &bind_group_layout,
            &terrain_bind_group_layout,
            shadow_bind_group_layout,
        ];
        apply_if!(let Some(frame) = frame_layout => layouts.push(frame));
        let mut targets = if frame_layout.is_some() {
            crate::core::gbuffer::GBuffer::geometry_targets(color_format).to_vec()
        } else {
            vec![Some(ColorTargetState {
                format: color_format,
                blend: if color_format == TextureFormat::Rgba32Float {
                    None
                } else {
                    Some(wgpu::BlendState::ALPHA_BLENDING)
                },
                write_mask: ColorWrites::ALL,
            })]
        };
        let pipeline_layout = device.pipeline_layout("mesh_instanced_pl", &layouts);
        let shadow_pipeline_layout = device.layout_for("mesh_instanced_shadow_pl", &bind_group_layout);

        let mesh_layouts =
            crate::mesh::instanced_vertex_layouts(std::mem::size_of::<VertexPN>() as u64);

        apply_if!(identity_output => targets.push(Some(ColorTargetState::from(TextureFormat::R32Uint))));
        let pipeline = crate::core::shader_registry::create_render_pipeline_scoped(
            device,
            &RenderPipelineDescriptor {
                label: Some("mesh_instanced_pipeline"),
                layout: Some(&pipeline_layout),
                vertex: crate::core::gpu_types::descriptor::vertex_stage(
                    &shader, "vs_main", &mesh_layouts,
                ),
                primitive: PrimitiveState::default(),
                depth_stencil: depth_format.map(|df| crate::core::gpu_types::descriptor::depth_test(
                    df, depth_write_enabled, depth_compare,
                )),
                multisample: wgpu::MultisampleState {
                    count: sample_count.max(1),
                    ..Default::default()
                },
                fragment: Some(FragmentState {
                    module: &shader,
                    entry_point: select_value! {
                        frame_layout.is_some() => "fs_concordia",
                        identity_output => "fs_main_with_identity";
                        otherwise "fs_main",
                    },
                    targets: &targets,
                }),
                multiview: None,
            },
        );
        let shadow_pipeline = depth_format.map(|df| {
            crate::core::shader_registry::create_render_pipeline_scoped(
                device,
                &RenderPipelineDescriptor {
                    label: Some("mesh_instanced_shadow_pipeline"),
                    layout: Some(&shadow_pipeline_layout),
                    vertex: crate::core::gpu_types::descriptor::vertex_stage(
                        &shader, "vs_shadow", &mesh_layouts,
                    ),
                    primitive: PrimitiveState::default(),
                    depth_stencil: Some(crate::core::gpu_types::descriptor::depth_test(
                        df, true, wgpu::CompareFunction::LessEqual,
                    )),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: None,
                    multiview: None,
                },
            )
        });

        let uniforms = ScatterBatchUniforms::default();
        let uniforms_buf = tracked_empty_uniform_buffer::<ScatterBatchUniforms>(
            device,
            "mesh_instanced_uniforms",
        )?;
        let bind_group =
            device.bind_buffers("mesh_instanced_bg", &bind_group_layout, [(0, &uniforms_buf)]);

        let terrain_context = TerrainContextUniforms::default();
        let terrain_context_buf = tracked_empty_uniform_buffer::<TerrainContextUniforms>(
            device,
            "mesh_instanced_terrain_uniforms",
        )?;
        let terrain_fallback_height_texture = device.tracked_sampled_upload(
            "mesh_instanced_terrain_fallback", [1, 1], wgpu::TextureFormat::R32Float,
        )?;
        let terrain_fallback_height_view =
            terrain_fallback_height_texture.default_view();
        let terrain_bind_group = binding::group!(
            device, "mesh_instanced_terrain_bg", &terrain_bind_group_layout;
            buffer 0 => terrain_context_buf, texture 1 => &terrain_fallback_height_view,
        );

        let mut per_draw_uniforms = Vec::with_capacity(DRAW_BATCH_UNIFORM_SLOT_COUNT);
        let mut per_draw_bind_groups = Vec::with_capacity(DRAW_BATCH_UNIFORM_SLOT_COUNT);
        for _ in 0..DRAW_BATCH_UNIFORM_SLOT_COUNT {
            let uniforms_buf = tracked_empty_uniform_buffer::<ScatterBatchUniforms>(
                device,
                "mesh_instanced_draw_uniforms",
            )?;
            let bind_group = device.bind_group(
                "mesh_instanced_draw_bg", &bind_group_layout, &binding::buffers([(0, &uniforms_buf)]),
            );
            per_draw_uniforms.push(uniforms_buf);
            per_draw_bind_groups.push(bind_group);
        }
        let mut shadow_per_draw_uniforms = Vec::with_capacity(DRAW_BATCH_UNIFORM_SLOT_COUNT);
        let mut shadow_per_draw_bind_groups = Vec::with_capacity(DRAW_BATCH_UNIFORM_SLOT_COUNT);
        for _ in 0..DRAW_BATCH_UNIFORM_SLOT_COUNT {
            let uniforms_buf = tracked_empty_uniform_buffer::<ScatterBatchUniforms>(
                device,
                "mesh_instanced_shadow_draw_uniforms",
            )?;
            let bind_group = device.bind_buffers(
                "mesh_instanced_shadow_draw_bg", &bind_group_layout,
                [(0, &uniforms_buf)],
            );
            shadow_per_draw_uniforms.push(uniforms_buf);
            shadow_per_draw_bind_groups.push(bind_group);
        }

        Ok(record_fields! { Self;
            (fields
                #[cfg(all(feature = "enable-pbr", feature = "enable-tbn"))]
                pbr: None,
                #[cfg(all(feature = "enable-pbr", feature = "enable-tbn"))]
                pbr_target: (color_format, sample_count, depth_format),
                pipeline,
                shadow_pipeline,
                shader_label,
                uniforms,
                uniforms_buf,
                bind_group,
                shadow_bind_group,
                terrain_context,
                terrain_context_buf,
                terrain_bind_group_layout,
                terrain_bind_group,
                _terrain_fallback_height_texture: terrain_fallback_height_texture,
                terrain_fallback_height_view,
                per_draw_uniforms,
                per_draw_bind_groups,
                per_draw_cursor: Cell::new(0),
                shadow_per_draw_uniforms,
                shadow_per_draw_bind_groups,
                shadow_per_draw_cursor: Cell::new(0),
            )
            (value None; vbuf, ibuf, instbuf)
            (value 0; index_count, instance_capacity)
        })
    }

    fn create_fallback_shadow_bind_group_layout(device: &Device) -> BindGroupLayout {
        use crate::core::gpu_types::layout;
        layout::for_stage!(device, "mesh_instanced.shadow_fallback_bgl", ShaderStages::FRAGMENT;
            0 => buffer(wgpu::BufferBindingType::Storage { read_only: true }),
            1 => depth_texture(wgpu::TextureViewDimension::D2Array),
            2 => sampler(wgpu::SamplerBindingType::Comparison),
            3 => filterable_texture(wgpu::TextureViewDimension::D2Array),
            4 => filtering_sampler,
        )
    }

    fn create_fallback_shadow_bind_group(
        device: &Device,
        layout: &BindGroupLayout,
    ) -> RenderResult<BindGroup> {
        use crate::core::gpu_types::descriptor;
        let csm_zeroes = [0u8; FALLBACK_CSM_UNIFORM_BYTES];
        let csm_buffer = StorageBufferUsage::NO_COPY
            .initialize(device, "mesh_instanced.shadow_fallback_csm", &csm_zeroes)?;
        let shadow_maps = device.tracked_sampled_texture(
            "mesh_instanced.shadow_fallback_maps", [1, 1], wgpu::TextureFormat::Depth32Float,
        )?;
        let shadow_view = shadow_maps.create_view(&wgpu::TextureViewDescriptor {
            label: Some("mesh_instanced.shadow_fallback_maps_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(1),
            ..Default::default()
        });
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mesh_instanced.shadow_fallback_sampler"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let moment_maps = device.tracked_sampled_texture(
            "mesh_instanced.shadow_fallback_moments", [1, 1], wgpu::TextureFormat::Rgba16Float,
        )?;
        let moment_view = moment_maps.create_view(&wgpu::TextureViewDescriptor {
            label: Some("mesh_instanced.shadow_fallback_moments_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(1),
            ..Default::default()
        });
        let moment_sampler = device.create_sampler(&descriptor::labeled_sampler("mesh_instanced.shadow_fallback_moment_sampler"));
        Ok(device.bind_group("mesh_instanced.shadow_fallback_bg", layout, &[
            binding::resource(0, csm_buffer.as_entire_binding()),
            binding::texture(1, &shadow_view),
            binding::sampler(2, &shadow_sampler),
            binding::texture(3, &moment_view),
            binding::sampler(4, &moment_sampler),
        ]))
    }

    #[cfg(all(feature = "enable-pbr", feature = "enable-tbn"))]
    pub fn enable_pbr(
        &mut self,
        device: &Device,
        queue: &Queue,
        material: crate::core::material::PbrMaterial,
        environment: [f32; 3],
        sun_color: [f32; 3],
    ) -> RenderResult<()> {
        use crate::core::error::RenderError;
        reject_if! {
            via RenderError::Render;
            self.pbr_target.1 != 1 || self.pbr_target.2 != Some(TextureFormat::Depth32Float) =>
                "PBR meshes require a single-sample Depth32Float target".into(),
            material.texture_flags != 0
                || !material
                    .base_color
                    .iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
                || !material.roughness.is_finite()
                || !(0.0..=1.0).contains(&material.roughness)
                || !material.metallic.is_finite()
                || !(0.0..=1.0).contains(&material.metallic)
                || !environment
                    .iter()
                    .chain(sun_color.iter())
                    .all(|v| v.is_finite() && *v >= 0.0) =>
                "PBR meshes require finite solid materials and nonnegative lighting".into(),
        }
        let mut pbr =
            crate::pipeline::pbr::PbrPipelineWithShadows::new(device, queue, material, true)?;
        let sampler = crate::pipeline::pbr::create_pbr_sampler(device);
        pbr.ensure_material_bind_group(device, queue, &sampler)?;
        pbr.set_environment_map(device, queue, &environment, 1, 1)?;
        pbr.set_brdf_index(queue, 4);
        pbr.lighting_uniforms.light_color = sun_color;
        pbr.lighting_uniforms.ibl_intensity = 1.0;
        pbr.ensure_instanced_pipeline(device, self.pbr_target.0);
        let shadow = pbr.shadow_manager.as_mut().unwrap().renderer_mut();
        shadow.uniforms.cascade_count = 0;
        shadow.upload_uniforms(queue);
        self.pbr = Some(pbr);
        Ok(())
    }

    #[cfg(all(feature = "enable-pbr", feature = "enable-tbn"))]
    pub fn pbr_pipeline_mut(
        &mut self,
    ) -> Option<&mut crate::pipeline::pbr::PbrPipelineWithShadows> {
        self.pbr.as_mut()
    }

    pub fn set_view_proj(&mut self, view: Mat4, proj: Mat4) {
        self.uniforms.view = view.to_cols_array_2d();
        self.uniforms.proj = proj.to_cols_array_2d();
    }
    pub fn set_color(&mut self, color: [f32; 4]) {
        self.uniforms.color = color;
    }
    pub fn set_light(&mut self, dir: [f32; 3], intensity: f32) {
        self.uniforms.light_dir_ws = [dir[0], dir[1], dir[2], intensity.max(0.0)];
    }
    pub fn upload_uniforms(&self, queue: &Queue) {
        queue.write_buffer(&self.uniforms_buf, 0, bytemuck::bytes_of(&self.uniforms));
    }

    pub fn set_terrain_context(
        &mut self,
        device: &Device,
        queue: &Queue,
        context: Option<TerrainBlendContext<'_>>,
    ) {
        let (terrain_context, heightmap_view) = match context {
            Some(context) => (
                TerrainContextUniforms {
                    world_to_uv_scale_bias: context.world_to_uv_scale_bias,
                    height_to_world: context.height_to_world,
                },
                context.heightmap_view,
            ),
            None => (
                TerrainContextUniforms::default(),
                &self.terrain_fallback_height_view,
            ),
        };

        self.terrain_context = terrain_context;
        queue.write_value(&self.terrain_context_buf, &self.terrain_context);
        self.terrain_bind_group = binding::group!(
            device, "mesh_instanced_terrain_bg", &self.terrain_bind_group_layout;
            buffer 0 => self.terrain_context_buf, texture 1 => heightmap_view,
        );
    }

    pub fn reset_draw_batch_uniforms(&self) {
        self.per_draw_cursor.set(0);
    }

    pub fn reset_shadow_draw_batch_uniforms(&self) {
        self.shadow_per_draw_cursor.set(0);
    }

    pub fn render_shadow<'a>(
        &'a self,
        pass: &mut RenderPass<'a>,
        queue: &Queue,
        view_projection: Mat4,
        instance_count: u32,
    ) {
        if let (Some(vbuf), Some(ibuf), Some(instbuf)) = (&self.vbuf, &self.ibuf, &self.instbuf) {
            self.draw_shadow_batch_params(
                pass,
                queue,
                Mat4::IDENTITY,
                view_projection,
                vbuf,
                ibuf,
                instbuf,
                self.index_count,
                instance_count,
            );
        }
    }

    #[cfg(all(feature = "enable-pbr", feature = "enable-tbn"))]
    pub fn pbr_pipeline(&self) -> Option<&crate::pipeline::pbr::PbrPipelineWithShadows> {
        self.pbr.as_ref()
    }

    pub fn set_mesh(
        &mut self,
        device: &Device,
        queue: &Queue,
        vertices: &[VertexPN],
        indices: &[u32],
    ) -> RenderResult<()> {
        let vsize = (vertices.len() * std::mem::size_of::<VertexPN>()) as u64;
        let isize = (indices.len() * std::mem::size_of::<u32>()) as u64;
        repeat_calls! { bind [function tracked_create_unmapped_buffer; before (device) then (?)];
            vbuf => ("mesh_instanced_vbuf", vsize, BufferUsages::VERTEX | BufferUsages::COPY_DST),
            ibuf => ("mesh_instanced_ibuf", isize, BufferUsages::INDEX | BufferUsages::COPY_DST),
        };
        queue.write_slice(&vbuf, vertices);
        queue.write_slice(&ibuf, indices);
        self.vbuf = Some(vbuf);
        self.ibuf = Some(ibuf);
        self.index_count = indices.len() as u32;
        Ok(())
    }

    pub fn upload_instances_from_mat4(
        &mut self,
        device: &Device,
        queue: &Queue,
        transforms: &[Mat4],
    ) -> RenderResult<()> {
        return_if!(transforms.is_empty() => Ok(()));
        let needed = transforms.len();
        if needed > self.instance_capacity {
            let new_cap = (needed * 2).max(128);
            // 64 bytes per transform
            self.instbuf = Some(device.tracked_vertex_upload(
                "mesh_instanced_instance_buf", (new_cap * 64) as u64,
            )?);
            self.instance_capacity = new_cap;
        }
        let mut packed: Vec<f32> = Vec::with_capacity(needed * 16);
        for m in transforms {
            // Pack as column-major (Mat4 is column-major to_cols_array)
            let cols = m.to_cols_array();
            packed.extend_from_slice(&cols);
        }
        apply_if!(let Some(inst) = &self.instbuf => queue.write_slice(inst, &packed));
        Ok(())
    }

    pub fn upload_instances_from_rowmajor(
        &mut self,
        device: &Device,
        queue: &Queue,
        row_major_4x4: &[[f32; 16]],
    ) -> RenderResult<()> {
        return_if!(row_major_4x4.is_empty() => Ok(()));
        let needed = row_major_4x4.len();
        if needed > self.instance_capacity {
            let new_cap = (needed * 2).max(128);
            self.instbuf = Some(device.tracked_vertex_upload(
                "mesh_instanced_instance_buf", (new_cap * 64) as u64,
            )?);
            self.instance_capacity = new_cap;
        }
        // Convert row-major to column-major packing
        let mut packed: Vec<f32> = Vec::with_capacity(needed * 16);
        for r in row_major_4x4 {
            // r is row-major; convert to column-major by transposing
            let m = Mat4::from_cols_array(r).transpose();
            packed.extend_from_slice(&m.to_cols_array());
        }
        apply_if!(let Some(inst) = &self.instbuf => queue.write_slice(inst, &packed));
        Ok(())
    }

    pub fn render<'rp>(&'rp self, pass: &mut RenderPass<'rp>, queue: &Queue, instance_count: u32) {
        return_if!(self.index_count == 0);
        let_or! {
            Some(vbuf) = &self.vbuf => return,
            Some(ibuf) = &self.ibuf => return,
            Some(inst) = &self.instbuf => return,
        }
        #[cfg(all(feature = "enable-pbr", feature = "enable-tbn"))]
        if let Some(pbr) = &self.pbr {
            let view = Mat4::from_cols_array_2d(&self.uniforms.view);
            let projection = Mat4::from_cols_array_2d(&self.uniforms.proj);
            let scene = crate::pipeline::pbr::PbrSceneUniforms::from_matrices(
                Mat4::IDENTITY,
                view,
                projection,
            );
            let mut lighting = pbr.lighting_uniforms;
            lighting.camera_position = view.inverse().w_axis.truncate().to_array();
            lighting.light_direction = self.uniforms.light_dir_ws[..3].try_into().unwrap();
            lighting.light_intensity = self.uniforms.light_dir_ws[3];
            repeat_calls! { run [method queue => write_buffer];
                (&pbr.scene_uniform_buffer, 0, bytemuck::bytes_of(&scene)),
                (&pbr.lighting_uniform_buffer, 0, bytemuck::bytes_of(&lighting)),
            };
            pbr.bind_instanced(pass);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            pass.set_vertex_buffer(1, inst.slice(..));
            pass.set_index_buffer(ibuf.slice(..), IndexFormat::Uint32);
            pass.draw_indexed(0..self.index_count, 0, 0..instance_count);
            return;
        }
        crate::core::shader_registry::record_shader_use(self.shader_label);
        // Update uniforms
        queue.write_value(&self.uniforms_buf, &self.uniforms);

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_bind_group(1, &self.terrain_bind_group, &[]);
        pass.set_bind_group(2, &self.shadow_bind_group, &[]);
        pass.set_vertex_buffer(0, vbuf.slice(..));
        pass.set_vertex_buffer(1, inst.slice(..));
        pass.set_index_buffer(ibuf.slice(..), IndexFormat::Uint32);
        pass.draw_indexed(0..self.index_count, 0, 0..instance_count);
    }

    fn next_draw_batch_uniform_slot(&self) -> Option<usize> {
        let slot = self.per_draw_cursor.get();
        return_if!(slot >= self.per_draw_uniforms.len() => None);
        self.per_draw_cursor.set(slot + 1);
        Some(slot)
    }

    /// Draw a batch using explicit uniform parameters (no mutation of renderer state).
    ///
    /// Silently skips the draw if the per-draw uniform slot pool is exhausted.
    pub fn draw_batch_params<'rp>(
        &'rp self,
        _device: &Device,
        pass: &mut RenderPass<'rp>,
        queue: &Queue,
        view: Mat4,
        proj: Mat4,
        color: [f32; 4],
        light_dir: [f32; 3],
        light_intensity: f32,
        wind_phase: [f32; 4],
        wind_vec_bounds: [f32; 4],
        wind_bend_fade: [f32; 4],
        terrain_blend: [f32; 4],
        terrain_contact: [f32; 4],
        shadow_bind_group: Option<&'rp BindGroup>,
        vbuf: &'rp Buffer,
        ibuf: &'rp Buffer,
        instbuf: &'rp Buffer,
        index_count: u32,
        instance_count: u32,
    ) {
        self.draw_batch_params_with_identity(
            _device,
            pass,
            queue,
            view,
            proj,
            color,
            light_dir,
            light_intensity,
            wind_phase,
            wind_vec_bounds,
            wind_bend_fade,
            terrain_blend,
            terrain_contact,
            shadow_bind_group,
            vbuf,
            ibuf,
            instbuf,
            index_count,
            instance_count,
            [0; 4],
        );
    }

    pub(crate) fn draw_batch_params_with_identity<'rp>(
        &'rp self,
        _device: &Device,
        pass: &mut RenderPass<'rp>,
        queue: &Queue,
        view: Mat4,
        proj: Mat4,
        color: [f32; 4],
        light_dir: [f32; 3],
        light_intensity: f32,
        wind_phase: [f32; 4],
        wind_vec_bounds: [f32; 4],
        wind_bend_fade: [f32; 4],
        terrain_blend: [f32; 4],
        terrain_contact: [f32; 4],
        shadow_bind_group: Option<&'rp BindGroup>,
        vbuf: &'rp Buffer,
        ibuf: &'rp Buffer,
        instbuf: &'rp Buffer,
        index_count: u32,
        instance_count: u32,
        identity: [u32; 4],
    ) {
        return_if!(index_count == 0 || instance_count == 0);
        let Some(slot) = self.next_draw_batch_uniform_slot() else {
            static WARN_ONCE: std::sync::Once = std::sync::Once::new();
            WARN_ONCE.call_once(|| {
                eprintln!(
                    "[mesh_instanced] per-draw uniform slot pool exhausted ({} slots); \
                     excess draws will be skipped this frame",
                    DRAW_BATCH_UNIFORM_SLOT_COUNT
                );
            });
            return;
        };
        // Stage uniforms without mutating self
        let mut u = self.uniforms;
        u.view = view.to_cols_array_2d();
        u.proj = proj.to_cols_array_2d();
        u.color = color;
        u.light_dir_ws = crate::util::with_w(light_dir, light_intensity.max(0.0));
        assign_fields!(u; locals =>
            wind_phase, wind_vec_bounds, wind_bend_fade, terrain_blend, terrain_contact, identity,
        );
        queue.write_value(&self.per_draw_uniforms[slot], &u);

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.per_draw_bind_groups[slot], &[]);
        pass.set_bind_group(1, &self.terrain_bind_group, &[]);
        pass.set_bind_group(2, shadow_bind_group.unwrap_or(&self.shadow_bind_group), &[]);
        pass.set_vertex_buffer(0, vbuf.slice(..));
        pass.set_vertex_buffer(1, instbuf.slice(..));
        pass.set_index_buffer(ibuf.slice(..), IndexFormat::Uint32);
        pass.draw_indexed(0..index_count, 0, 0..instance_count);
    }

    pub fn draw_shadow_batch_params<'rp>(
        &'rp self,
        pass: &mut RenderPass<'rp>,
        queue: &Queue,
        view: Mat4,
        proj: Mat4,
        vbuf: &'rp Buffer,
        ibuf: &'rp Buffer,
        instbuf: &'rp Buffer,
        index_count: u32,
        instance_count: u32,
    ) {
        return_if!(index_count == 0 || instance_count == 0);
        let_or!(Some(pipeline) = &self.shadow_pipeline => return);
        let Some(slot) = self.next_shadow_draw_batch_uniform_slot() else {
            static WARN_ONCE: std::sync::Once = std::sync::Once::new();
            WARN_ONCE.call_once(|| {
                eprintln!(
                    "[mesh_instanced] shadow per-draw uniform slot pool exhausted ({} slots); \
                     excess shadow draws will be skipped this frame",
                    DRAW_BATCH_UNIFORM_SLOT_COUNT
                );
            });
            return;
        };
        let mut u = self.uniforms;
        u.view = view.to_cols_array_2d();
        u.proj = proj.to_cols_array_2d();
        queue.write_value(&self.shadow_per_draw_uniforms[slot], &u);

        crate::core::shader_registry::record_shader_use(self.shader_label);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.shadow_per_draw_bind_groups[slot], &[]);
        pass.set_vertex_buffer(0, vbuf.slice(..));
        pass.set_vertex_buffer(1, instbuf.slice(..));
        pass.set_index_buffer(ibuf.slice(..), IndexFormat::Uint32);
        pass.draw_indexed(0..index_count, 0, 0..instance_count);
    }

    fn next_shadow_draw_batch_uniform_slot(&self) -> Option<usize> {
        let slot = self.shadow_per_draw_cursor.get();
        return_if!(slot >= self.shadow_per_draw_uniforms.len() => None);
        self.shadow_per_draw_cursor.set(slot + 1);
        Some(slot)
    }
}

#[cfg(all(test, feature = "enable-gpu-instancing"))]
mod tests {
    use super::*;

    fn render_non_black_pixels<F>(device: &Device, queue: &Queue, draw: F) -> Option<usize>
    where
        F: FnOnce(&mut wgpu::CommandEncoder, &wgpu::TextureView, &wgpu::TextureView),
    {
        let width = 96u32;
        let height = 96u32;
        let color = tracked_create_texture(
            device,
            &wgpu::TextureDescriptor {
                label: Some("mesh_instanced.test.color"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
        )
        .expect("alloc");
        let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = tracked_create_texture(
            device,
            &wgpu::TextureDescriptor {
                label: Some("mesh_instanced.test.depth"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            },
        )
        .expect("alloc");
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let row_bytes = width * 4;
        let padded_bpr = crate::core::gpu::align_copy_bpr(row_bytes);
        let readback = tracked_create_buffer(
            device,
            &wgpu::BufferDescriptor {
                label: Some("mesh_instanced.test.readback"),
                size: (padded_bpr * height) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            },
        )
        .expect("alloc");

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mesh_instanced.test.encoder"),
        });
        draw(&mut encoder, &color_view, &depth_view);
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &color,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &readback,
                layout: wgpu::ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        crate::core::gpu::wait_for_device_idle(&device);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        crate::core::gpu::wait_for_device_idle(&device);
        rx.recv().ok()?.ok()?;

        let data = slice.get_mapped_range();
        let row_bytes = row_bytes as usize;
        let padded_bpr = padded_bpr as usize;
        let mut non_black = 0usize;
        for y in 0..height as usize {
            let row = &data[(y * padded_bpr)..(y * padded_bpr + row_bytes)];
            non_black += row
                .chunks_exact(4)
                .filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
                .count();
        }
        drop(data);
        readback.unmap();
        Some(non_black)
    }

    #[test]
    fn draw_batch_params_renders_pixels() {
        let Some((device, queue)) = crate::core::gpu::create_device_and_queue_for_test() else {
            return;
        };

        let vertices = [
            VertexPN {
                position: [-0.5, -0.5, 0.0],
                normal: [0.0, 0.0, 1.0],
            },
            VertexPN {
                position: [0.5, -0.5, 0.0],
                normal: [0.0, 0.0, 1.0],
            },
            VertexPN {
                position: [0.0, 0.5, 0.0],
                normal: [0.0, 0.0, 1.0],
            },
        ];
        let indices = [0u32, 1, 2];
        let instance = [[
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ]];
        let view = Mat4::look_at_rh(
            glam::Vec3::new(0.0, 0.0, 2.0),
            glam::Vec3::ZERO,
            glam::Vec3::Y,
        );
        let proj = crate::camera::perspective_wgpu(45.0f32.to_radians(), 1.0, 0.1, 10.0);
        let color = [0.9, 0.3, 0.2, 1.0];
        let light_dir = [0.0, 0.0, -1.0];
        let light_intensity = 1.0;

        let mut shared_renderer = MeshInstancedRenderer::new(
            &device,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            Some(wgpu::TextureFormat::Depth32Float),
        )
        .expect("renderer");
        shared_renderer
            .set_mesh(&device, &queue, &vertices, &indices)
            .expect("set_mesh");
        shared_renderer
            .upload_instances_from_rowmajor(&device, &queue, &instance)
            .expect("upload");
        shared_renderer.set_view_proj(view, proj);
        shared_renderer.set_color(color);
        shared_renderer.set_light(light_dir, light_intensity);

        let shared_pixels =
            render_non_black_pixels(&device, &queue, |encoder, color_view, depth_view| {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("mesh_instanced.test.shared_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                shared_renderer.render(&mut pass, &queue, 1);
            })
            .expect("shared render readback should succeed");

        let mut per_draw_renderer = MeshInstancedRenderer::new(
            &device,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            Some(wgpu::TextureFormat::Depth32Float),
        )
        .expect("renderer");
        per_draw_renderer
            .set_mesh(&device, &queue, &vertices, &indices)
            .expect("set_mesh");
        per_draw_renderer
            .upload_instances_from_rowmajor(&device, &queue, &instance)
            .expect("upload");
        per_draw_renderer.reset_draw_batch_uniforms();

        let per_draw_pixels =
            render_non_black_pixels(&device, &queue, |encoder, color_view, depth_view| {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("mesh_instanced.test.per_draw_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                per_draw_renderer.draw_batch_params(
                    &device,
                    &mut pass,
                    &queue,
                    view,
                    proj,
                    color,
                    light_dir,
                    light_intensity,
                    [0.0; 4],
                    [0.0; 4],
                    [0.0; 4],
                    [0.0, 0.75, 2.5, 0.0],
                    [0.0, 3.0, 0.35, 0.65],
                    None,
                    per_draw_renderer.vbuf.as_ref().unwrap(),
                    per_draw_renderer.ibuf.as_ref().unwrap(),
                    per_draw_renderer.instbuf.as_ref().unwrap(),
                    indices.len() as u32,
                    1,
                );
            })
            .expect("per-draw render readback should succeed");

        assert!(
            shared_pixels > 0,
            "shared instanced render should draw visible pixels"
        );
        assert!(
            per_draw_pixels > 0,
            "draw_batch_params should draw visible pixels"
        );
    }
}
