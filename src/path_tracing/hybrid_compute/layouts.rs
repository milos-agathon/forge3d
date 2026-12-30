use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::core::gpu_types::binding;
use crate::core::gpu_types::layout::compute::{
    storage as storage_entry, unfilterable_texture_2d as sampled_texture_entry,
    uniform as uniform_entry, write_only_texture_2d as texture_entry,
};

pub(super) fn scene_bind_entries<'a>(
    scene: &'a HybridScene,
    context: &'a GpuGeneration,
    scene_buffer: &'a wgpu::Buffer,
    hybrid_uniforms: &'a wgpu::Buffer,
) -> Result<Vec<wgpu::BindGroupEntry<'a>>, RenderError> {
    let mut entries = vec![
        binding::resource(0, scene_buffer.as_entire_binding()),
        binding::resource(1, hybrid_uniforms.as_entire_binding()),
    ];
    entries.extend(
        scene
            .get_mesh_bind_entries_on(context)?
            .into_iter()
            .enumerate()
            .map(|(i, mut entry)| {
                entry.binding = (i + 2) as u32;
                entry
            }),
    );
    Ok(entries)
}

pub(super) fn terrain_accum_views(scene: &TerrainPtScene) -> [wgpu::TextureView; 4] {
    let view = |texture: &wgpu::Texture| texture.create_view(&wgpu::TextureViewDescriptor::default());
    let height = view(&scene.pyramid.height_texture);
    let minmax = view(&scene.pyramid.minmax_texture);
    let env = view(&scene.env_texture);
    let albedo = view(&scene.albedo_texture);
    [height, minmax, env, albedo]
}

pub(super) fn terrain_accum_entries<'a>(
    [height, minmax, env, albedo]: [&'a wgpu::TextureView; 4],
    [accum, welford, reservoir_curr, reservoir_prev]: [&'a wgpu::Buffer; 4],
    [terrain, earth_curvature]: [&'a wgpu::Buffer; 2],
) -> [wgpu::BindGroupEntry<'a>; 10] {
    [
        binding::resource(0, accum.as_entire_binding()),
        binding::texture(1, height),
        binding::texture(2, minmax),
        binding::resource(3, terrain.as_entire_binding()),
        binding::resource(4, welford.as_entire_binding()),
        binding::resource(5, reservoir_curr.as_entire_binding()),
        binding::texture(6, env),
        binding::resource(7, reservoir_prev.as_entire_binding()),
        binding::resource(10, earth_curvature.as_entire_binding()),
        binding::texture(16, albedo),
    ]
}

impl HybridPathTracer {
    pub(super) fn create_scene_bind_group(
        &self,
        context: &GpuGeneration,
        label: &str,
        scene: &HybridScene,
        scene_buffer: &wgpu::Buffer,
        hybrid_uniforms: &wgpu::Buffer,
    ) -> Result<wgpu::BindGroup, RenderError> {
        let entries = scene_bind_entries(scene, context, scene_buffer, hybrid_uniforms)?;
        Ok(context
            .device
            .bind_group(label, &self.layouts.scene, &entries))
    }

    pub(super) fn create_frame_bind_group(
        &self,
        device: &wgpu::Device,
        label: &str,
        base_uniforms: &wgpu::Buffer,
        lighting_uniforms: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.bind_buffers(label, &self.layouts.uniforms, [(0, base_uniforms), (1, lighting_uniforms)])
    }

    /// Group 0: base uniforms + lighting uniforms. Lighting lives here (not a
    /// fifth group) so every hybrid pipeline fits max_bind_groups = 4.
    pub(super) fn create_uniforms_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.bind_group_layout(
            "hybrid-pt-bgl0-uniforms",
            &[uniform_entry(0), uniform_entry(1)],
        )
    }

    pub(super) fn create_scene_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.bind_group_layout(
            "hybrid-pt-bgl1-scene",
            &[
                storage_entry(0, true),
                uniform_entry(1),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
            ],
        )
    }

    /// Group 1 of the fused (SPLAT-FUSED) kernel: the base scene bindings
    /// plus the fused uniforms, the top-level/per-page BVH, the page table
    /// (read-write: traversal feedback), splat SoA records, packed inverse
    /// covariance, COPC point pages and the VolumetricParams block.
    #[cfg(feature = "splat-fusion")]
    pub(super) fn create_fused_scene_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.bind_group_layout(
            "hybrid-pt-bgl1-scene-fused",
            &[
                storage_entry(0, true),
                uniform_entry(1),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                uniform_entry(5),
                storage_entry(6, true),
                storage_entry(7, false),
                storage_entry(8, true),
                storage_entry(9, true),
                storage_entry(10, true),
                uniform_entry(11),
            ],
        )
    }

    pub(super) fn create_accum_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        Self::create_terrain_accum_layout(device, false)
    }

    pub(super) fn create_terrain_accum_layout(
        device: &wgpu::Device,
        categorical: bool,
    ) -> wgpu::BindGroupLayout {
        let mut entries = vec![
            storage_entry(0, false),
            // PROMETHEUS terrain resources (dummy-bound for non-terrain
            // renders): DEM height texture, min-max pyramid, terrain
            // uniforms, Welford variance buffer, current-frame ReSTIR
            // candidate reservoirs, env map, and the merged (prev)
            // reservoirs from the temporal+spatial reuse chain.
            sampled_texture_entry(1),
            sampled_texture_entry(2),
            uniform_entry(3),
            storage_entry(4, false),
            storage_entry(5, false),
            sampled_texture_entry(6),
            storage_entry(7, false),
            uniform_entry(10),
            sampled_texture_entry(16),
        ];
        if categorical {
            let mut ids = sampled_texture_entry(17);
            ids.ty = wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            };
            entries.extend([ids, sampled_texture_entry(18)]);
        }
        device.bind_group_layout("hybrid-pt-bgl2-accum", &entries)
    }

    pub(super) fn create_output_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        Self::create_terrain_output_layout(device, false)
    }

    pub(super) fn create_terrain_output_layout(
        device: &wgpu::Device,
        categorical: bool,
    ) -> wgpu::BindGroupLayout {
        // The terrain-only entry does not write emission. Its categorical
        // variant exchanges that unused slot to stay within the same limit.
        let emission_or_class = select_value! {
            categorical => texture_entry(8, wgpu::TextureFormat::R32Uint);
            otherwise texture_entry(6, wgpu::TextureFormat::Rgba16Float),
        };
        device.bind_group_layout(
            "hybrid-pt-bgl3-out",
            &[
                texture_entry(0, wgpu::TextureFormat::Rgba16Float),
                texture_entry(1, wgpu::TextureFormat::Rgba16Float),
                texture_entry(2, wgpu::TextureFormat::Rgba16Float),
                texture_entry(3, wgpu::TextureFormat::R32Float),
                texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                texture_entry(5, wgpu::TextureFormat::Rgba16Float),
                emission_or_class,
                texture_entry(7, wgpu::TextureFormat::Rgba8Unorm),
            ],
        )
    }
}

pub(in crate::path_tracing) fn create_layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.bind_group_layout(label, entries)
}

// On DX12, wgpu 0.19's inferred layout reads zeros for the terrain uniform
// and samples the wrong texture. Both trace entries share group 2 but differ in group 3.
pub(super) fn terrain_trace_layout(
    device: &wgpu::Device,
    backend: wgpu::Backend,
    queries: [wgpu::BindGroupLayoutEntry; 2],
) -> Option<wgpu::PipelineLayout> {
    if backend != wgpu::Backend::Dx12 {
        return None;
    }
    let empty = device.bind_group_layout("terrain-trace-empty", &[]);
    let terrain = device.bind_group_layout("terrain-trace-inputs", &[
        sampled_texture_entry(1), sampled_texture_entry(2), uniform_entry(3), uniform_entry(10),
    ]);
    let io = device.bind_group_layout("terrain-trace-queries", &queries);
    Some(device.pipeline_layout("terrain-trace", &[&empty, &empty, &terrain, &io]))
}

/// Terrain textures and per-pixel G-buffer for main_terrain_gbuffer (group 2).
pub(in crate::path_tracing) const TERRAIN_GBUFFER: [wgpu::BindGroupLayoutEntry; 6] = [
    sampled_texture_entry(1),
    sampled_texture_entry(2),
    uniform_entry(3),
    storage_entry(8, false),
    storage_entry(9, false),
    uniform_entry(10),
];

/// Group 2 of pt_restir_temporal.wgsl: prev, curr -> out.
pub(in crate::path_tracing) const RESTIR_TEMPORAL: [wgpu::BindGroupLayoutEntry; 3] = [
    storage_entry(0, true),
    storage_entry(1, true),
    storage_entry(2, false),
];

/// Group 1 of pt_restir_spatial.wgsl: scene lights and ReSTIR G-buffer.
pub(in crate::path_tracing) const RESTIR_SPATIAL_SCENE: [wgpu::BindGroupLayoutEntry; 4] = [
    storage_entry(4, true),
    storage_entry(5, true),
    storage_entry(10, true),
    storage_entry(11, true),
];

/// Group 2 of pt_restir_spatial.wgsl: in -> out reservoirs.
pub(in crate::path_tracing) const RESTIR_SPATIAL_REUSE: [wgpu::BindGroupLayoutEntry; 2] =
    [storage_entry(0, true), storage_entry(1, false)];
