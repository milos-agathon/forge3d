use crate::core::gpu_types::DeviceSetup as _;
use super::*;
use crate::core::resource_tracker::{tracked_updatable_uniform_buffer, StorageBufferUsage};
use crate::core::gpu_types::layout::compute::{
    storage as storage_buffer_entry,
    uniform as uniform_buffer_entry,
    write_only_texture_2d as storage_texture_entry,
};

pub(super) fn create_dispatch_resources(
    width: u32,
    height: u32,
    spheres: &[Sphere],
    uniforms: Uniforms,
) -> crate::core::error::RenderResult<DispatchResources> {
    use crate::core::gpu_types::{descriptor, binding};
    let g = try_ctx()?;
    let shader = g.device.registered_shader("pt_kernel", include_str!("../../shaders/pt_kernel.wgsl"));

    repeat_calls! {
        bind [method g
        .device => bind_group_layout];
        bgl0 => ("pt-bgl0-uniforms", &[uniform_buffer_entry(0)]),
        bgl1 => (
            "pt-bgl1-scene",
            &[
                storage_buffer_entry(0, true),
                storage_buffer_entry(1, true),
                storage_buffer_entry(2, true),
                storage_buffer_entry(3, true),
            ],
        ),
        bgl2 => ("pt-bgl2-accum", &[storage_buffer_entry(0, false)]),
        bgl3 => ("pt-bgl3-out", &[storage_texture_entry(0, wgpu::TextureFormat::Rgba16Float)]),
    };
    let bgl4 = g.device.bind_group_layout(
        "pt-bgl4-aovs",
        &[
            storage_texture_entry(0, wgpu::TextureFormat::Rgba16Float),
            storage_texture_entry(1, wgpu::TextureFormat::Rgba16Float),
            storage_texture_entry(2, wgpu::TextureFormat::R32Float),
            storage_texture_entry(3, wgpu::TextureFormat::Rgba16Float),
            storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
            storage_texture_entry(5, wgpu::TextureFormat::Rgba16Float),
            storage_texture_entry(6, wgpu::TextureFormat::R8Unorm),
        ],
    );

    let pipeline_layout = g.device.pipeline_layout(
        "pt-pipeline-layout", &[&bgl0, &bgl1, &bgl2, &bgl3, &bgl4],
    );
    let pipeline = crate::core::shader_registry::create_compute_pipeline_scoped(
        &g.device,
        &descriptor::compute_main("pt-compute", Some(&pipeline_layout), &shader),
    );

    let ubo = tracked_updatable_uniform_buffer(&g.device, "pt-ubo", bytemuck::bytes_of(&uniforms))?;
    let scene_buf = StorageBufferUsage::NO_COPY
        .initialize(&g.device, "pt-scene", bytemuck::cast_slice(spheres))?;
    let (mesh_vertices, mesh_indices, mesh_bvh) = create_empty_mesh_buffers(&g.device)?;
    let accum_buf = StorageBufferUsage::COPY_DST
        .allocate(&g.device, "pt-accum", (width as u64) * (height as u64) * 16)?;
    let out_tex = g.device.tracked_storage_readback(
        "pt-out-tex", [width, height], wgpu::TextureFormat::Rgba16Float,
    )?;
    let out_view = out_tex.default_view();

    repeat_calls! {
        bind [method g
        .device => bind_group];
        bg0 => ("pt-bg0", &bgl0, &binding::buffers([(0, &ubo)])),
        bg1 => (
            "pt-bg1",
            &bgl1,
            &binding::buffers([
                (0, &scene_buf),
                (1, &mesh_vertices),
                (2, &mesh_indices),
                (3, &mesh_bvh),
            ]),
        ),
        bg2 => ("pt-bg2", &bgl2, &binding::buffers([(0, &accum_buf)])),
        bg3 => ("pt-bg3", &bgl3, &[binding::texture(0, &out_view)]),
    };

    let aovs_all = [
        AovKind::Albedo,
        AovKind::Normal,
        AovKind::Depth,
        AovKind::Direct,
        AovKind::Indirect,
        AovKind::Emission,
        AovKind::Visibility,
    ];
    let aov_frames = AovFrames::new(&g.device, width, height, &aovs_all)?;
    let aov_views: Vec<wgpu::TextureView> = crate::util::map_collect(aovs_all.iter(), |kind| {
        aov_frames
            .get_texture(*kind)
            .unwrap()
            .create_view(&wgpu::TextureViewDescriptor::default())
    });
    let bg4 = g.device.bind_group(
        "pt-bg4",
        &bgl4,
        &[
            texture_view_entry(0, &aov_views[0]),
            texture_view_entry(1, &aov_views[1]),
            texture_view_entry(2, &aov_views[2]),
            texture_view_entry(3, &aov_views[3]),
            texture_view_entry(4, &aov_views[4]),
            texture_view_entry(5, &aov_views[5]),
            texture_view_entry(6, &aov_views[6]),
        ],
    );

    Ok(DispatchResources {
        pipeline,
        bg0,
        bg1,
        bg2,
        bg3,
        bg4,
        out_tex,
        aov_frames,
    })
}

fn texture_view_entry<'a>(binding: u32, view: &'a wgpu::TextureView) -> wgpu::BindGroupEntry<'a> {
    crate::core::gpu_types::binding::texture(binding, view)
}
