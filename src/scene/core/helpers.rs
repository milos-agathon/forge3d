fn create_grid_buffers(
    device: &wgpu::Device,
    grid: u32,
) -> Result<(TrackedBuffer, TrackedBuffer, u32), crate::core::error::RenderError> {
    let n = grid.max(2) as usize;
    let (w, h) = (n, n);
    let scale = 1.5f32;
    let step_x = (2.0 * scale) / (w as f32 - 1.0);
    let step_z = (2.0 * scale) / (h as f32 - 1.0);
    let mut verts = Vec::<f32>::with_capacity(w * h * 4);
    for (j, i) in crate::util::grid_indices(0..h, 0..w) {
        let x = -scale + i as f32 * step_x;
        let z = -scale + j as f32 * step_z;
        let u = i as f32 / (w as f32 - 1.0);
        let v = j as f32 / (h as f32 - 1.0);
        verts.extend_from_slice(&[x, z, u, v]);
    }
    let mut idx = Vec::<u32>::with_capacity((w - 1) * (h - 1) * 6);
    for j in 0..h - 1 {
        for i in 0..w - 1 {
            let a = (j * w + i) as u32;
            let b = (j * w + i + 1) as u32;
            let c = ((j + 1) * w + i) as u32;
            let d = ((j + 1) * w + i + 1) as u32;
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }

    repeat_calls! {
        bind [function crate::core::resource_tracker::tracked_create_buffer_from_bytes;
            before (device)
            then (?)
        ];
        vbuf => ("scene-xyuv-vbuf", bytemuck::cast_slice(&verts), wgpu::BufferUsages::VERTEX),
        ibuf => ("scene-xyuv-ibuf", bytemuck::cast_slice(&idx), wgpu::BufferUsages::INDEX),
    };
    Ok((vbuf, ibuf, idx.len() as u32))
}

fn create_dummy_height_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<(wgpu::TextureView, wgpu::Sampler), crate::core::error::RenderError> {
    use crate::core::gpu_types::descriptor;
    let w = 2u32;
    let h = 2u32;
    let tex =
        device.tracked_sampled_upload("scene-dummy-height", [w, h], wgpu::TextureFormat::R32Float)?;
    let row_bytes = w * 4;
    let padded_bpr = crate::core::gpu::align_copy_bpr(row_bytes);
    let src_vals: [f32; 4] = [0.00, 0.25, 0.50, 0.75];
    let src_bytes: &[u8] = bytemuck::cast_slice(&src_vals);
    let padded = crate::core::texture_layout::stage_image_rows(src_bytes, row_bytes, padded_bpr, h);
    queue.write_image_2d(&tex, &padded, padded_bpr, w, h);
    let view = tex.create_view(&Default::default());
    let sampler = device.create_sampler(&descriptor::labeled_sampler("scene-height-sampler"));
    Ok((view, sampler))
}

fn create_dummy_cloud_shadow_bind_group(
    tp: &crate::terrain::pipeline::TerrainPipeline,
    device: &wgpu::Device,
) -> Result<wgpu::BindGroup, crate::core::error::RenderError> {
    use crate::core::gpu_types::descriptor;
    let dummy_cloud_texture = device.tracked_sampled_texture(
        "scene.dummy_cloud_shadow", [1, 1], wgpu::TextureFormat::R8Unorm,
    )?;
    let dummy_cloud_view = dummy_cloud_texture.default_view();
    let dummy_cloud_sampler = device.create_sampler(&descriptor::labeled_sampler("scene.dummy_cloud_sampler"));
    Ok(tp.make_bg_cloud_shadows(device, &dummy_cloud_view, &dummy_cloud_sampler))
}

