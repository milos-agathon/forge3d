use crate::core::{error::OrError as _, gpu_types::QueueUpload as _};
impl Scene {
    pub(super) fn set_height_from_r32f_impl(&mut self, height_r32f: &PyAny) -> PyResult<()> {
        use crate::core::gpu_types::descriptor;
        let _allocation_scope = self.allocation_owner.activate();
        let arr: PyReadonlyArray2<f32> = height_r32f.extract()?;
        let (h, w) = (arr.shape()[0] as u32, arr.shape()[1] as u32);
        let data = arr.as_slice().or_runtime_error("height must be C-contiguous float32[H,W]")?;

        let g = self.gpu_generation.checked_lease()?;
        // Hardware filtering over these channels gives the numerator and
        // missing weight independently, including for legacy contour overlays.
        let packed = data.iter().any(|v| !v.is_finite()).then(|| data.iter()
            .map(|&v| if v.is_finite() { [v,0.0] } else { [0.0,1.0] }).collect::<Vec<_>>());
        let tex = crate::core::resource_tracker::tracked_texture_2d(
            &g.device, "scene-height-r32f", w, h,
            if packed.is_some() { wgpu::TextureFormat::Rg32Float } else { wgpu::TextureFormat::R32Float },
            texture_usage::SAMPLED_UPLOAD,
        )?;
        let row_bytes = w * if packed.is_some() { 8 } else { 4 };
        let padded_bpr = crate::core::gpu::align_copy_bpr(row_bytes);
        let src_bytes: &[u8] = packed
            .as_deref()
            .map(bytemuck::cast_slice)
            .unwrap_or_else(|| bytemuck::cast_slice(data));
        let padded =
            crate::core::texture_layout::stage_image_rows(src_bytes, row_bytes, padded_bpr, h);
        g.queue.write_image_2d(&tex, &padded, padded_bpr, w, h);
        let view = tex.create_view(&Default::default());
        let samp = g.device.create_sampler(&descriptor::labeled_sampler("scene-height-sampler"));
        self.height_view = Some(view);
        self.height_sampler = Some(samp);
        self.bg1_height = self.tp.make_bg_height(
            &g.device,
            self.height_view.as_ref().unwrap(),
            self.height_sampler.as_ref().unwrap(),
        );

        let height_ref = self.height_view.as_ref();
        if let Some(ref mut ov) = self.overlay_renderer {
            ov.recreate_bind_group(&g.device, None, height_ref, None, None)?;
            ov.upload_uniforms(&g.queue);
        }
        Ok(())
    }
}

