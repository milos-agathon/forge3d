impl Scene {
    pub(super) fn rebuild_msaa_state(&mut self) -> Result<(), String> {
        let _allocation_scope = self.allocation_owner.activate();
        let g = self.gpu_generation.checked_lease().map_err(crate::core::error::error_string)?;
        let depth_format = option_if!(self.sample_count > 1 => wgpu::TextureFormat::Depth32Float);

        let (color, color_view) =
            create_color_texture(&g.device, self.width, self.height).map_err(|e| e.to_string())?;
        let (normal, normal_view) =
            create_normal_texture(&g.device, self.width, self.height).map_err(|e| e.to_string())?;
        let [(msaa_color, msaa_view), (msaa_normal, msaa_normal_view), (depth, depth_view)] =
            create_msaa_targets(&g.device, self.width, self.height, self.sample_count)
                .map_err(|e| e.to_string())?;

        assign_fields!(self; locals =>
            depth, depth_view, color, color_view, normal, normal_view, msaa_color, msaa_view,
            msaa_normal, msaa_normal_view,
        );
        self.ssao
            .resize(
                &g.device,
                &g.queue,
                self.width,
                self.height,
                &self.color,
                &self.normal,
            )
            .map_err(|e| e)?;

        let height_filterable = g
            .device
            .features()
            .contains(wgpu::Features::FLOAT32_FILTERABLE);
        self.tp = crate::terrain::pipeline::TerrainPipeline::create(
            &g.device,
            TEXTURE_FORMAT,
            NORMAL_FORMAT,
            self.sample_count,
            depth_format,
            height_filterable,
        );

        self.bg0_globals = self.tp.make_bg_globals(&g.device, &self.ubo);
        apply_if!(let (Some(ref view), Some(ref sampler)) = (&self.height_view, &self.height_sampler) =>
            self.bg1_height = self.tp.make_bg_height(&g.device, view, sampler));
        self.bg2_lut = self
            .tp
            .make_bg_lut(&g.device, &self.colormap.view, &self.colormap.sampler);

        self.ssao
            .resize(
                &g.device,
                &g.queue,
                self.width,
                self.height,
                &self.color,
                &self.normal,
            )
            .map_err(|e| e)?;

        apply_if!(let Some(ref mut renderer) = self.reflection_renderer =>
            renderer.create_bind_group(&g.device, &self.tp.bgl_reflection));

        // Recreate native overlay bind group with current overlay/height views
        if let Some(ref mut ov) = self.overlay_renderer {
            ov.recreate_bind_group(&g.device, None, self.height_view.as_ref(), None, None)
                .map_err(|e| e.to_string())?;
            ov.upload_uniforms(&g.queue);
        }

        if let Some(ref mut renderer) = self.dof_renderer {
            renderer
                .resize(&g.device, self.width, self.height)
                .map_err(|e| e.to_string())?;
            if let Some(ref depth_view) = self.depth_view {
                let color_storage_view = color_storage_view(&self.color);
                renderer.create_bind_group(
                    &g.device,
                    &self.color_view,
                    depth_view,
                    Some(&color_storage_view),
                );
            }
        }

        // D11: Recreate 3D text renderer to match current depth format
        let mut text3d =
            crate::core::text_mesh::TextMeshRenderer::new(&g.device, TEXTURE_FORMAT, depth_format)
                .map_err(|e| e.to_string())?;
        text3d.set_view_proj(self.scene.view, self.scene.proj);
        text3d.upload_uniforms(&g.queue);
        self.text3d_renderer = Some(text3d);

        Ok(())
    }

    // B8: Render clouds
}
