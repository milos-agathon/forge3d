use crate::core::gpu_types::{descriptor::cube_view_descriptor, DeviceSetup as _};
use crate::core::ibl::{IBLQuality, IBLRenderer};
use crate::viewer::Viewer;
use anyhow::anyhow;

impl Viewer {
    pub(crate) fn load_ibl(&mut self, path: &str) -> anyhow::Result<()> {
        let hdr_img = crate::formats::hdr::load_hdr(path)
            .map_err(|e| anyhow!("failed to load HDR '{}': {}", path, e))?;

        let mut ibl = IBLRenderer::new(&self.device, IBLQuality::Low)?;

        apply_if!(let Some(res) = self.ibl_base_resolution =>
            ibl.set_base_resolution(res);
            otherwise ibl.set_base_resolution(IBLQuality::Low.base_environment_size()));

        apply_if!(let Some(ref cache_dir) = self.ibl_cache_dir =>
            ibl.configure_cache(cache_dir, std::path::Path::new(path))
            .map_err(|e| anyhow!("failed to configure IBL cache: {}", e))?);

        ibl.load_environment_map(
            &self.device,
            &self.queue,
            &hdr_img.data,
            hdr_img.width,
            hdr_img.height,
        )
        .map_err(|e| anyhow!("failed to upload environment: {}", e))?;

        ibl.initialize(&self.device, &self.queue)
            .map_err(|e| anyhow!("failed to initialize IBL: {}", e))?;

        let (irr_tex_opt, spec_tex_opt, _) = ibl.textures();
        if let Some(ref mut gi) = self.gi {
            apply_if!(let Some(irr_tex) = irr_tex_opt => gi.set_ssgi_env(&self.device, irr_tex));
            if let Some(spec_tex) = spec_tex_opt {
                gi.set_ssr_env(&self.device, spec_tex);
                let cube_view = spec_tex.create_view(&cube_view_descriptor(
                    "viewer.ibl.specular.cube.view",
                    wgpu::TextureFormat::Rgba16Float,
                    None,
                ));
                let env_sampler =
                    self.device.linear_sampler("viewer.ibl.env.sampler", wgpu::FilterMode::Linear);
                self.ibl_env_view = Some(cube_view);
                self.ibl_sampler = Some(env_sampler);
                self.lit_bind_group_cache.borrow_mut().take();
            }
        }

        self.ibl_renderer = Some(ibl);
        self.ibl_hdr_path = Some(path.to_string());
        Ok(())
    }
}
