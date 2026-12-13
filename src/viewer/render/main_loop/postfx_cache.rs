use crate::core::gpu_types::DeviceSetup as _;
use crate::core::gpu_types::RenderPassExt as _;
use crate::core::screen_space_effects::ScreenSpaceEffectsManager;
use crate::viewer::Viewer;

impl Viewer {
    pub(crate) fn present_sky_output(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        depth: Option<&wgpu::TextureView>,
    ) {
        use crate::core::gpu_types::{color_attachment, depth_attachment, binding};
        if self.sky_present_bg_cache.borrow().is_none() {
            self.sky_present_bg_cache
                .replace(Some(self.device.bind_group(
                    "viewer.sky.present.bg",
                    &self.sky_resources.sky_present_bind_group_layout,
                    &binding::texture_sampler(&self.sky_resources.sky.view, &self.sky_resources.sky_present_sampler),
                )));
        }
        crate::core::shader_registry::record_shader_use("viewer.sky.present.shader");
        let depth_attachment = depth.map(|view| depth_attachment(view, wgpu::LoadOp::Load));
        let bind_group = self.sky_present_bg_cache.borrow();
        let mut pass = encoder.render_pass(
            "viewer.sky.present.pass",
            &[Some(color_attachment(target, wgpu::LoadOp::Load))],
            depth_attachment,
        );
        pass.set_pipeline(if depth.is_some() {
            &self.sky_resources.sky_present_depth_pipeline
        } else {
            &self.sky_resources.sky_present_flat_pipeline
        });
        pass.set_bind_group(
            0,
            bind_group
                .as_ref()
                .expect("sky presentation bind group initialized"),
            &[],
        );
        pass.draw(0..3, 0..1);
    }

    pub(super) fn ensure_sky_bind_groups(&self) {
        use crate::core::gpu_types::binding;
        if self.sky_bg0_cache.borrow().is_none() {
            self.sky_bg0_cache.replace(Some(self.device.bind_group(
                "viewer.sky.bg0",
                &self.sky_resources.sky_bind_group_layout0,
                &[
                    binding::resource(0, self.sky_resources.sky_params.as_entire_binding()),
                    binding::texture(1, &self.sky_resources.sky.view),
                ],
            )));
        }
        if self.sky_bg1_cache.borrow().is_none() {
            self.sky_bg1_cache.replace(Some(self.device.bind_group(
                "viewer.sky.bg1",
                &self.sky_resources.sky_bind_group_layout1,
                &binding::buffers([(0, &self.sky_resources.sky_camera)]),
            )));
        }
    }

    pub(super) fn ensure_fog_bind_groups(
        &self,
        gi: &crate::core::screen_space_effects::ScreenSpaceEffectsManager,
    ) {
        use crate::core::gpu_types::binding;
        if self.fog_bg0_cache.borrow().is_none() {
            self.fog_bg0_cache.replace(Some(self.device.bind_group(
                "viewer.fog.bg0",
                &self.fog_resources.fog_bgl0,
                &[
                    binding::resource(0, self.fog_resources.fog_params.as_entire_binding()),
                    binding::resource(1, self.fog_resources.fog_camera.as_entire_binding()),
                    binding::texture(2, &gi.gbuffer().depth_view),
                    binding::sampler(3, &self.fog_resources.fog_depth_sampler),
                ],
            )));
        }
        if self.fog_bg1_cache.borrow().is_none() {
            let (view, uniforms) = if let Some(csm) = self.csm.as_ref() {
                (csm.shadow_array_view(), csm.uniform_buffer())
            } else {
                (&self.fog_resources.fog_shadow_view, self.fog_resources.fog_shadow_matrix.inner())
            };
            self.fog_bg1_cache.replace(Some(self.device.bind_group(
                "viewer.fog.bg1",
                &self.fog_resources.fog_bgl1,
                &[
                    binding::texture(0, view),
                    binding::sampler(1, &self.fog_resources.fog_shadow_sampler),
                    binding::resource(2, uniforms.as_entire_binding()),
                ],
            )));
        }
        if self.fog_bg2_cache.borrow().is_none() {
            self.fog_bg2_cache.replace(Some(self.device.bind_group(
                "viewer.fog.bg2",
                &self.fog_resources.fog_bgl2,
                &[
                    binding::texture(0, &self.fog_resources.fog_output.view),
                    binding::texture(1, &self.fog_resources.fog_history.view),
                    binding::sampler(2, &self.fog_resources.fog_history_sampler),
                ],
            )));
        }
    }

    pub(super) fn ensure_half_res_fog_bind_groups(
        &self,
        gi: &crate::core::screen_space_effects::ScreenSpaceEffectsManager,
    ) {
        use crate::core::gpu_types::binding;
        if self.fog_bg2_half_cache.borrow().is_none() {
            self.fog_bg2_half_cache.replace(Some(self.device.bind_group(
                "viewer.fog.bg2.half",
                &self.fog_resources.fog_bgl2,
                &[
                    binding::texture(0, &self.fog_resources.fog_output_half.view),
                    binding::texture(1, &self.fog_resources.fog_history_half.view),
                    binding::sampler(2, &self.fog_resources.fog_history_sampler),
                ],
            )));
        }
        if self.fog_upsample_bg_cache.borrow().is_none() {
            self.fog_upsample_bg_cache
                .replace(Some(self.device.bind_group(
                    "viewer.fog.upsample.bg",
                    &self.fog_resources.fog_upsample_bgl,
                    &[
                        binding::texture(0, &self.fog_resources.fog_output_half.view),
                        binding::sampler(1, &self.fog_resources.fog_history_sampler),
                        binding::texture(2, &self.fog_resources.fog_output.view),
                        binding::texture(3, &gi.gbuffer().depth_view),
                        binding::sampler(4, &self.fog_resources.fog_depth_sampler),
                        binding::resource(5, self.fog_resources.fog_upsample_params.as_entire_binding()),
                    ],
                )));
        }
    }

    pub(super) fn ensure_froxel_bind_group(&self) {
        use crate::core::gpu_types::binding;
        if self.fog_bg3_cache.borrow().is_none() {
            self.fog_bg3_cache.replace(Some(self.device.bind_group(
                "viewer.fog.bg3",
                &self.fog_resources.fog_bgl3,
                &[
                    binding::texture(0, &self.fog_resources.froxel_view),
                    binding::texture(1, &self.fog_resources.froxel_view),
                    binding::sampler(2, &self.fog_resources.froxel_sampler),
                ],
            )));
        }
    }

    pub(super) fn ensure_lit_bind_group(&self, gi: &ScreenSpaceEffectsManager) {
        use crate::core::gpu_types::binding;
        return_if!(self.lit_bind_group_cache.borrow().is_some());
        let env_view = self
            .ibl_env_view
            .as_ref()
            .expect("viewer IBL environment view must be initialized");
        let env_sampler = self
            .ibl_sampler
            .as_ref()
            .expect("viewer IBL sampler must be initialized");
        let bind_group = self.device.bind_group(
            "viewer.lit.bg.cached",
            &self.lit.layout,
            &[
                binding::texture(0, &gi.gbuffer().normal_view),
                binding::texture(1, &gi.gbuffer().material_view),
                binding::texture(2, &gi.gbuffer().depth_view),
                binding::texture(3, &self.lit.output.view),
                binding::texture(4, env_view),
                binding::sampler(5, env_sampler),
                binding::resource(6, self.lit.uniform.as_entire_binding()),
            ],
        );
        *self.lit_bind_group_cache.borrow_mut() = Some(bind_group);
    }

    pub(super) fn ensure_composite_bind_group(
        &self,
        depth_view: &wgpu::TextureView,
        fog_view: &wgpu::TextureView,
        params: &wgpu::Buffer,
        color_view: &wgpu::TextureView,
    ) -> Option<[usize; 5]> {
        use crate::core::gpu_types::binding;
        let layout = self.geometry.comp_bind_group_layout.as_ref()?;
        let key = [
            &self.sky_resources.sky.view as *const wgpu::TextureView as usize,
            depth_view as *const wgpu::TextureView as usize,
            fog_view as *const wgpu::TextureView as usize,
            params as *const wgpu::Buffer as usize,
            color_view as *const wgpu::TextureView as usize,
        ];
        return_if!(self.comp_bind_group_cache.borrow().contains_key(&key) => Some(key));
        let bind_group = self.device.bind_group(
            "viewer.comp.bg.cached",
            layout,
            &[
                binding::texture(0, &self.sky_resources.sky.view),
                binding::texture(1, depth_view),
                binding::texture(2, fog_view),
                binding::resource(3, params.as_entire_binding()),
                binding::texture(4, color_view),
            ],
        );
        self.comp_bind_group_cache
            .borrow_mut()
            .insert(key, bind_group);
        Some(key)
    }
}
