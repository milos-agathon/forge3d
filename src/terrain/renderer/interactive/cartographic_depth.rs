//! Copy unjittered visibility from the production geometry path. The same
//! G-buffer is then cleared and populated by the jittered lighting frame.
use crate::core::{error::OrError as _, resource_tracker::tracked_updatable_uniform_buffer};
use crate::core::gpu_types::{QueueUpload as _, DeviceSetup as _, RenderPassExt as _};
use super::super::draw::{PreparedMaterials, RenderTargets, UploadedHeightInputs};
use super::*;

pub(super) struct CartographyDepth {
    pub(super) linear: TrackedTexture,
    pub(super) linear_view: wgpu::TextureView,
    surface_kind: TrackedTexture,
    pub(super) surface_kind_view: Arc<wgpu::TextureView>,
    terrain_uniform: Arc<TrackedBuffer>,
    frame_uniform: TrackedBuffer,
    frame_bind_group: wgpu::BindGroup,
    #[cfg(feature = "enable-gpu-instancing")]
    scatter: crate::render::mesh_instanced::MeshInstancedRenderer,
}

impl CartographyDepth {
    pub(super) fn new(
        scene: &TerrainScene,
        params: &crate::terrain::render_params::TerrainRenderParams,
        frame: &ConcordiaFrame,
    ) -> Result<Self> {
        let device = scene.device.as_ref();
        let (width, height) = params.size_px;
        let linear = device.tracked_sampled_transfer(
            "concordia.cartography.linear_depth", [width, height], wgpu::TextureFormat::R32Float,
        )?;
        let linear_view = linear.create_view(&Default::default());
        let surface_kind = device.tracked_sampled_upload(
            "concordia.cartography.surface_kind", [width, height], wgpu::TextureFormat::R8Uint,
        )?;
        let surface_kind_view = Arc::new(surface_kind.create_view(&Default::default()));
        let (_, view, projection) = super::camera_matrices(params);
        let values =
            TerrainScene::build_uniforms_with_matrices(params, params.decoded(), view, projection);
        let terrain_uniform = Arc::new(tracked_updatable_uniform_buffer(
            device,
            "concordia.cartography.terrain_uniform",
            bytemuck::cast_slice(&values),
        )?);
        let frame_uniform = device.tracked_updatable_uniform(
            "concordia.cartography.frame_uniform", &FrameUniforms::zeroed(),
        )?;
        let frame_bind_group = device.bind_buffer_texture(
            "concordia.cartography.frame_group", &frame.frame_layout,
            &frame_uniform, frame.cloud.shadow_view(), frame.cloud.shadow_sampler(),
        );
        Ok(Self {
            linear,
            linear_view,
            surface_kind,
            surface_kind_view,
            terrain_uniform,
            frame_uniform,
            frame_bind_group,
            #[cfg(feature = "enable-gpu-instancing")]
            scatter: crate::render::mesh_instanced::MeshInstancedRenderer::new_concordia(
                device,
                &scene.shadow_bind_group_layout,
                &frame.frame_layout,
            )?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &mut self,
        scene: &mut TerrainScene,
        encoder: &mut wgpu::CommandEncoder,
        params: &crate::terrain::render_params::TerrainRenderParams,
        heights: &UploadedHeightInputs,
        materials: &PreparedMaterials,
        ibl: &wgpu::BindGroup,
        media_environment_radiance: [f32; 3],
        media_environment: Option<crate::terrain::renderer::atmosphere::SkyEnvironment>,
        media_environment_intensity: f32,
        curve: &wgpu::TextureView,
        targets: &mut RenderTargets,
        shadow: &super::super::shadows::ShadowSetup,
        time_seconds: f32,
        material_vt_ready: bool,
        sun_visibility: bool,
        timing: &mut Option<crate::core::gpu_timing::GpuTimingManager>,
    ) -> Result<u32> {
        use crate::core::gpu_types::extent_2d;
        let (_, view, projection) = super::camera_matrices(params);
        let mut values =
            TerrainScene::build_uniforms_with_matrices(params, params.decoded(), view, projection);
        apply_if!(let Some(blend) = scene.height_detail_blend_override =>
            values[39] = -(blend.clamp(0.0, 1.0) + 1.0));
        scene.queue.write_slice(&self.terrain_uniform, &values);
        let frame = targets.concordia.as_mut().or_failure("CONCORDIA frame state is unavailable")?;
        let current = frame.current_uniforms;
        let mut base = current;
        base.proj = projection.to_cols_array_2d();
        base.inv_proj = projection.inverse().to_cols_array_2d();
        base.geometry[2] = 0.0;
        base.geometry[3] = 0.0;
        scene.queue.write_value(&self.frame_uniform, &base);
        frame.current_uniforms = base;
        std::mem::swap(&mut frame.frame_bind_group, &mut self.frame_bind_group);
        clear_shared_geometry(encoder, targets)?;

        // Separate existing per-draw uniforms keep queue writes for the later
        // jittered pass from changing this already encoded geometry draw.
        #[cfg(feature = "enable-gpu-instancing")]
        let scatter_cache = (scene.scatter_renderer_sample_count, scene.scatter_concordia);
        #[cfg(feature = "enable-gpu-instancing")]
        {
            std::mem::swap(&mut scene.scatter_renderer, &mut self.scatter);
            scene.scatter_renderer_sample_count = 1;
            scene.scatter_concordia = true;
        }
        // Submit all resident clipmap geometry directly. No temporal culling
        // decisions or extra indirect-selection buffers enter this depth copy.
        let mut direct = params.clone();
        direct.culling = "none".to_owned();
        let result = scene.encode_forward_pass(
            encoder,
            &direct,
            direct.decoded(),
            heights,
            materials,
            &self.terrain_uniform,
            ibl,
            media_environment_radiance,
            media_environment,
            media_environment_intensity,
            curve,
            targets,
            shadow,
            material_vt_ready,
            false,
            sun_visibility,
            time_seconds,
            timing,
            &mut None,
            None,
        );
        #[cfg(feature = "enable-gpu-instancing")]
        {
            std::mem::swap(&mut scene.scatter_renderer, &mut self.scatter);
            scene.scatter_renderer_sample_count = scatter_cache.0;
            scene.scatter_concordia = scatter_cache.1;
        }
        let frame = targets.concordia.as_mut().or_failure("CONCORDIA frame state is unavailable")?;
        frame.current_uniforms = current;
        std::mem::swap(&mut frame.frame_bind_group, &mut self.frame_bind_group);
        result?;
        repeat_calls! {
            run [method encoder => copy_texture_to_texture;
                after (extent_2d(params.size_px.0, params.size_px.1))
            ];
            (frame.gbuffer().depth_texture.as_image_copy(), self.linear.as_image_copy()),
            (frame._surface_kind.as_image_copy(), self.surface_kind.as_image_copy()),
        };
        Ok(1)
    }
}

pub(super) fn clear_shared_geometry(
    encoder: &mut wgpu::CommandEncoder,
    targets: &RenderTargets,
) -> Result<()> {
    let frame = targets.concordia.as_ref().or_failure("CONCORDIA frame state is unavailable")?;
    let mut attachments = frame.gbuffer().geometry_attachments(
        &targets.internal_view,
        wgpu::LoadOp::Load,
        false,
        &frame.surface_kind_view,
    );
    attachments[0] = None;
    let _clear = encoder.color_pass("concordia.gbuffer.clear", &attachments);
    Ok(())
}
