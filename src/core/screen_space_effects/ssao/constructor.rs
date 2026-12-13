use crate::core::gpu_types::DeviceSetup as _;
use super::pipelines::{create_layouts, create_pipelines, SsaoLayouts, SsaoPipelines};
use super::resources::{
    create_shared_buffers, create_textures, SsaoSharedBuffers, SsaoTextures, SsaoViewportTextures,
};
use super::*;
use crate::core::gpu_types::layout::compute::{unfilterable_texture_2d, uniform, write_only_texture_2d};

pub struct SsaoRenderer {
    pub(crate) settings: SsaoSettings,
    pub(in crate::core::screen_space_effects) buffers: SsaoSharedBuffers,
    pub(super) pipelines: SsaoPipelines,
    pub(super) concordia: bool,
    pub(super) contact_geometry: Option<(ComputePipeline, BindGroupLayout, TextureView)>,
    pub(super) layouts: SsaoLayouts,
    pub(super) noise: EffectTexture,
    pub(super) noise_sampler: Sampler,
    pub(super) targets: SsaoViewportTextures,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) frame_index: u32,
    pub(crate) temporal_enabled: bool,
    pub(crate) temporal_alpha: f32,
    pub(super) blur_enabled: bool,
    pub(super) history_valid: bool,
    pub(super) last_ao_ms: f32,
    pub(super) last_blur_ms: f32,
    pub(super) last_temporal_ms: f32,
}

impl SsaoRenderer {
    pub fn new(
        device: &Device,
        width: u32,
        height: u32,
        _material_format: TextureFormat,
    ) -> RenderResult<Self> {
        let mut settings = SsaoSettings::default();
        settings.inv_resolution = [1.0 / width as f32, 1.0 / height as f32];
        settings.proj_scale = 0.5 * height as f32;

        let buffers = create_shared_buffers(device, &settings)?;
        let layouts = create_layouts(device);
        let pipelines = create_pipelines(
            device,
            &layouts.ssao_bind_group_layout,
            &layouts.blur_bind_group_layout,
            &layouts.temporal_bind_group_layout,
            &layouts.composite_bind_group_layout,
        );
        let SsaoTextures { noise, noise_sampler, viewport } =
            create_textures(device, width, height)?;

        Ok(Self {
            settings,
            contact_geometry: None,
            concordia: false,
            buffers,
            pipelines,
            layouts,
            noise,
            noise_sampler,
            targets: viewport,
            width,
            height,
            frame_index: 0,
            temporal_enabled: true,
            temporal_alpha: 0.2,
            blur_enabled: true,
            history_valid: false,
            last_ao_ms: 0.0,
            last_blur_ms: 0.0,
            last_temporal_ms: 0.0,
        })
    }
}

impl SsaoRenderer {
    /// Restrict the existing GTAO kernel's terrain receivers to 3-D contacts.
    /// Height AO separately accounts for terrain, so the bounded resolve can
    /// combine disjoint geometry contributions without counting terrain twice.
    pub(crate) fn shared_contacts_source() -> RenderResult<String> {
        let mut source = Self::concordia_gtao_source()?;
        let before = "@group(0) @binding(3) var noise_texture: texture_2d<f32>;";
        reject_if!(source.matches(before).count() != 1 =>
            crate::core::error::RenderError::render("GTAO contact-kind declaration changed"));
        source = source.replace(
            before,
            "@group(0) @binding(3) var occluder_kind: texture_2d<u32>;",
        );
        let before = "if (sample_depth <= 0.0) { continue; }";
        reject_if!(source.matches(before).count() != 1 =>
            crate::core::error::RenderError::render("GTAO contact sample anchor changed"));
        Ok(source.replace(before, "if (sample_depth <= 0.0) { continue; }\nif (textureLoad(occluder_kind,pixel,0).r == 1u && textureLoad(occluder_kind,sample_pixel,0).r == 1u) { continue; }"))
    }

    pub(crate) fn configure_contact_geometry(
        &mut self,
        device: &Device,
        kind: TextureView,
    ) -> RenderResult<()> {
        let source = Self::shared_contacts_source()?;
        let mut entries = vec![
            unfilterable_texture_2d(0),
            unfilterable_texture_2d(1),
            unfilterable_texture_2d(2),
            unfilterable_texture_2d(3),
            crate::core::gpu_types::layout::sampler(
                4,
                ShaderStages::COMPUTE,
                SamplerBindingType::NonFiltering,
            ),
            write_only_texture_2d(5, TextureFormat::R32Float),
            uniform(6),
            uniform(7),
        ];
        entries[3].ty = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let layout = device.bind_group_layout("concordia.gtao_contacts.layout", &entries);
        let pipeline = crate::core::shader_registry::with_error_scope(
            device,
            "concordia.gtao_contacts.pipeline",
            || {
                let module = device.registered_shader("concordia.gtao_contacts.shader", &source);
                let pipeline_layout =
                    device.layout_for("concordia.gtao_contacts.pipeline_layout", &layout);
                effect_pipeline_with_layout(
                    device,
                    "concordia.gtao_contacts.pipeline",
                    &pipeline_layout,
                    &module,
                    "cs_gtao",
                )
            },
        );
        self.contact_geometry = Some((pipeline, layout, kind));
        self.invalidate_history();
        Ok(())
    }
}

impl SsaoRenderer {
    pub(crate) fn concordia_gtao_source() -> RenderResult<String> {
        let mut source = GTAO_SHADER_SRC.replace("\r\n", "\n");
        for (anchor, replacement) in [
            (
                r###"        let angle = (f32(d) / f32(direction_count)) * PI + angle_offset;
"###,
                r###"        let angle = (f32(d) / f32(direction_count)) * TWO_PI + angle_offset;
"###,
            ),
            (
                r###"        var horizon_cos = -1.0;
"###,
                r###"        var blocked_fraction = 0.0;
"###,
            ),
            (
                r###"            let step_px = r_screen * (f32(s) / f32(steps_per_direction));
"###,
                r###"            let fraction = f32(s) / f32(steps_per_direction);
            let step_px = r_screen * fraction * fraction;
"###,
            ),
            (
                r###"            let sample_pos = reconstruct_view_pos_linear(sample_uv, sample_depth);
"###,
                r###"            if (sample_depth <= 0.0) { continue; }
            // Device depth belongs to the sampled texel centre. Reconstructing
            // at the continuous search UV invents a horizon on a flat plane.
            let sample_center = (vec2<f32>(sample_pixel) + 0.5) / vec2<f32>(dims);
            let sample_pos = reconstruct_view_pos_linear(sample_center, sample_depth);
"###,
            ),
            (
                r###"            let h_cos = dot(horizon_vec / max(horizon_len, 1e-4), view_normal);
"###,
                r###"            // Use the existing world-space bias for GTAO as for SSAO.
            // It removes reconstruction self-occlusion on a planar receiver.
            let normal_distance = max(dot(horizon_vec, view_normal) - settings.bias, 0.0);
            let h_cos = normal_distance / max(horizon_len, 1e-4);
"###,
            ),
            (
                r###"            horizon_cos = max(horizon_cos, h_cos * attenuation);
"###,
                r###"            let positive_horizon = clamp(h_cos, 0.0, 1.0);
            blocked_fraction = max(blocked_fraction, positive_horizon * positive_horizon * attenuation);
"###,
            ),
            (
                r###"        let horizon_angle = acos(clamp(horizon_cos, -1.0, 1.0));
        visibility += sin(horizon_angle) - horizon_angle * cos(horizon_angle) + 0.5 * PI;
"###,
                r###"        // h = dot(normal, horizon direction) = sin(elevation above the
        // tangent plane). The cosine-weighted blocked hemisphere fraction
        // in this azimuth is h^2. A tangent horizon therefore leaves exactly
        // unit visibility; a horizon at the normal blocks the whole slice.
        visibility += 1.0 - clamp(blocked_fraction, 0.0, 1.0);
"###,
            ),
            (
                r###"    visibility = visibility / (f32(direction_count) * PI);
    let ao_raw = 1.0 - clamp(visibility * settings.intensity, 0.0, 1.0);
"###,
                r###"    visibility = visibility / f32(direction_count);
    let ao_raw = 1.0 - clamp((1.0 - visibility) * settings.intensity, 0.0, 1.0);
"###,
            ),
        ] {
            reject_if!(source.matches(anchor).count() != 1 => crate::core::error::RenderError::render(
                "CONCORDIA GTAO specialization anchor changed",
            ));
            source = source.replacen(anchor, replacement, 1);
        }
        source = super::super::concordia_reconstruction(
            &source,
            "camera",
            "reconstruct_view_pos_linear",
        )?;
        source = source.replace(
            "let z_lin = -view_pos.z;",
            "let z_lin = select(-view_pos.z, 1.0, camera.proj_matrix[3][3] != 0.0);",
        );
        Ok(source)
    }

    pub(crate) fn configure_concordia_gtao(&mut self, device: &Device) -> RenderResult<()> {
        let filter_source =
            include_str!("../../../shaders/filters/bilateral_separable.wgsl").replace("\r\n", "\n");
        let anchor = "let result = sum / weight_sum;";
        reject_if!(filter_source.matches(anchor).count() != 2 =>
            crate::core::error::RenderError::render("CONCORDIA bilateral anchors changed"));
        let filter_source =
            filter_source.replace(anchor, "let result = clamp(sum / weight_sum, 0.0, 1.0);");
        let filter = device.registered_shader("concordia.ao_filter.shader", &filter_source);
        let filter_layout =
            device.layout_for("concordia.ao_filter.layout", &self.layouts.blur_bind_group_layout);
        self.pipelines.blur_h_pipeline = effect_pipeline_with_layout(
            device,
            "concordia.ao_filter.h",
            &filter_layout,
            &filter,
            "cs_blur_h",
        );
        self.pipelines.blur_v_pipeline = effect_pipeline_with_layout(
            device,
            "concordia.ao_filter.v",
            &filter_layout,
            &filter,
            "cs_blur_v",
        );
        self.concordia = true;
        let source = Self::concordia_gtao_source()?;
        self.pipelines.gtao_pipeline = crate::core::shader_registry::with_error_scope(
            device,
            "concordia.gtao.pipeline",
            || {
                let module = device.registered_shader("concordia.gtao.shader", &source);
                let layout =
                    device.layout_for("concordia.gtao.layout", &self.layouts.ssao_bind_group_layout);
                effect_pipeline_with_layout(
                    device,
                    "concordia.gtao.pipeline",
                    &layout,
                    &module,
                    "cs_gtao",
                )
            },
        );
        Ok(())
    }
}
