// src/core/overlays.rs
// Native overlay compositor for drape overlays and altitude color ramp.
// Draws a fullscreen quad with alpha blending onto the scene color target.

use crate::core::error::OrError as _;
use crate::core::gpu_types::{DeviceSetup as _, layout as gpu_layout, binding};
use glam::Mat4;
use std::sync::Arc;
use wgpu::{
    BindGroup, BindGroupLayout, BindingType, Buffer, BufferBindingType, Device, Queue,
    RenderPipeline, Sampler, SamplerBindingType, ShaderStages, TextureFormat, TextureSampleType,
    TextureView, TextureViewDimension,
};

use crate::core::error::RenderResult;
use crate::core::resource_tracker::{
    tracked_empty_uniform_buffer, StorageBufferUsage, TrackedBuffer, TrackedTexture,
};

settings_with_defaults! {
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct OverlayUniforms {
        // reserved for future (e.g., 3D text quads)
        pub view_proj: [[f32; 4]; 4] = Mat4::IDENTITY.to_cols_array_2d(),
        // x: overlay_enabled, y: overlay_alpha, z: altitude_enabled, w: altitude_alpha
        pub overlay_params: [f32; 4] = [0.0, 1.0, 0.0, 0.35],
        // x: uv_offset_x, y: uv_offset_y, z: uv_scale_x, w: uv_scale_y
        pub overlay_uv: [f32; 4] = [0.0, 0.0, 1.0, 1.0],
        // x: contour_enabled, y: interval, z: thickness_mul, w: unused
        pub contour_params: [f32; 4] = [0.0, 0.1, 1.0, 0.0],
        pub contour_color: [f32; 4] = [0.0, 0.0, 0.0, 0.75],  // rgba for contour lines
        // M5: Vector overlay depth and halo parameters
        // M5: Depth and halo disabled by default
        // x: depth_test_enabled, y: depth_bias, z: depth_bias_slope, w: pad
        pub depth_params: [f32; 4] = [0.0, 0.001, 1.0, 0.0],
        // x: halo_enabled, y: halo_width, z: halo_blur, w: pad
        pub halo_params: [f32; 4] = [0.0, 2.0, 1.0, 0.0],
        pub halo_color: [f32; 4] = [0.0, 0.0, 0.0, 0.5],   // rgba for halo/outline
    }
}

pub struct OverlayRenderer {
    pub uniforms: OverlayUniforms,
    pub uniform_buffer: TrackedBuffer,
    pub bind_group_layout: BindGroupLayout,
    pub bind_group: BindGroup,
    pub pipeline: RenderPipeline,

    // resources
    pub overlay_tex: Option<TrackedTexture>,
    pub overlay_view: Option<TextureView>,
    pub overlay_sampler: Sampler,
    pub height_sampler: Sampler,
    // M5: Depth sampler for terrain occlusion
    pub depth_sampler: Sampler,
    pub(crate) shared_surface_kind: Option<Arc<TextureView>>,
    pub(crate) linear_light: bool,

    // formats
    pub overlay_format: TextureFormat,
}

impl OverlayRenderer {
    pub fn new(
        device: &Device,
        color_format: TextureFormat,
        height_filterable: bool,
    ) -> RenderResult<Self> {
        Self::new_internal(device, color_format, height_filterable, false, false)
    }

    pub(crate) fn new_shared_depth(
        device: &Device,
        color_format: TextureFormat,
        linear_light: bool,
    ) -> RenderResult<Self> {
        Self::new_internal(device, color_format, false, true, linear_light)
    }

    pub(crate) fn new_linear(
        device: &Device,
        color_format: TextureFormat,
        height_filterable: bool,
    ) -> RenderResult<Self> {
        Self::new_internal(device, color_format, height_filterable, false, true)
    }

    fn new_internal(
        device: &Device,
        color_format: TextureFormat,
        height_filterable: bool,
        shared_depth: bool,
        linear_light: bool,
    ) -> RenderResult<Self> {
        use crate::core::gpu_types::{descriptor, layout};
        let uniforms = OverlayUniforms::default();
        let uniform_buffer = tracked_empty_uniform_buffer::<OverlayUniforms>(
            device,
            "overlay_uniforms",
        )?;

        let bind_group_layout = device.bind_group_layout(
            "overlay_bgl",
            &[
                // uniforms
                layout::uniform(0, ShaderStages::FRAGMENT),
                // overlay texture (optional: will bind a 1x1 if none)
                layout::filterable_texture_2d(1, ShaderStages::FRAGMENT),
                // overlay sampler
                layout::filtering_sampler(2, ShaderStages::FRAGMENT),
                // height view (optional)
                gpu_layout::float_texture_2d(3, ShaderStages::FRAGMENT, height_filterable),
                // height sampler (non-filtering)
                gpu_layout::sampler(
                    4,
                    ShaderStages::FRAGMENT,
                    select_value!(height_filterable =>
                        SamplerBindingType::Filtering; otherwise SamplerBindingType::NonFiltering),
                ),
                // E1: Page table storage buffer (read-only)
                gpu_layout::layout_entry(
                    5,
                    ShaderStages::FRAGMENT,
                    if shared_depth {
                        BindingType::Texture {
                            multisampled: false,
                            view_dimension: TextureViewDimension::D2,
                            sample_type: TextureSampleType::Uint,
                        }
                    } else {
                        BindingType::Buffer {
                            ty: BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        }
                    },
                ),
                // Shared GBuffer depth is R32Float, which is not filterable.
                gpu_layout::float_texture_2d(6, ShaderStages::FRAGMENT, !shared_depth),
                gpu_layout::float_texture_2d(8, ShaderStages::FRAGMENT, height_filterable),
                // M5: Depth sampler
                layout::filtering_sampler(7, ShaderStages::FRAGMENT),
            ],
        );

        // Create default 1x1 white overlay and height views to bind initially
        let overlay_sampler = device.linear_sampler("overlay_sampler", wgpu::FilterMode::Nearest);
        let height_sampler = device.create_sampler(&descriptor::height_sampler(
            "overlay_height_sampler", height_filterable,
        ));

        // M5: Depth sampler for terrain occlusion testing
        let depth_sampler = device.linear_sampler("overlay_depth_sampler", wgpu::FilterMode::Nearest);

        // Dummy 1x1 RGBA texture for overlay
        let dummy_tex =
            device.tracked_sampled_upload("overlay_dummy", [1, 1], TextureFormat::Rgba8Unorm)?;
        let dummy_view = dummy_tex.default_view();
        let shared_surface_kind = if shared_depth {
            let texture = device.tracked_sampled_texture(
                "overlay_surface_kind_dummy", [1, 1], TextureFormat::R8Uint,
            )?;
            Some(Arc::new(texture.create_view(&Default::default())))
        } else {
            None
        };

        // Dummy 1x1 storage buffer for page table when not provided
        let pt_dummy = StorageBufferUsage::COPY_DST
            .allocate(device, "overlay_page_table_dummy", std::mem::size_of::<[u32; 8]>() as u64)?;

        let bind_group = device.bind_group(
            "overlay_bg",
            &bind_group_layout,
            &[
                binding::resource(0, uniform_buffer.as_entire_binding()),
                binding::texture(1, &dummy_view),
                binding::sampler(2, &overlay_sampler),
                binding::texture(3, &dummy_view),
                binding::sampler(4, &height_sampler),
                binding::texture(8, &dummy_view),
                binding::resource(
                    5,
                    shared_surface_kind
                        .as_ref()
                        .map(|view| wgpu::BindingResource::TextureView(view))
                        .unwrap_or_else(|| pt_dummy.as_entire_binding()),
                ),
                // M5: Depth texture is bound at render time; use a dummy view here.
                binding::texture(6, &dummy_view),
                binding::sampler(7, &depth_sampler),
            ],
        );

        let source = overlay_shader_source(shared_depth, linear_light)?;
        let module = crate::core::shader_registry::create_labeled_shader_module(
            device,
            if linear_light {
                select_value!(shared_depth =>
                    "concordia.overlays.linear.shader"; otherwise "overlays_linear_shader")
            } else if shared_depth {
                "concordia.overlays.shader"
            } else {
                "overlays_shader"
            },
            &source,
        );

        let pipeline_layout = device.pipeline_layout("overlays_pl", &[&bind_group_layout]);

        let pipeline = descriptor::fullscreen_pipeline(
            device, "overlays_pipeline",
            Some(&pipeline_layout), &module,
            "vs_fullscreen",
            if linear_light { "fs_overlay_linear" } else { "fs_overlay" },
            descriptor::blended_color_target(
                color_format,
                select_value! {
                    linear_light => wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING;
                    otherwise wgpu::BlendState::ALPHA_BLENDING,
                },
            ),
        );

        Ok(Self {
            uniforms,
            uniform_buffer,
            bind_group_layout,
            bind_group,
            pipeline,
            overlay_tex: None,
            overlay_view: None,
            overlay_sampler,
            height_sampler,
            depth_sampler,
            shared_surface_kind,
            linear_light,
            // Contract: the bound overlay texture's storage encoding must match
            // the render target's (unorm target -> unorm texture, srgb target
            // -> srgb texture) so sampled colors pass through overlays.wgsl
            // without a one-sided sRGB round-trip.
            overlay_format: TextureFormat::Rgba8Unorm,
        })
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.uniforms.overlay_params[0] = if enabled { 1.0 } else { 0.0 };
    }
    pub fn set_overlay_alpha(&mut self, alpha: f32) {
        self.uniforms.overlay_params[1] = alpha.clamp(0.0, 1.0);
    }
    pub fn set_altitude_enabled(&mut self, enabled: bool) {
        self.uniforms.overlay_params[2] = if enabled { 1.0 } else { 0.0 };
    }
    pub fn set_altitude_alpha(&mut self, alpha: f32) {
        self.uniforms.overlay_params[3] = alpha.clamp(0.0, 1.0);
    }
    pub fn set_overlay_uv(&mut self, off_x: f32, off_y: f32, scale_x: f32, scale_y: f32) {
        self.uniforms.overlay_uv = [off_x, off_y, scale_x, scale_y];
    }
    pub fn set_contours_enabled(&mut self, enabled: bool) {
        self.uniforms.contour_params[0] = if enabled { 1.0 } else { 0.0 };
    }
    pub fn set_contour_interval(&mut self, interval: f32) {
        self.uniforms.contour_params[1] = interval.max(1e-6);
    }
    pub fn set_contour_thickness_mul(&mut self, thickness: f32) {
        self.uniforms.contour_params[2] = thickness.max(0.1);
    }
    pub fn set_contour_color(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.uniforms.contour_color = [
            r.clamp(0.0, 1.0),
            g.clamp(0.0, 1.0),
            b.clamp(0.0, 1.0),
            a.clamp(0.0, 1.0),
        ];
    }

    // M5: Depth testing setters
    pub fn set_depth_test_enabled(&mut self, enabled: bool) {
        self.uniforms.depth_params[0] = if enabled { 1.0 } else { 0.0 };
    }
    pub fn set_depth_bias(&mut self, bias: f32) {
        self.uniforms.depth_params[1] = bias.max(0.0);
    }
    pub fn set_depth_bias_slope(&mut self, slope: f32) {
        self.uniforms.depth_params[2] = slope.max(0.0);
    }

    // M5: Halo setters
    pub fn set_halo_enabled(&mut self, enabled: bool) {
        self.uniforms.halo_params[0] = if enabled { 1.0 } else { 0.0 };
    }
    pub fn set_halo_width(&mut self, width: f32) {
        self.uniforms.halo_params[1] = width.max(0.0);
    }
    pub fn set_halo_blur(&mut self, blur: f32) {
        self.uniforms.halo_params[2] = blur.max(0.0);
    }
    pub fn set_halo_color(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.uniforms.halo_color = [
            r.clamp(0.0, 1.0),
            g.clamp(0.0, 1.0),
            b.clamp(0.0, 1.0),
            a.clamp(0.0, 1.0),
        ];
    }

    pub fn upload_uniforms(&self, queue: &Queue) {
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&self.uniforms));
    }

    pub fn recreate_bind_group(
        &mut self,
        device: &Device,
        overlay_view: Option<&TextureView>,
        height_view: Option<&TextureView>,
        page_table: Option<&Buffer>,
        depth_view: Option<&TextureView>, // M5: Terrain depth texture for occlusion
    ) -> RenderResult<()> {
        self.recreate_covered_bind_group(
            device,
            overlay_view,
            height_view,
            page_table,
            depth_view,
            None,
        )
    }

    pub(crate) fn recreate_covered_bind_group(
        &mut self,
        device: &Device,
        overlay_view: Option<&TextureView>,
        height_view: Option<&TextureView>,
        page_table: Option<&Buffer>,
        depth_view: Option<&TextureView>, // M5: Terrain depth texture for occlusion
        coverage_view: Option<&TextureView>,
    ) -> RenderResult<()> {
        self.uniforms.contour_params[3] = f32::from(coverage_view.is_some());
        // Use 1x1 fallback views when any overlay/height/depth view is missing.
        // Prefer provided view, then stored view, else fallback.
        let use_overlay_view = overlay_view.or(self.overlay_view.as_ref());
        let (dummy_tex, dummy_view) =
            if use_overlay_view.is_none() || height_view.is_none() || depth_view.is_none() {
                let t = device.tracked_sampled_upload(
                    "overlay_dummy_tmp", [1, 1], TextureFormat::Rgba8Unorm,
                )?;
                let v = t.default_view();
                (Some(t), Some(v))
            } else {
                (None, None)
            };

        let overlay_view = use_overlay_view.unwrap_or_else(|| dummy_view.as_ref().unwrap());
        let height_view = height_view.unwrap_or_else(|| dummy_view.as_ref().unwrap());
        let depth_view = depth_view.unwrap_or_else(|| dummy_view.as_ref().unwrap());

        // Fallback dummy storage buffer if page table is not provided
        let pt_dummy = StorageBufferUsage::COPY_DST.allocate(
            device,
            "overlay_page_table_dummy_recreate",
            std::mem::size_of::<[u32; 8]>() as u64,
        )?;
        let pt_binding = page_table
            .map(|b| b.as_entire_binding())
            .unwrap_or_else(|| pt_dummy.as_entire_binding());

        self.bind_group = device.bind_group(
            "overlay_bg",
            &self.bind_group_layout,
            &[
                binding::resource(0, self.uniform_buffer.as_entire_binding()),
                binding::texture(1, overlay_view),
                binding::sampler(2, &self.overlay_sampler),
                binding::texture(3, height_view),
                binding::sampler(4, &self.height_sampler),
                binding::texture(8, coverage_view.unwrap_or(height_view)),
                binding::resource(
                    5,
                    self.shared_surface_kind
                        .as_ref()
                        .map(|view| wgpu::BindingResource::TextureView(view))
                        .unwrap_or(pt_binding),
                ),
                // M5: Depth texture for terrain occlusion
                binding::texture(6, depth_view),
                binding::sampler(7, &self.depth_sampler),
            ],
        );

        // Keep dummy_tex alive so dummy_view stays valid.
        drop(dummy_tex);
        Ok(())
    }

    /// Store overlay texture/view so GPU resources live as long as the renderer
    pub fn set_overlay_texture(&mut self, tex: TrackedTexture, view: TextureView) {
        self.overlay_tex = Some(tex);
        self.overlay_view = Some(view);
    }

    pub fn render<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        let overlay_en = self.uniforms.overlay_params[0] >= 0.5;
        let altitude_en = self.uniforms.overlay_params[2] >= 0.5;
        let contours_en = self.uniforms.contour_params[0] >= 0.5;
        return_if!(!overlay_en && !altitude_en && !contours_en);
        crate::core::shader_registry::record_shader_use("overlays_shader");
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

pub(crate) fn overlay_shader_source(shared_depth: bool, linear_light: bool) -> RenderResult<String> {
    let mut source = if shared_depth {
        shared_depth_source()?
    } else {
        include_str!("../shaders/overlays.wgsl").to_owned()
    };
    if linear_light {
        source.push('\n');
        source.push_str(crate::shader_sources::RGBA_COMPOSITE);
        source.push('\n');
        source.push_str(include_str!("../shaders/overlays_linear.wgsl"));
    }
    Ok(source)
}

/// Adapt only missing composition bindings; the authoritative coverage/blend
/// pass is shared with existing drapes and furniture.
pub(crate) fn shared_depth_source() -> RenderResult<String> {
    let mut source = include_str!("../shaders/overlays.wgsl").to_owned();
    for (before, after) in [
        (
            "var<storage, read> PageTable : array<PageTableEntry>;",
            "var PageTable : texture_2d<u32>;",
        ),
        (
            "arrayLength(&PageTable) > 0u",
            "textureDimensions(PageTable).x > 0u",
        ),
        (
            "f32(PageTable[0u].slot)",
            "f32(textureLoad(PageTable, vec2<i32>(0), 0).r)",
        ),
    ] {
        reject_if!(source.matches(before).count() != 1 =>
            crate::core::error::RenderError::Render(format!(
                "overlay surface binding contract missing: {before}"
            )));
        source = source.replacen(before, after, 1);
    }
    let begin = source.find("fn is_occluded_by_terrain(")
        .or_render_error("overlay depth contract missing")?;
    let end = source[begin..]
        .find("// M5: Sample overlay")
        .map(|offset| begin + offset)
        .or_render_error("overlay sampling contract missing")?;
    source.replace_range(begin..end, r#"fn is_occluded_by_terrain(uv: vec2<f32>, unused_depth: f32) -> bool {
  let dims = textureDimensions(depth_tex);
  let pixel = min(vec2<u32>(uv * vec2<f32>(dims)), dims - 1u);
  if (U.depth_params.x < 0.5) { return false; }
  if (U.depth_params.w > 0.5) {
    let kind = textureLoad(PageTable, pixel, 0).r;
    // Ground coverage is authored against the terrain proxy, including ridge
    // occlusion. Live building/background classification is authoritative:
    // terrain rounding cannot punch holes or reveal pixels through a wall.
    return kind != 1u;
  }
  let opaque = textureLoad(depth_tex, pixel, 0).r;
  let authored_dims = textureDimensions(height_tex);
  let authored = textureLoad(height_tex, min(vec2<u32>(uv * vec2<f32>(authored_dims)), authored_dims-1u), 0).r;
  let clip = U.view_proj * vec4<f32>(0.0, 0.0, -opaque, 1.0);
  let ndc = select(1.0, clip.z / clip.w, opaque > 0.0);
  let rounding = max(abs(ndc), 1.0) * 4.0 * 0.00000011920928955078125;
  if (opaque <= 0.0) { return false; }
  return authored > ndc + rounding;
}

"#);
    Ok(source)
}
