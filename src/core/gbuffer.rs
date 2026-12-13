//! GBuffer system for deferred rendering and screen-space effects
//!
//! Provides depth, normals, and material data for screen-space techniques
//! such as SSAO/GTAO, SSGI, and SSR. The default configuration encodes:
//!   - `depth_texture`   : `R32Float` linear view-space depth (>0 for geometry)
//!   - `normal_texture`  : `Rgba16Float` with view-space normal in `xyz` and
//!                         perceptual roughness in `w` (both mapped to [0,1])
//!   - `material_texture`: `Rgba8Unorm` with diffuse/base color in `rgb` and
//!                         metallic factor in `a` (both in [0,1])
//!   - `velocity_texture`: `Rg16Float` screen-space motion vectors for TAA (P1.1)

use crate::core::gpu_types::DeviceSetup as _;
use super::{error::RenderResult, resource_tracker::{tracked_create_texture, TrackedTexture}};
use wgpu::*;

settings_with_defaults! {
    /// GBuffer configuration
    #[derive(Debug, Clone)]
    pub struct GBufferConfig {
        /// Width of GBuffer
        pub width: u32 = 1920,
        /// Height of GBuffer
        pub height: u32 = 1080,
        /// Format for depth buffer
        // R32Float supports both RENDER_ATTACHMENT and STORAGE_BINDING (needed for HZB mip generation)
        // R16Float doesn't support STORAGE_BINDING on most platforms
        pub depth_format: TextureFormat = TextureFormat::R32Float,
        /// Format for normal buffer
        pub normal_format: TextureFormat = TextureFormat::Rgba16Float,
        /// Format for material/albedo buffer
        pub material_format: TextureFormat = TextureFormat::Rgba8Unorm,
        /// Format for velocity buffer (P1.1: motion vectors for TAA)
        // P1.1: Rg16Float for 2D screen-space velocity (sufficient precision for TAA)
        pub velocity_format: TextureFormat = TextureFormat::Rg16Float,
        /// Whether to use half-precision formats
        pub use_half_precision: bool = true,
    }
}

/// GBuffer textures for deferred rendering
pub struct GBuffer {
    /// Depth texture (linear view-space depth; cleared to 0.0 for background)
    pub depth_texture: TrackedTexture,
    pub depth_view: TextureView,

    /// Normal texture (view-space normals encoded into [0,1], plus roughness in alpha)
    pub normal_texture: TrackedTexture,
    pub normal_view: TextureView,

    /// Material/albedo texture (diffuse/base color in RGB, metallic in alpha)
    pub material_texture: TrackedTexture,
    pub material_view: TextureView,

    /// P1.1: Velocity texture (screen-space motion vectors for TAA/motion blur)
    pub velocity_texture: TrackedTexture,
    pub velocity_view: TextureView,

    /// Optional position reconstruction texture (if not reconstructing from depth)
    pub position_texture: Option<TrackedTexture>,
    pub position_view: Option<TextureView>,

    /// Configuration
    config: GBufferConfig,
}

impl GBuffer {
    /// Create new GBuffer
    pub fn new(device: &Device, config: GBufferConfig) -> RenderResult<Self> {
        Self::new_with_readback(device, config, false)
    }

    pub(crate) fn new_with_readback(
        device: &Device,
        config: GBufferConfig,
        readback: bool,
    ) -> RenderResult<Self> {
        use crate::core::gpu_types::extent_2d;
        // Create depth texture (single mip; HZB is built into a separate texture)
        let depth_mips = 1u32;
        let depth_texture = tracked_create_texture(
            device,
            &crate::core::gpu_types::descriptor::mip_chain(
                Some("gbuffer_depth"), extent_2d(config.width, config.height),
                depth_mips, config.depth_format,
                TextureUsages::TEXTURE_BINDING
                    | TextureUsages::RENDER_ATTACHMENT
                    | select_value!(readback =>
                        TextureUsages::COPY_SRC; otherwise TextureUsages::empty()),
            ),
        )?;
        // Render attachments must have exactly one mip level
        let depth_view = depth_texture.create_view(&TextureViewDescriptor {
            label: Some("gbuffer_depth_mip0"),
            format: Some(config.depth_format),
            dimension: Some(TextureViewDimension::D2),
            mip_level_count: Some(1),
            array_layer_count: Some(1),
            ..Default::default()
        });

        // Create normal texture
        let normal_texture = device.tracked_sampled_readback_target(
            "gbuffer_normal", [config.width, config.height], config.normal_format,
        )?;
        let normal_view = normal_texture.default_view();

        // Create material texture
        let material_texture = device.tracked_sampled_readback_target(
            "gbuffer_material", [config.width, config.height], config.material_format,
        )?;
        let material_view = material_texture.default_view();

        // P1.1: Create velocity texture for motion vectors
        let velocity_texture = device.tracked_sampled_readback_target(
            "gbuffer_velocity", [config.width, config.height], config.velocity_format,
        )?;
        let velocity_view = velocity_texture.default_view();

        Ok(Self {
            depth_texture,
            depth_view,
            normal_texture,
            normal_view,
            material_texture,
            material_view,
            velocity_texture,
            velocity_view,
            position_texture: None,
            position_view: None,
            config,
        })
    }

    /// Geometry MRT contract shared by terrain and opaque instanced meshes.
    /// HDR color + material + normal/roughness + linear depth + velocity uses
    /// 32 bytes/sample including the aligned layer-kind attachment, within WebGPU's default color-attachment budget.
    pub(crate) fn geometry_targets(color_format: TextureFormat) -> [Option<ColorTargetState>; 6] {
        let config = GBufferConfig::default();
        [
            color_format,
            config.material_format,
            config.normal_format,
            config.depth_format,
            config.velocity_format,
            TextureFormat::R8Uint,
        ]
        .map(|format| {
            Some(ColorTargetState::from(format))
        })
    }

    pub(crate) fn geometry_attachments<'a>(
        &'a self,
        color: &'a TextureView,
        color_load: LoadOp<Color>,
        load_geometry: bool,
        surface_kind: &'a TextureView,
    ) -> [Option<RenderPassColorAttachment<'a>>; 6] {
        use crate::core::gpu_types::color_attachment;
        let attachment = |view, load| {
            Some(color_attachment(view, load))
        };
        let geometry_load = select_value!(load_geometry =>
            LoadOp::Load; otherwise LoadOp::Clear(Color::TRANSPARENT));
        [
            attachment(color, color_load),
            attachment(&self.material_view, geometry_load),
            attachment(&self.normal_view, geometry_load),
            attachment(&self.depth_view, geometry_load),
            attachment(&self.velocity_view, geometry_load),
            attachment(surface_kind, geometry_load),
        ]
    }

    /// Resize GBuffer
    pub fn resize(&mut self, device: &Device, width: u32, height: u32) -> RenderResult<()> {
        assign_fields!(self.config; locals => width, height);

        // Recreate textures
        let new_gbuffer = Self::new(device, self.config.clone())?;
        *self = new_gbuffer;

        Ok(())
    }

    /// Get configuration
    pub fn config(&self) -> &GBufferConfig {
        &self.config
    }

    /// Get dimensions
    pub fn dimensions(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }
}
