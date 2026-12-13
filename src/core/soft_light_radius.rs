// B12: Soft Light Radius (Raster) - Core Rust implementation
// Provides soft light radius control with configurable falloff for raster lighting

use crate::core::{gpu_types::DeviceSetup as _, error::RenderResult};
use crate::core::resource_tracker::TrackedBuffer;
use bytemuck::{Pod, Zeroable};

/// Light falloff modes for soft radius control
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SoftLightFalloffMode {
    Linear = 0,
    #[default]
    Quadratic = 1,
    Cubic = 2,
    Exponential = 3,
}

settings_with_defaults! {
    /// Uniform data structure for soft light radius (matches WGSL layout exactly)
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Pod, Zeroable)]
    pub struct SoftLightRadiusUniforms {
        // Light position and intensity (16 bytes)
        pub light_position: [f32; 3] = [0.0, 10.0, 0.0],
        pub light_intensity: f32 = 1.0,

        // Radius parameters (16 bytes)
        pub inner_radius: f32 = 5.0,     // Distance where light starts to falloff
        pub outer_radius: f32 = 20.0,     // Distance where light reaches zero
        pub falloff_exponent: f32 = 2.0, // Controls falloff curve steepness
        pub edge_softness: f32 = 1.0,    // Additional softening factor for edges

        // Color and control (16 bytes)
        pub light_color: [f32; 3] = [1.0, 1.0, 1.0],
        pub enabled: f32 = 1.0, // 0.0=disabled, 1.0=enabled

        // Quality and modes (16 bytes)
        pub falloff_mode: u32 = SoftLightFalloffMode::Quadratic as u32,    // SoftLightFalloffMode as u32
        pub shadow_softness: f32 = 0.5, // Softness for shadow edges
        pub _pad0: f32 = 0.0,
        pub _pad1: f32 = 0.0,
    }
}

/// Predefined soft light configurations
#[derive(Debug, Clone, Copy)]
pub enum SoftLightPreset {
    /// Harsh spotlight with sharp edges
    Spotlight,
    /// Soft area light with gentle falloff
    AreaLight,
    /// Ambient light with very soft edges
    AmbientLight,
    /// Candle-like point light
    Candle,
    /// Street lamp with medium softness
    StreetLamp,
}

impl SoftLightPreset {
    pub fn to_uniforms(self) -> SoftLightRadiusUniforms {
        repeat_calls! { match self;
            using [record SoftLightRadiusUniforms;
                fields (
                    light_position, light_intensity, inner_radius, outer_radius, falloff_exponent,
                    edge_softness, light_color, enabled, falloff_mode, shadow_softness,
                )
                after (_pad0: 0.0, _pad1: 0.0)
            ];
            Self::Spotlight => (
                [0.0, 15.0, 0.0], 2.0, 2.0, 15.0, 4.0, 0.2, [1.0, 1.0, 0.9], 1.0,
                SoftLightFalloffMode::Exponential as u32, 0.1,
            ),
            Self::AreaLight => (
                [0.0, 8.0, 0.0], 1.5, 8.0, 25.0, 1.5, 3.0, [1.0, 0.95, 0.9], 1.0,
                SoftLightFalloffMode::Quadratic as u32, 0.8,
            ),
            Self::AmbientLight => (
                [0.0, 20.0, 0.0], 0.8, 15.0, 50.0, 1.0, 5.0, [0.9, 0.95, 1.0], 1.0,
                SoftLightFalloffMode::Linear as u32, 1.0,
            ),
            Self::Candle => (
                [0.0, 2.0, 0.0], 1.2, 1.0, 8.0, 3.0, 0.5, [1.0, 0.7, 0.4], 1.0,
                SoftLightFalloffMode::Cubic as u32, 0.3,
            ),
            Self::StreetLamp => (
                [0.0, 12.0, 0.0], 1.8, 5.0, 30.0, 2.5, 2.0, [1.0, 0.9, 0.7], 1.0,
                SoftLightFalloffMode::Quadratic as u32, 0.6,
            ),
        }
    }
}

/// Core renderer for soft light radius effects
pub struct SoftLightRadiusRenderer {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    uniforms_buffer: TrackedBuffer,
    bind_group: Option<wgpu::BindGroup>,
    uniforms: SoftLightRadiusUniforms,
}

impl SoftLightRadiusRenderer {
    pub fn new(device: &wgpu::Device) -> RenderResult<Self> {
        use crate::core::gpu_types::{descriptor, layout};
        // Load shader
        let shader = device.registered_shader(
            "soft_light_radius_shader", include_str!("../shaders/soft_light_radius.wgsl"),
        );

        // Create bind group layout
        let bind_group_layout = device.bind_group_layout(
            "soft_light_radius_bind_group_layout",
            &layout::uniform_fragment_texture_sampler(wgpu::ShaderStages::FRAGMENT),
        );

        // Create pipeline layout
        let pipeline_layout =
            device.layout_for("soft_light_radius_pipeline_layout", &bind_group_layout);

        // Create render pipeline for single light
        let pipeline = descriptor::fullscreen_main(
            device, "soft_light_radius_pipeline",
            &pipeline_layout, &shader,
            descriptor::additive_target(wgpu::TextureFormat::Rgba8UnormSrgb),
        );

        // Create uniforms buffer
        let uniforms = SoftLightRadiusUniforms::default();
        let uniforms_buffer = device
            .tracked_updatable_uniform("soft_light_radius_uniforms", &[uniforms])?;

        Ok(Self {
            pipeline,
            bind_group_layout,
            uniforms_buffer,
            bind_group: None,
            uniforms,
        })
    }

    field_setters! {
        /// Set light position
        pub fn set_light_position(&mut self, position: [f32; 3]) => uniforms.light_position;

        /// Set light intensity
        pub fn set_light_intensity(&mut self, intensity: f32) => uniforms.light_intensity;

        /// Set light color
        pub fn set_light_color(&mut self, color: [f32; 3]) => uniforms.light_color;
    }

    /// Set inner radius where light starts to falloff
    pub fn set_inner_radius(&mut self, radius: f32) {
        self.uniforms.inner_radius = radius.max(0.0);
    }

    /// Set outer radius where light reaches zero
    pub fn set_outer_radius(&mut self, radius: f32) {
        self.uniforms.outer_radius = radius.max(self.uniforms.inner_radius + 0.1);
    }

    /// Set falloff exponent for curve control
    pub fn set_falloff_exponent(&mut self, exponent: f32) {
        self.uniforms.falloff_exponent = exponent.max(0.1);
    }

    /// Set edge softness factor
    pub fn set_edge_softness(&mut self, softness: f32) {
        self.uniforms.edge_softness = softness.max(0.0);
    }

    /// Set falloff mode
    pub fn set_falloff_mode(&mut self, mode: SoftLightFalloffMode) {
        self.uniforms.falloff_mode = mode as u32;
    }

    /// Set shadow softness
    pub fn set_shadow_softness(&mut self, softness: f32) {
        self.uniforms.shadow_softness = softness.clamp(0.0, 2.0);
    }

    /// Enable or disable soft light radius
    pub fn set_enabled(&mut self, enabled: bool) {
        self.uniforms.enabled = if enabled { 1.0 } else { 0.0 };
    }

    /// Apply a preset configuration
    pub fn apply_preset(&mut self, preset: SoftLightPreset) {
        self.uniforms = preset.to_uniforms();
    }

    /// Update uniforms buffer
    pub fn update_uniforms(&self, queue: &wgpu::Queue) {
        queue.write_buffer(&self.uniforms_buffer, 0, bytemuck::bytes_of(&self.uniforms));
    }

    /// Create bind group with depth texture
    pub fn create_bind_group(
        &mut self,
        device: &wgpu::Device,
        depth_texture: &wgpu::TextureView,
        depth_sampler: &wgpu::Sampler,
    ) {
        self.bind_group = Some(device.bind_buffer_texture(
            "soft_light_radius_bind_group", &self.bind_group_layout,
            &self.uniforms_buffer, depth_texture, depth_sampler,
        ));
    }

    /// Render soft light radius effect
    pub fn render<'a>(&'a self, render_pass: &mut wgpu::RenderPass<'a>, use_soft_shadows: bool) {
        let _ = use_soft_shadows;
        if let Some(bind_group) = &self.bind_group {
            render_pass.set_pipeline(&self.pipeline);
            render_pass.set_bind_group(0, bind_group, &[]);
            render_pass.draw(0..3, 0..1); // Full-screen triangle
        }
    }

    /// Get current uniforms for inspection
    pub fn uniforms(&self) -> &SoftLightRadiusUniforms {
        &self.uniforms
    }

    /// Calculate effective light range
    pub fn effective_range(&self) -> f32 {
        self.uniforms.outer_radius + self.uniforms.edge_softness
    }

    /// Check if point is within light influence
    pub fn affects_point(&self, point: [f32; 3]) -> bool {
        let [dx, dy, dz] = [0, 1, 2].map(|i| point[i] - self.uniforms.light_position[i]);
        let distance_sq = dx * dx + dy * dy + dz * dz;
        let range = self.effective_range();
        distance_sq <= range * range
    }
}
