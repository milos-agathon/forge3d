use wgpu::TextureFormat;

/// HDR tone mapping operators
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ToneMappingOperator {
    /// Simple Reinhard tone mapping: color / (color + 1)
    #[default]
    Reinhard = 0,
    /// Extended Reinhard with white point: color * (1 + color/white²) / (1 + color)
    ReinhardExtended = 1,
    /// Filmic ACES tone mapping
    Aces = 2,
    /// Uncharted 2 filmic tone mapping
    Uncharted2 = 3,
    /// Linear exposure-based mapping
    Exposure = 4,
}

settings_with_defaults! {
    /// HDR off-screen pipeline configuration
    #[derive(Debug, Clone)]
    pub struct HdrOffscreenConfig {
        pub width: u32 = 512,
        pub height: u32 = 512,
        pub hdr_format: TextureFormat = TextureFormat::Rgba16Float,
        pub ldr_format: TextureFormat = TextureFormat::Rgba8UnormSrgb,
        pub tone_mapping: ToneMappingOperator = ToneMappingOperator::Reinhard,
        pub exposure: f32 = 1.0,
        pub white_point: f32 = 4.0,
        pub gamma: f32 = 2.2,
        pub sample_count: u32 = 1,
    }
}

/// Tone mapping uniforms for GPU
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ToneMappingUniforms {
    pub exposure: f32,
    pub white_point: f32,
    pub gamma: f32,
    pub operator_index: u32, // 0=Reinhard, 1=ReinhardExtended, 2=ACES, etc.
}
