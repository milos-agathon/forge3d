settings_with_defaults! {
    /// Configuration for HDR texture creation
    #[derive(Debug, Clone)]
    pub struct HdrTextureConfig {
        pub label: Option<String> = None,
        pub width: u32 = 1,
        pub height: u32 = 1,
        pub format: HdrFormat = HdrFormat::Rgba32Float,
        pub usage: wgpu::TextureUsages = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        pub generate_mipmaps: bool = false,
    }
}

/// HDR texture format options
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HdrFormat {
    Rgba16Float,
    Rgba32Float,
}

impl HdrFormat {
    pub fn to_wgpu(self) -> wgpu::TextureFormat {
        match self {
            HdrFormat::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
            HdrFormat::Rgba32Float => wgpu::TextureFormat::Rgba32Float,
        }
    }

    pub fn bytes_per_pixel(self) -> usize {
        crate::core::texture_layout::FormatLayout::new(self.to_wgpu()).resident_bytes_per_block
            as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            HdrFormat::Rgba16Float => "Rgba16Float",
            HdrFormat::Rgba32Float => "Rgba32Float",
        }
    }
}

/// Created HDR texture with associated resources
pub struct HdrTexture {
    pub texture: crate::core::resource_tracker::TrackedTexture,
    pub view: wgpu::TextureView,
    pub format: HdrFormat,
    pub width: u32,
    pub height: u32,
}

impl HdrTexture {
    pub fn pixel_count(&self) -> usize {
        (self.width * self.height) as usize
    }

    pub fn size_bytes(&self) -> usize {
        crate::core::texture_layout::resident_2d_size(
            self.width,
            self.height,
            self.format.to_wgpu(),
        ) as usize
    }

    pub fn create_sampler(
        &self,
        linear_filtering: bool,
    ) -> crate::core::error::RenderResult<wgpu::Sampler> {
        let g = crate::core::gpu::try_ctx()?;
        let filter = select_value!(linear_filtering =>
            wgpu::FilterMode::Linear; otherwise wgpu::FilterMode::Nearest);

        Ok(g.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hdr-texture-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: filter,
            min_filter: filter,
            mipmap_filter: wgpu::FilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: f32::MAX,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        }))
    }
}
