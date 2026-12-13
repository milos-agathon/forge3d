#[derive(Clone)]
pub struct VTLayerFamilyNative {
    // Python accepts "albedo", "normal", and "mask". The terrain VT runtime
    // pages all enabled families in one atlas/page-table layout.
    pub family: String,
    pub virtual_size: (u32, u32),
    pub tile_size: u32,
    pub tile_border: u32,
    pub fallback: [f32; 4],
}

settings_with_defaults! {
    #[derive(Clone)]
    pub struct TerrainVTSettingsNative {
        pub enabled: bool = false,
        pub layers: Vec<VTLayerFamilyNative> = vec![],
        pub atlas_size: u32 = 4096,
        pub residency_budget_mb: f32 = 256.0,
        pub max_mip_levels: u32 = 8,
        pub use_feedback: bool = true,
    }
}
