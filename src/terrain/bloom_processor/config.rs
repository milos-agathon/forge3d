settings_with_defaults! {
    /// Bloom configuration for terrain rendering
    #[derive(Debug, Clone, Copy)]
    pub struct TerrainBloomConfig {
        /// Enabled flag (false = passthrough, identical output)
        pub enabled: bool = false,
        /// Brightness threshold for bloom extraction (default 1.5 = HDR only)
        pub threshold: f32 = 1.5,
        /// Softness of threshold transition (0.0 = hard, 1.0 = very soft)
        pub softness: f32 = 0.5,
        /// Bloom intensity when compositing (0.0-1.0+)
        pub intensity: f32 = 0.3,
        /// Blur radius multiplier (affects spread)
        pub radius: f32 = 1.0,
    }
}
