settings_with_defaults! {
    /// Bloom effect configuration
    #[derive(Debug, Clone, Copy)]
    pub struct BloomConfig {
        /// Enabled flag (false = passthrough, no bloom)
        pub enabled: bool = false,
        /// Brightness threshold for bloom extraction (default 1.5 = HDR only)
        pub threshold: f32 = 1.5,
        /// Softness of threshold transition (0.0 = hard, 1.0 = very soft)
        pub softness: f32 = 0.5,
        /// Bloom intensity/strength when compositing (0.0-1.0+)
        pub strength: f32 = 0.3,
        /// Blur radius multiplier (affects spread)
        pub radius: f32 = 1.0,
    }
}
