settings_with_defaults! {
    #[derive(Clone)]
    pub struct TonemapSettingsNative {
        pub operator_index: u32 = 2,
        pub white_point: f32 = 4.0,
        pub lut_enabled: bool = false,
        pub lut_path: Option<String> = None,
        pub lut_strength: f32 = 1.0,
        pub white_balance_enabled: bool = false,
        pub temperature: f32 = 6500.0,
        pub tint: f32 = 0.0,
    }
}

impl TonemapSettingsNative {
    pub fn operator_from_str(s: &str) -> u32 {
        match s.to_lowercase().as_str() {
            "reinhard" => 0,
            "reinhard_extended" => 1,
            "aces" => 2,
            "uncharted2" => 3,
            "exposure" => 4,
            _ => 2,
        }
    }
}
