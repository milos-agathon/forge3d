use serde::{Deserialize, Serialize};

render_parameter_enum! {
    pub enum GiMode {
        None => "none",
        Ibl => "ibl",
        #[serde(rename = "irradiance-probes")]
        IrradianceProbes => "irradiance-probes" | "irradianceprobes" | "probes",
        Ddgi => "ddgi",
        #[serde(rename = "voxel-cone-tracing")]
        VoxelConeTracing => "voxel-cone-tracing" | "voxelconetracing" | "vct",
        Ssao => "ssao",
        Gtao => "gtao",
        Ssgi => "ssgi",
        Ssr => "ssr",
    }
    error "unknown gi mode"
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default = "GiParams::wire_defaults")]
pub struct GiParams {
    #[serde(default = "GiParams::default_modes")]
    pub modes: Vec<GiMode>,
    pub ambient_occlusion_strength: f32,

    // P5.1: SSAO/GTAO parameters
    pub ssao_radius: f32,
    pub ssao_intensity: f32,
    #[serde(default = "GiParams::default_ssao_technique")]
    pub ssao_technique: String, // "ssao" or "gtao"
    pub ssao_temporal_enabled: bool,
    #[serde(alias = "ssao_composite")]
    pub ssao_composite_enabled: bool,
    pub ssao_mul: f32,
}

impl Default for GiParams {
    fn default() -> Self {
        Self {
            modes: Self::default_modes(),
            ssao_technique: Self::default_ssao_technique(),
            ..Self::wire_defaults()
        }
    }
}

impl GiParams {
    // Serde fills owned defaults only for omitted fields.
    fn wire_defaults() -> Self {
        Self {
            modes: Vec::new(),
            ambient_occlusion_strength: 1.0,
            ssao_radius: 0.5,
            ssao_intensity: 1.0,
            ssao_technique: String::new(),
            ssao_temporal_enabled: false,
            ssao_composite_enabled: true,
            ssao_mul: 1.0,
        }
    }

    fn default_modes() -> Vec<GiMode> {
        vec![GiMode::None]
    }

    fn default_ssao_technique() -> String {
        "ssao".to_string()
    }
}

settings_with_defaults! {
    #[derive(Clone, Copy, Debug, Serialize, Deserialize)]
    #[serde(default)]
    pub struct SsrParams {
        pub ssr_enable: bool = false,
        pub ssr_max_steps: u32 = 64,
        pub ssr_thickness: f32 = 0.05,
    }
}

impl SsrParams {
    pub fn set_enabled(&mut self, enable: bool) {
        self.ssr_enable = enable;
    }

    pub fn set_max_steps(&mut self, steps: u32) {
        let clamped = steps.clamp(1, 512);
        self.ssr_max_steps = clamped;
    }

    pub fn set_thickness(&mut self, thickness: f32) {
        self.ssr_thickness = thickness.clamp(0.0, 1.0);
    }
}
