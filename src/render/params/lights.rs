use serde::{Deserialize, Serialize};

render_parameter_enum! {
    pub enum LightType {
        #[serde(alias = "dir")]
        Directional => "directional" | "dir" | "sun",
        #[serde(alias = "point-light")]
        Point => "point" | "pointlight",
        #[serde(alias = "spot-light")]
        Spot => "spot" | "spotlight",
        #[serde(alias = "area-rect")]
        AreaRect => "area-rect" | "arearect" | "rectlight" | "rect",
        #[serde(alias = "area-disk")]
        AreaDisk => "area-disk" | "areadisk" | "disklight" | "disk",
        #[serde(alias = "area-sphere")]
        AreaSphere => "area-sphere" | "areasphere" | "spherelight" | "sphere",
        #[serde(alias = "environment-map")]
        Environment => "environment" | "env" | "hdri",
    }
    error "unknown light type"
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LightConfig {
    #[serde(rename = "type")]
    pub light_type: LightType,
    #[serde(default = "LightConfig::default_intensity")]
    pub intensity: f32,
    #[serde(default = "LightConfig::default_color")]
    pub color: [f32; 3],
    #[serde(default)]
    pub direction: Option<[f32; 3]>,
    #[serde(default)]
    pub position: Option<[f32; 3]>,
    #[serde(default)]
    pub cone_angle: Option<f32>,
    #[serde(default)]
    pub area_extent: Option<[f32; 2]>,
    #[serde(default)]
    pub hdr_path: Option<String>,
}

impl LightConfig {
    pub fn directional_default() -> Self {
        record_fields! { Self;
            (fields
                light_type: LightType::Directional,
                intensity: Self::default_intensity(),
                color: Self::default_color(),
                direction: Some([-0.35, -1.0, -0.25]),
            )
            (value None; position, cone_angle, area_extent, hdr_path)
        }
    }

    const fn default_intensity() -> f32 {
        5.0
    }

    const fn default_color() -> [f32; 3] {
        [1.0, 0.97, 0.94]
    }
}

default_from_constructor!(LightConfig => directional_default());

settings_with_defaults! {
    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct LightingParams {
        #[serde(default)]
        pub lights: Vec<LightConfig> = vec![LightConfig::default()],
        #[serde(default = "LightingParams::default_exposure")]
        pub exposure: f32 = Self::default_exposure(),
    }
}

impl LightingParams {
    const fn default_exposure() -> f32 {
        1.0
    }
}
