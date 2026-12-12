use serde::{Deserialize, Serialize};

render_parameter_enum! {
    pub enum BrdfModel {
        Lambert => "lambert",
        Phong => "phong",
        #[serde(rename = "blinn-phong")]
        BlinnPhong => "blinn-phong" | "blinnphong",
        #[serde(rename = "oren-nayar")]
        OrenNayar => "oren-nayar" | "orennayar",
        #[serde(rename = "cooktorrance-ggx")]
        CookTorranceGGX => "cooktorrance-ggx" | "cooktorranceggx" | "ggx",
        #[serde(rename = "cooktorrance-beckmann")]
        CookTorranceBeckmann => "cooktorrance-beckmann" | "cooktorrancebeckmann" | "beckmann",
        #[serde(rename = "disney-principled")]
        DisneyPrincipled => "disney-principled" | "disneyprincipled" | "disney",
        #[serde(rename = "ashikhmin-shirley")]
        AshikhminShirley => "ashikhmin-shirley" | "ashikhminshirley",
        Ward => "ward",
        Toon => "toon",
        Minnaert => "minnaert",
        #[serde(rename = "subsurface")]
        Subsurface => "subsurface" | "sss",
        #[serde(rename = "hair")]
        Hair => "hair" | "kajiyakay",
    }
    error "unknown brdf model"
}

settings_with_defaults! {
    #[derive(Clone, Debug, Serialize, Deserialize)]
    #[serde(default)]
    pub struct ShadingParams {
        pub brdf: BrdfModel = BrdfModel::CookTorranceGGX,
        pub normal_maps: bool = true,
        pub clearcoat: bool = false,
    }
}
