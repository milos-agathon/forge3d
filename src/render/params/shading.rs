use serde::{Deserialize, Serialize};

render_parameter_enum! {
    pub enum BrdfModel {
        Lambert => "lambert",
        Phong => "phong",
        BlinnPhong => "blinn-phong" | "blinnphong",
        OrenNayar => "oren-nayar" | "orennayar",
        #[serde(rename = "cooktorrance-ggx")]
        CookTorranceGGX => "cooktorrance-ggx" | "cooktorranceggx" | "ggx",
        #[serde(rename = "cooktorrance-beckmann")]
        CookTorranceBeckmann => "cooktorrance-beckmann" | "cooktorrancebeckmann" | "beckmann",
        DisneyPrincipled => "disney-principled" | "disneyprincipled" | "disney",
        AshikhminShirley => "ashikhmin-shirley" | "ashikhminshirley",
        Ward => "ward",
        Toon => "toon",
        Minnaert => "minnaert",
        Subsurface => "subsurface" | "sss",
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
