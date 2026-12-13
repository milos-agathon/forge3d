use super::query_commands;
use crate::viewer::viewer_enums::ViewerCmd;

pub(super) fn parse_ssgi_commands(line: &str) -> Option<Vec<ViewerCmd>> {
    query_commands!(line;
        "ssgi-steps" => u32, SetSsgiSteps, QuerySsgiSteps, "ssgi-steps <u32>";
        "ssgi-radius" => f32, SetSsgiRadius, QuerySsgiRadius, "ssgi-radius <float>";
        "ssgi-half" => bool, SetSsgiHalf, QuerySsgiHalf, "ssgi-half <on|off>";
        "ssgi-temporal-alpha" => f32, SetSsgiTemporalAlpha, QuerySsgiTemporalAlpha, "ssgi-temporal-alpha <0..1>";
        "ssgi-temporal" [" "] => bool, SetSsgiTemporalEnabled, QuerySsgiTemporalEnabled, "ssgi-temporal <on|off>";
        "ssgi-edges" => bool, SetSsgiEdges, QuerySsgiEdges, "ssgi-edges <on|off>";
        "ssgi-upsigma" | "ssgi-upsample-sigma-depth" => f32, SetSsgiUpsampleSigmaDepth, QuerySsgiUpsampleSigmaDepth, "ssgi-upsample-sigma-depth <float>";
        "ssgi-normexp" | "ssgi-upsample-sigma-normal" => f32, SetSsgiUpsampleSigmaNormal, QuerySsgiUpsampleSigmaNormal, "ssgi-upsample-sigma-normal <float>";
    );
    None
}
