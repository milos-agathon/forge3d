use super::query_commands;
use crate::viewer::viewer_enums::ViewerCmd;

pub(super) fn parse_ssao_commands(line: &str) -> Option<Vec<ViewerCmd>> {
    query_commands!(line;
        "ssao-radius" => f32, SetSsaoRadius, QuerySsaoRadius, "ssao-radius <float>";
        "ssao-intensity" => f32, SetSsaoIntensity, QuerySsaoIntensity, "ssao-intensity <float>";
        "ssao-bias" => f32, SetSsaoBias, QuerySsaoBias, "ssao-bias <float>";
        "ssao-samples" => u32, SetSsaoSamples, QuerySsaoSamples, "ssao-samples <u32>";
        "ssao-directions" => u32, SetSsaoDirections, QuerySsaoDirections, "ssao-directions <u32>";
        "ssao-temporal-alpha" => f32, SetSsaoTemporalAlpha, QuerySsaoTemporalAlpha, "ssao-temporal-alpha <0..1>";
        "ssao-temporal" [" "] => bool, SetSsaoTemporalEnabled, QuerySsaoTemporalEnabled, "ssao-temporal <on|off>";
        "ssao-blur" => bool, SetAoBlur, QuerySsaoBlur, "ssao-blur <on|off>";
        "ssao-composite" => bool, SetSsaoComposite, QuerySsaoComposite, "ssao-composite <on|off>";
        "ssao-mul" => f32, SetSsaoCompositeMul, QuerySsaoMul, "ssao-mul <0..1>";
        "ao-temporal-alpha" => f32, SetAoTemporalAlpha, QuerySsaoTemporalAlpha, "ao-temporal-alpha <0..1>";
        "ao-blur" => bool, SetAoBlur, QuerySsaoBlur, "ao-blur <on|off>";
    );
    return_if!(line.starts_with(":ssao-technique") || line.starts_with("ssao-technique ") =>
        Some(if let Some(tok) = line.split_whitespace().nth(1) {
            let tech = match tok {
                "ssao" | "0" => 0u32,
                "gtao" | "1" => 1u32,
                _ => 0u32,
            };
            vec![ViewerCmd::SetSsaoTechnique(tech)]
        } else {
            vec![ViewerCmd::QuerySsaoTechnique]
        }));
    None
}
