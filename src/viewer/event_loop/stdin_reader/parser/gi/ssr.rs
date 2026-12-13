use super::query_commands;
use crate::viewer::viewer_enums::ViewerCmd;

pub(super) fn parse_ssr_commands(line: &str) -> Option<Vec<ViewerCmd>> {
    query_commands!(line;
        "ssr-max-steps" => u32, SetSsrMaxSteps, QuerySsrMaxSteps, "ssr-max-steps <u32>";
        "ssr-thickness" => f32, SetSsrThickness, QuerySsrThickness, "ssr-thickness <float>";
    );
    return_if!(line == ":load-ssr-preset" || line == "load-ssr-preset" =>
        Some(vec![ViewerCmd::LoadSsrPreset]));
    None
}
