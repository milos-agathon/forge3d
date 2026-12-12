use super::is_enabled;
use crate::viewer::viewer_enums::ViewerCmd;

pub(super) fn parse_atmosphere_command(line: &str) -> Option<Vec<ViewerCmd>> {
    parse_sky_command(line).or_else(|| parse_fog_command(line))
}

fn parse_sky_command(line: &str) -> Option<Vec<ViewerCmd>> {
    if line.starts_with(":sky ") || line == ":sky" || line.starts_with("sky ") {
        if let Some(arg) = line.split_whitespace().nth(1) {
            let cmds = match arg {
                "off" | "0" | "false" => vec![ViewerCmd::SkyToggle(false)],
                "on" | "1" | "true" => vec![ViewerCmd::SkyToggle(true)],
                "preetham" => vec![ViewerCmd::SkyToggle(true), ViewerCmd::SkySetModel(0)],
                "hosek-wilkie" | "hosekwilkie" | "hosek" | "hw" => {
                    vec![ViewerCmd::SkyToggle(true), ViewerCmd::SkySetModel(1)]
                }
                _ => {
                    println!("Unknown sky mode '{arg}', expected off|on|preetham|hosek-wilkie");
                    vec![]
                }
            };
            return Some(cmds);
        }
        println!("Usage: :sky <off|on|preetham|hosek-wilkie>");
        return Some(vec![]);
    }
    argument_commands!(line, arg;
        "sky-turbidity" => arg.parse().ok().map(ViewerCmd::SkySetTurbidity);
        "sky-ground" => arg.parse().ok().map(ViewerCmd::SkySetGround);
        "sky-exposure" => arg.parse().ok().map(ViewerCmd::SkySetExposure);
        "sky-sun" => arg.parse().ok().map(ViewerCmd::SkySetSunIntensity);
    );
    None
}

fn parse_fog_command(line: &str) -> Option<Vec<ViewerCmd>> {
    if line.starts_with(":fog ") || line == ":fog" || line.starts_with("fog ") {
        apply_if!(let Some(arg) = line.split_whitespace().nth(1) =>
            return Some(vec![ViewerCmd::FogToggle(is_enabled(arg))]));
        println!("Usage: :fog <on|off>");
        return Some(vec![]);
    }
    argument_commands!(line, arg;
        "fog-density" => arg.parse().ok().map(ViewerCmd::FogSetDensity);
        "fog-g" => arg.parse().ok().map(ViewerCmd::FogSetG);
        "fog-steps" => arg.parse().ok().map(ViewerCmd::FogSetSteps);
        "fog-shadow" => Some(ViewerCmd::FogSetShadow(is_enabled(arg)));
        "fog-temporal" => arg.parse().ok().map(ViewerCmd::FogSetTemporal);
        "fog-mode" => Some(ViewerCmd::SetFogMode(match arg {
            "raymarch" | "rm" | "0" => 0,
            "froxels" | "fx" | "1" => 1,
            _ => 0,
        }));
        "fog-preset" => Some(ViewerCmd::FogPreset(match arg {
            "low" | "0" => 0,
            "med" | "medium" | "1" => 1,
            _ => 2,
        }));
        "fog-half" => Some(ViewerCmd::FogHalf(is_enabled(arg)));
        "fog-edges" => Some(ViewerCmd::FogEdges(is_enabled(arg)));
        "fog-upsigma" => arg.parse().ok().map(ViewerCmd::FogUpsigma);
    );
    None
}
