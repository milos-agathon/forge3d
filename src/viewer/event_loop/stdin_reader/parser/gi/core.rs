use super::query_commands;
use crate::viewer::viewer_enums::ViewerCmd;

pub(super) fn parse_gi_core_command(line: &str) -> Option<Vec<ViewerCmd>> {
    parse_gi_seed(line)
        .or_else(|| parse_gi_toggle(line))
        .or_else(|| parse_gi_weights(line))
}

fn parse_gi_seed(line: &str) -> Option<Vec<ViewerCmd>> {
    query_commands!(line;
        "gi-seed" => u32, SetGiSeed, QueryGiSeed, "gi-seed <u32>";
    );
    None
}

fn parse_gi_toggle(line: &str) -> Option<Vec<ViewerCmd>> {
    return_if!(!(line.starts_with(":gi") || line.starts_with("gi ")) => None);

    let toks: Vec<&str> = line.trim_start_matches(':').split_whitespace().collect();
    return_if! {
        toks.len() == 2 && toks[1] == "status" => Some(vec![ViewerCmd::GiStatus]),
        toks.len() == 2 && toks[1] == "off" => Some(vec![
            ViewerCmd::GiToggle("ssao", false),
            ViewerCmd::GiToggle("ssgi", false),
            ViewerCmd::GiToggle("ssr", false),
        ]),
    }
    exit_if!(toks.len() < 3 =>
        println!("Usage: :gi <ssao|ssgi|ssr|off|status> [on|off]"); return Some(vec![]));

    let effect = match toks[1] {
        "ssao" => "ssao",
        "ssgi" => "ssgi",
        "ssr" => "ssr",
        "gtao" => "gtao",
        _ => {
            println!("Unknown effect '{}'", toks[1]);
            return Some(vec![]);
        }
    };
    let on = match toks[2] {
        "on" | "1" | "true" => true,
        "off" | "0" | "false" => false,
        _ => {
            println!("Unknown state '{}', expected on/off", toks[2]);
            return Some(vec![]);
        }
    };

    if effect == "gtao" {
        let mut cmds = vec![ViewerCmd::GiToggle("ssao", on)];
        apply_if!(on => cmds.push(ViewerCmd::SetSsaoTechnique(1)));
        return Some(cmds);
    }

    Some(vec![ViewerCmd::GiToggle(effect, on)])
}

fn parse_gi_weights(line: &str) -> Option<Vec<ViewerCmd>> {
    query_commands!(line;
        "ao-weight" => f32, SetGiAoWeight, QueryGiAoWeight, "ao-weight <float 0..1>";
        "ssgi-weight" => f32, SetGiSsgiWeight, QueryGiSsgiWeight, "ssgi-weight <float 0..1>";
        "ssr-weight" => f32, SetGiSsrWeight, QueryGiSsrWeight, "ssr-weight <float 0..1>";
    );
    None
}
