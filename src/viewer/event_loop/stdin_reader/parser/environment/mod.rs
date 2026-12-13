mod atmosphere;
mod ibl;
mod lighting;
mod misc;

use crate::viewer::viewer_enums::ViewerCmd;

fn is_enabled(arg: &str) -> bool {
    matches!(arg, "on" | "1" | "true")
}

pub(super) fn parse_environment_command(line: &str) -> Option<Vec<ViewerCmd>> {
    lighting::parse_brdf_and_lighting(line)
        .or_else(|| ibl::parse_ibl_command(line))
        .or_else(|| atmosphere::parse_atmosphere_command(line))
        .or_else(|| misc::parse_misc_command(line))
}
