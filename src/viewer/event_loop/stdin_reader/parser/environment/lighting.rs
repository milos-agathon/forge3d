use crate::viewer::viewer_enums::ViewerCmd;

pub(super) fn parse_brdf_and_lighting(line: &str) -> Option<Vec<ViewerCmd>> {
    argument_commands!(line, arg;
        "brdf" => Some(ViewerCmd::SetLitBrdf(match arg {
            "lambert" | "lam" => 0,
            "phong" => 1,
            "ggx" | "cooktorrance-ggx" | "cook-torrance-ggx" | "cooktorrance" | "ct-ggx" => 4,
            "disney" | "disney-principled" | "principled" => 6,
            _ => 4,
        }));
        "lit-sun" => arg.parse().ok().map(ViewerCmd::SetLitSun);
        "lit-ibl" => arg.parse().ok().map(ViewerCmd::SetLitIbl);
        "lit-rough" => arg.parse().ok().map(ViewerCmd::SetLitRough);
        "lit-debug" => Some(ViewerCmd::SetLitDebug(match arg {
            "rough" | "1" | "smoke" => 1,
            "ndf" | "2" => 2,
            _ => 0,
        }));
    );
    None
}
