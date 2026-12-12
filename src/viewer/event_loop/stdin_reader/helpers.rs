use crate::viewer::viewer_enums::ViewerCmd;
use std::str::FromStr;

pub(super) fn parse_number_or_query<T: FromStr>(
    line: &str,
    set: fn(T) -> ViewerCmd,
    query: ViewerCmd,
    usage: &str,
) -> Vec<ViewerCmd> {
    parse_setting(line, set, query, usage, |token| token.parse().ok())
}

pub(super) fn parse_setting<T>(
    line: &str,
    set: fn(T) -> ViewerCmd,
    query: ViewerCmd,
    usage: &str,
    parse: impl FnOnce(&str) -> Option<T>,
) -> Vec<ViewerCmd> {
    let_or!(Some(token) = line.split_whitespace().nth(1) => return vec![query]);
    match parse(token) {
        Some(value) => vec![set(value)],
        None => {
            println!("Usage: :{}", usage);
            Vec::new()
        }
    }
}

pub(super) fn parse_switch(token: &str) -> Option<bool> {
    if token == "1" || token.eq_ignore_ascii_case("on") || token.eq_ignore_ascii_case("true") {
        Some(true)
    } else if token == "0" || token.eq_ignore_ascii_case("off") || token.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

pub(super) fn print_help() {
    println!(
        "Commands:\n  :gi <ssao|ssgi|ssr> <on|off>\n  :viz <material|normal|depth|gi|lit>\n  :viz-depth-max <float>\n  :ibl <on|off|load <path>|intensity <f>|rotate <deg>|cache <dir>|res <u32>>\n  :brdf <lambert|phong|ggx|disney>\n  :snapshot [path]\n  :obj <path> | :gltf <path>\n  :sky off|on|preetham|hosek-wilkie | :sky-turbidity <f> | :sky-ground <f> | :sky-exposure <f> | :sky-sun <f>\n  :fog <on|off> | :fog-density <f> | :fog-g <f> | :fog-steps <u32> | :fog-shadow <on|off> | :fog-temporal <0..0.9> | :fog-mode <raymarch|froxels> | :fog-preset <low|med|high>\n  :oit <auto|wboit|dual_source|off> (Order-Independent Transparency)\n  Lit:  :lit-sun <float> | :lit-ibl <float>\n  SSAO: :ssao-technique <ssao|gtao> | :ssao-radius <f> | :ssao-intensity <f> | :ssao-composite <on|off> | :ssao-mul <0..1>\n  SSGI: :ssgi-steps <u32> | :ssgi-radius <f> | :ssgi-half <on|off> | :ssgi-temporal <on|off> | :ssgi-temporal-alpha <0..1> | :ssgi-edges <on|off> | :ssgi-upsample-sigma-depth <f> | :ssgi-upsample-sigma-normal <f>\n  SSR:  :ssr-max-steps <u32> | :ssr-thickness <f>\n  P5:   :p5 <cornell|grid|sweep|ssgi-cornell|ssgi-temporal|ssr-glossy|ssr-thickness>\n  :quit"
    );
}
