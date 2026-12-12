mod core;
mod ssao;
mod ssgi;
mod ssr;

use crate::viewer::viewer_enums::ViewerCmd;

macro_rules! query_commands {
    ($line:ident; $($($name:literal $([$colon_suffix:literal])?)|+ => $kind:ident, $set:ident, $query:ident, $usage:literal;)*) => {
        $(
            if $($line.starts_with(concat!(":", $name $(, $colon_suffix)?))
                || $line.starts_with(concat!($name, " ")))||+
            {
                return Some(query_commands!(@parse $kind, $line, ViewerCmd::$set, ViewerCmd::$query, $usage));
            }
        )*
    };
    (@parse bool, $line:ident, $set:path, $query:path, $usage:literal) => {
        $crate::viewer::event_loop::stdin_reader::helpers::parse_setting(
            $line, $set, $query, $usage,
            $crate::viewer::event_loop::stdin_reader::helpers::parse_switch,
        )
    };
    (@parse $kind:ident, $line:ident, $set:path, $query:path, $usage:literal) => {
        $crate::viewer::event_loop::stdin_reader::helpers::parse_number_or_query::<$kind>(
            $line, $set, $query, $usage,
        )
    };
}

use query_commands;

pub(super) fn parse_gi_command(line: &str) -> Option<Vec<ViewerCmd>> {
    core::parse_gi_core_command(line)
        .or_else(|| ssao::parse_ssao_commands(line))
        .or_else(|| ssgi::parse_ssgi_commands(line))
        .or_else(|| ssr::parse_ssr_commands(line))
}
