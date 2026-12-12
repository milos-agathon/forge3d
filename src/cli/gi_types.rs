// src/cli/gi_types.rs
// GI-related CLI types and enums
// Extracted from args.rs for maintainability (<300 lines)

use std::fmt;

/// Keep the accepted spellings and the canonical output beside each GI option.
macro_rules! gi_option {
    ($(#[$attr:meta])* pub enum $name:ident {
        $($variant:ident => $word:literal $(| $alias:literal)*),+ $(,)?
    } $parse_vis:vis fn from_str) => {
        $(#[$attr])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name {
            $($variant,)+
        }

        impl $name {
            $parse_vis fn from_str(value: &str) -> Option<Self> {
                $(if value.eq_ignore_ascii_case($word) $(|| value.eq_ignore_ascii_case($alias))* {
                    return Some(Self::$variant);
                })+
                None
            }

            pub fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $word,)+
                }
            }
        }
    };
}

gi_option! {
    /// Toggle state used by GI-related CLI flags.
    pub enum Toggle {
        On => "on" | "1" | "true",
        Off => "off" | "0" | "false",
    }
    pub fn from_str
}

gi_option! {
    /// GI effects supported by CLI flags.
    pub enum GiEffect {
        Ssao => "ssao",
        Ssgi => "ssgi",
        Ssr => "ssr",
        Gtao => "gtao",
    }
    pub(super) fn from_str
}

/// Parsed `--gi` entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GiEntry {
    Off,
    Effect(GiEffect, Toggle),
}

gi_option! {
    /// GI visualization mode for debug output.
    pub enum GiVizMode {
        None => "none",
        Composite => "composite",
        Ao => "ao",
        Ssgi => "ssgi",
        Ssr => "ssr",
    }
    pub fn from_str
}

/// Error raised when parsing GI CLI flags.
#[derive(Debug)]
pub struct GiCliError {
    msg: String,
}

impl GiCliError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self { msg: msg.into() }
    }
}

impl fmt::Display for GiCliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.msg.fmt(f)
    }
}

impl std::error::Error for GiCliError {}
