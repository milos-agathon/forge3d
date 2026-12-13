// src/cli/gi_config_output.rs
// GiCliConfig serialization methods (to_commands, to_cli_string)
// Extracted from args.rs for maintainability (<300 lines)

use super::gi_formatting::{format_bool_word, format_float};
use super::gi_params::GiCliConfig;
use super::gi_types::GiEntry;

impl GiCliConfig {
    /// Serialize this configuration into a list of canonical viewer colon
    /// commands (e.g. ":gi ssao on", ":ssao-radius 0.500000").
    pub fn to_commands(&self) -> Vec<String> {
        let mut cmds: Vec<String> = Vec::new();

        // High-level GI mode toggles
        for entry in &self.entries {
            match entry {
                GiEntry::Off => {
                    cmds.push(":gi ssao off".to_string());
                    cmds.push(":gi ssgi off".to_string());
                    cmds.push(":gi ssr off".to_string());
                }
                GiEntry::Effect(effect, toggle) => {
                    let state = toggle.as_str();
                    cmds.push(format!(":gi {} {}", effect.as_str(), state));
                }
            }
        }

        self.write_effect_params(EffectParamsOutput::Commands(&mut cmds));

        apply_if! {
            let Some(seed) = self.gi_seed => cmds.push(format!(":gi-seed {}", seed)),

            let Some(mode) = self.gi_viz => cmds.push(format!(":viz gi {}", mode.as_str())),
        }

        cmds
    }

    /// Serialize this configuration into a canonical CLI flag string.
    pub fn to_cli_string(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        for entry in &self.entries {
            match entry {
                GiEntry::Off => {
                    parts.push("--gi".to_string());
                    parts.push("off".to_string());
                }
                GiEntry::Effect(effect, toggle) => {
                    parts.push("--gi".to_string());
                    parts.push(format!("{}:{}", effect.as_str(), toggle.as_str()));
                }
            }
        }
        self.write_effect_params(EffectParamsOutput::Flags(&mut parts));
        if let Some(mode) = self.gi_viz {
            parts.push("--viz-gi".to_string());
            parts.push(mode.as_str().to_string());
        }
        if let Some(seed) = self.gi_seed {
            parts.push("--gi-seed".to_string());
            parts.push(seed.to_string());
        }
        parts.join(" ")
    }

    fn write_effect_params(&self, mut out: EffectParamsOutput<'_>) {
        let ssao = &self.ssao;
        out.float("ssao-radius", ssao.radius);
        out.float("ssao-intensity", ssao.intensity);
        out.push("ssao-technique", ssao.technique.as_deref());
        out.toggle("ssao-composite", ssao.composite_enabled);
        out.float("ssao-mul", ssao.composite_mul);
        out.float("ssao-bias", ssao.bias);
        out.push("ssao-samples", ssao.samples);
        out.push("ssao-directions", ssao.directions);
        let alpha = ssao.temporal_alpha.map(format_float);
        out.push("ssao-temporal-alpha", alpha.as_deref());
        if matches!(out, EffectParamsOutput::Commands(_)) {
            out.push("ao-temporal-alpha", alpha.as_deref());
            out.toggle("ssao-temporal", ssao.temporal_enabled);
        }
        out.toggle("ao-blur", ssao.blur_enabled);

        let ssgi = &self.ssgi;
        out.push("ssgi-steps", ssgi.steps);
        out.float("ssgi-radius", ssgi.radius);
        out.toggle("ssgi-half", ssgi.half_res);
        out.float("ssgi-temporal-alpha", ssgi.temporal_alpha);
        apply_if!(matches!(out, EffectParamsOutput::Commands(_)) =>
            out.toggle("ssgi-temporal", ssgi.temporal_enabled));
        out.toggle("ssgi-edges", ssgi.edges);
        out.float("ssgi-upsample-sigma-depth", ssgi.upsample_sigma_depth);
        out.float("ssgi-upsample-sigma-normal", ssgi.upsample_sigma_normal);

        let enable_name = match out {
            EffectParamsOutput::Commands(_) => "gi ssr",
            EffectParamsOutput::Flags(_) => "ssr-enable",
        };
        out.toggle(enable_name, self.ssr.enable);
        out.push("ssr-max-steps", self.ssr.max_steps);
        out.float("ssr-thickness", self.ssr.thickness);
        out.float("ao-weight", self.ao_weight);
        out.float("ssgi-weight", self.ssgi_weight);
        out.float("ssr-weight", self.ssr_weight);
    }
}

enum EffectParamsOutput<'a> {
    Commands(&'a mut Vec<String>),
    Flags(&'a mut Vec<String>),
}

impl EffectParamsOutput<'_> {
    fn push(&mut self, name: &str, value: Option<impl std::fmt::Display>) {
        if let Some(value) = value {
            match self {
                Self::Commands(out) => out.push(format!(":{name} {value}")),
                Self::Flags(out) => out.push(format!("--{name} {value}")),
            }
        }
    }

    fn float(&mut self, name: &str, value: Option<f32>) {
        self.push(name, value.map(format_float));
    }

    fn toggle(&mut self, name: &str, value: Option<bool>) {
        self.push(name, value.map(format_bool_word));
    }
}
