// src/cli/gi_config_parse.rs
// GiCliConfig parsing implementation
// Extracted from args.rs for maintainability (<300 lines)

use super::gi_params::GiCliConfig;
use super::gi_parsing::{
    clamp_ssr_max_steps, clamp_to_positive_with_warning, clamp_with_warning, parse_bool, parse_f32,
    parse_gi_value, parse_u32,
};
use super::gi_types::{GiCliError, GiVizMode};

impl GiCliConfig {
    /// Parse GI-related CLI flags from a flat argument list (excluding argv[0]).
    ///
    /// Unknown non-GI flags are ignored; missing or invalid values for GI flags
    /// return a `GiCliError`.
    pub fn parse(args: &[String]) -> Result<Self, GiCliError> {
        let mut cfg = GiCliConfig::default();
        let mut i = 0usize;
        while let Some(flag) = args.get(i).map(String::as_str) {
            let text = || {
                args.get(i + 1)
                    .ok_or_else(|| GiCliError::new(format!("missing value for {flag}")))
            };
            let float = || parse_f32(args, i, flag);
            let uint = || parse_u32(args, i, flag);
            let toggle = || parse_bool(args, i, flag);
            let unit_interval = || float().map(|value| clamp_with_warning(value, 0.0, 1.0, flag));
            let nonnegative = || {
                float().map(|value| {
                    if value < 0.0 {
                        eprintln!("[forge3d CLI] clamping {flag} from {} to 0.0", value);
                        0.0
                    } else {
                        value
                    }
                })
            };
            match flag {
                "--gi" => cfg.entries.push(parse_gi_value(text()?)?),
                "--gi-seed" => cfg.gi_seed = Some(uint()?),
                "--viz-gi" => {
                    let value = text()?;
                    let mode = GiVizMode::from_str(value).ok_or_else(|| {
                        GiCliError::new(format!(
                            "unknown --viz-gi value '{value}'; expected one of none, composite, ao, ssgi, ssr"
                        ))
                    })?;
                    cfg.gi_viz = Some(mode);
                }
                "--ssao-radius" => cfg.ssao.radius = Some(nonnegative()?),
                "--ssao-intensity" => cfg.ssao.intensity = Some(nonnegative()?),
                "--ssao-technique" => {
                    let key = text()?.to_ascii_lowercase();
                    reject_if!(key != "ssao" && key != "gtao" =>
                        GiCliError::new("unknown --ssao-technique; expected 'ssao' or 'gtao'"));
                    cfg.ssao.technique = Some(key);
                }
                "--ssao-composite" => cfg.ssao.composite_enabled = Some(toggle()?),
                "--ssao-mul" => cfg.ssao.composite_mul = Some(unit_interval()?),
                "--ssao-bias" => cfg.ssao.bias = Some(float()?),
                "--ssao-samples" => cfg.ssao.samples = Some(uint()?.max(1)),
                "--ssao-directions" => cfg.ssao.directions = Some(uint()?.max(1)),
                "--ssao-temporal-alpha" | "--ao-temporal-alpha" => {
                    cfg.ssao.temporal_alpha = Some(unit_interval()?)
                }
                "--ao-blur" => cfg.ssao.blur_enabled = Some(toggle()?),
                "--ssgi-steps" => cfg.ssgi.steps = Some(uint()?),
                "--ssgi-radius" => cfg.ssgi.radius = Some(nonnegative()?),
                "--ssgi-half" => cfg.ssgi.half_res = Some(toggle()?),
                "--ssgi-temporal-alpha" => cfg.ssgi.temporal_alpha = Some(unit_interval()?),
                "--ssgi-temporal-enable" => cfg.ssgi.temporal_enabled = Some(toggle()?),
                "--ssgi-edges" => cfg.ssgi.edges = Some(toggle()?),
                "--ssgi-upsigma-depth" | "--ssgi-upsample-sigma-depth" => {
                    cfg.ssgi.upsample_sigma_depth =
                        Some(clamp_to_positive_with_warning(float()?, flag));
                }
                "--ssgi-upsigma-normal" | "--ssgi-upsample-sigma-normal" => {
                    cfg.ssgi.upsample_sigma_normal =
                        Some(clamp_to_positive_with_warning(float()?, flag));
                }
                "--ssr-enable" => cfg.ssr.enable = Some(toggle()?),
                "--ssr-max-steps" => cfg.ssr.max_steps = Some(clamp_ssr_max_steps(uint()?)),
                "--ssr-thickness" => cfg.ssr.thickness = Some(unit_interval()?),
                "--ao-weight" => cfg.ao_weight = Some(unit_interval()?),
                "--ssgi-weight" => cfg.ssgi_weight = Some(unit_interval()?),
                "--ssr-weight" => cfg.ssr_weight = Some(unit_interval()?),
                _ => {
                    i += 1;
                    continue;
                }
            }
            i += 2;
        }
        Ok(cfg)
    }
}
