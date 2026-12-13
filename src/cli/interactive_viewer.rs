use std::env;

use crate::cli::args::GiCliConfig;
use crate::viewer::ipc::IpcServerConfig;
use crate::viewer::{run_viewer, run_viewer_with_ipc, set_initial_commands, ViewerConfig};

fn gi_cli_config_to_commands(cfg: &GiCliConfig) -> Vec<String> {
    cfg.to_commands()
}

/// Run the interactive viewer CLI, mapping high-level flags into initial
/// viewer commands and then launching the main viewer loop.
///
/// This function intentionally mirrors the behavior of the original
/// `examples/interactive_viewer.rs` entrypoint so that existing tests and
/// docs that rely on the CLI semantics continue to work.
pub fn run_interactive_viewer_cli() -> Result<(), Box<dyn std::error::Error>> {
    run_interactive_viewer_cli_with_args(env::args().skip(1).collect())
}

pub fn run_interactive_viewer_cli_with_args(
    all_args: Vec<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    // Collect all CLI arguments (excluding argv[0]) so we can validate
    // GI-related flags using the central schema in src/cli/args.rs.
    let gi_cfg = GiCliConfig::parse(&all_args).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("[forge3d CLI] error parsing GI flags: {e}"),
        )
    })?;

    // Seed initial commands with GI configuration derived from GiCliConfig.
    let mut cmds: Vec<String> = gi_cli_config_to_commands(&gi_cfg);
    let mut initial_width = 1280;
    let mut initial_height = 720;
    let mut initial_fov = 60.0;

    let mut args = all_args.iter().cloned();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--size" => {
                if let Some(dim) = args.next() {
                    if let Some((w, h)) = dim.split_once('x') {
                        if let (Ok(wi), Ok(hi)) = (w.parse::<u32>(), h.parse::<u32>()) {
                            initial_width = wi.max(1);
                            initial_height = hi.max(1);
                            cmds.push(format!(":size {} {}", wi, hi));
                        }
                    }
                }
            }
            "--fov" => {
                if let Some(val) = args.next() {
                    apply_if!(let Ok(parsed) = val.parse::<f32>() =>
                        initial_fov = parsed.clamp(1.0, 179.0));
                    cmds.push(format!(":fov {}", val));
                }
            }
            "--cam-lookat" => {
                if let Some(spec) = args.next() {
                    let parts: Vec<&str> = spec.split(',').collect();
                    apply_if!(matches!(parts.len(), 6 | 9) =>
                        cmds.push(format!(":cam-lookat {}", parts.join(" "))));
                }
            }
            "--gi" => {
                // GI flags are fully handled by GiCliConfig; skip here.
                let _ = args.next();
            }
            "--snapshot" => {
                apply_if!(let Some(path) = args.next() => cmds.push(format!("snapshot {}", path)))
            }
            "--obj" | "--gltf" | "--terrain" | "--lit-sun" | "--lit-ibl" | "--ibl"
            | "--sky-turbidity" | "--sky-ground" | "--sky-exposure" | "--sky-sun"
            | "--fog-density" | "--fog-g" | "--fog-steps" | "--fog-temporal" => {
                apply_if!(let Some(value) = args.next() =>
                    cmds.push(format!(":{} {value}", &arg[2..])));
            }
            "--viz" | "--sky" | "--oit" => {
                apply_if!(let Some(value) = args.next() =>
                    cmds.push(format!(":{} {}", &arg[2..], value.to_lowercase())));
            }
            "--fog" | "--fog-shadow" => {
                if let Some(value) = args.next() {
                    let on = matches!(value.as_str(), "on" | "1" | "true");
                    cmds.push(format!(":{} {}", &arg[2..], if on { "on" } else { "off" }));
                }
            }
            "--brdf" => {
                if let Some(model) = args.next() {
                    let m = model.to_lowercase();
                    apply_if! {
                        [
                            "lambert",
                            "lam",
                            "phong",
                            "ggx",
                            "disney",
                            "disney-principled",
                            "principled",
                        ]
                        .contains(&m.as_str()) => cmds.push(format!(":brdf {}", m)),
                    }
                }
            }
            // GI parameter flags are handled via GiCliConfig; skip here.
            "--ssao-radius"
            | "--ssao-intensity"
            | "--ssao-bias"
            | "--ssao-samples"
            | "--ssao-directions"
            | "--ssao-composite"
            | "--ssao-mul"
            | "--ssgi-steps"
            | "--ssgi-radius"
            | "--ssgi-half"
            | "--ssgi-temporal-alpha"
            | "--ssgi-temporal-enable"
            | "--ssgi-edges"
            | "--ssgi-upsigma-depth"
            | "--ssgi-upsample-sigma-depth"
            | "--ssgi-upsigma-normal"
            | "--ssgi-upsample-sigma-normal"
            | "--ssr-enable"
            | "--ssr-max-steps"
            | "--ssr-thickness"
            | "--ao-blur"
            | "--ao-temporal-alpha"
            | "--ssao-temporal-alpha"
            | "--ssao-technique"
            | "--ipc-host"
            | "--ipc-port" => {
                let _ = args.next();
            }
            _ => {}
        }
    }

    apply_if!(!cmds.is_empty() => set_initial_commands(cmds));

    // Check for IPC mode
    let mut ipc_host: Option<String> = None;
    let mut ipc_port: Option<u16> = None;

    let mut args_iter = all_args.iter();
    while let Some(arg) = args_iter.next() {
        match arg.as_str() {
            "--ipc-host" => {
                ipc_host = args_iter.next().map(|s| s.clone());
            }
            "--ipc-port" => {
                ipc_port = args_iter.next().and_then(|s| s.parse().ok());
            }
            _ => {}
        }
    }

    // Use a sensible default viewer configuration; size and FOV can be
    // overridden via initial commands derived from the CLI.
    let config = ViewerConfig {
        width: initial_width,
        height: initial_height,
        title: "forge3d Interactive Viewer Demo".to_string(),
        vsync: true,
        fov_deg: initial_fov,
        znear: 0.1,
        zfar: 1000.0,
        snapshot_width: None,
        snapshot_height: None,
    };

    // If IPC mode is requested, run with IPC server
    if ipc_host.is_some() || ipc_port.is_some() {
        let ipc_config = IpcServerConfig {
            host: ipc_host.unwrap_or_else(|| "127.0.0.1".to_string()),
            port: ipc_port.unwrap_or(0),
        };
        run_viewer_with_ipc(config, ipc_config)
    } else {
        run_viewer(config)
    }
}
