use crate::core::screen_space_effects::ScreenSpaceEffect as SSE;
use crate::viewer::{viewer_enums::ViewerCmd, Viewer};

pub(crate) fn handle_cmd(viewer: &mut Viewer, cmd: &ViewerCmd) -> bool {
    match cmd {
        ViewerCmd::GiStatus => {
            if let Some(ref gi) = viewer.gi {
                let ssao_on = gi.is_enabled(SSE::SSAO);
                let ssgi_on = gi.is_enabled(SSE::SSGI);
                let ssr_on = gi.is_enabled(SSE::SSR) && viewer.ssr_params.ssr_enable;

                let ssao = gi.ssao_settings();
                println!(
                    "GI: ssao={} radius={:.6} intensity={:.6}",
                    if ssao_on { "on" } else { "off" },
                    ssao.radius,
                    ssao.intensity
                );

                if let Some(ssgi) = gi.ssgi_settings() {
                    println!(
                        "GI: ssgi={} steps={} radius={:.6}",
                        if ssgi_on { "on" } else { "off" },
                        ssgi.num_steps,
                        ssgi.radius
                    );
                } else {
                    println!("GI: ssgi=<unavailable>");
                }

                println!(
                    "GI: ssr={} max_steps={} thickness={:.6}",
                    if ssr_on { "on" } else { "off" },
                    viewer.ssr_params.ssr_max_steps,
                    viewer.ssr_params.ssr_thickness
                );

                println!(
                    "GI: weights ao={:.6} ssgi={:.6} ssr={:.6}",
                    viewer.gi_ao_weight, viewer.gi_ssgi_weight, viewer.gi_ssr_weight
                );
            } else {
                println!("GI: <unavailable: GI manager not initialized>");
            };
        }
        ViewerCmd::SetGiSeed(seed) => {
            viewer.gi_seed = Some(*seed);
            if let Some(ref mut gi) = viewer.gi {
                if let Err(e) = gi.set_gi_seed(&viewer.device, &viewer.queue, *seed) {
                    eprintln!("Failed to set GI seed {}: {}", seed, e);
                } else {
                    println!("GI seed set to {}", seed);
                }
            } else {
                eprintln!("GI manager not available");
            };
        }
        ViewerCmd::QueryGiSeed => {
            if let Some(seed) = viewer.gi_seed {
                println!("gi-seed = {}", seed);
            } else {
                println!("gi-seed = <unset>");
            };
        }
        ViewerCmd::GiToggle(effect, on) => {
            let eff = match *effect {
                "ssao" => SSE::SSAO,
                "ssgi" => SSE::SSGI,
                "ssr" => SSE::SSR,
                _ => return true,
            };
            if *effect == "ssr" {
                viewer.ssr_params.set_enabled(*on);
                println!(
                    "[SSR] enable={}, max_steps={}, thickness={:.3}",
                    viewer.ssr_params.ssr_enable,
                    viewer.ssr_params.ssr_max_steps,
                    viewer.ssr_params.ssr_thickness
                );
            }
            if let Some(ref mut gi) = viewer.gi {
                if *on {
                    if let Err(e) = gi.enable_effect(&viewer.device, eff) {
                        eprintln!("Failed to enable {:?}: {}", eff, e);
                    } else {
                        println!("Enabled {:?}", eff);
                    }
                } else {
                    gi.disable_effect(eff);
                    println!("Disabled {:?}", eff);
                }
            }
            apply_if!(*effect == "ssr" => viewer.sync_ssr_params_to_gi());
        }
        ViewerCmd::DumpGbuffer => {
            viewer.dump_p5_requested = true;
        }
        ViewerCmd::SetSsaoSamples(n) => {
            if let Some(ref mut gi) = viewer.gi {
                gi.update_ssao_settings(&viewer.queue, |s| {
                    s.num_samples = (*n).max(1);
                });
            };
        }
        ViewerCmd::SetSsaoRadius(r) => {
            if let Some(ref mut gi) = viewer.gi {
                gi.update_ssao_settings(&viewer.queue, |s| {
                    s.radius = r.max(0.0);
                });
            };
        }
        ViewerCmd::SetSsaoIntensity(v) => {
            viewer.ssao_composite_mul = v.max(0.0);
            if let Some(ref mut gi) = viewer.gi {
                gi.update_ssao_settings(&viewer.queue, |s| {
                    s.intensity = v.max(0.0);
                });
                gi.set_ssao_composite_multiplier(&viewer.queue, *v);
            };
        }
        ViewerCmd::SetSsaoBias(b) => {
            apply_if!(let Some(ref mut gi) = viewer.gi => gi.set_ssao_bias(&viewer.queue, *b));
        }
        ViewerCmd::SetSsaoDirections(dirs) => {
            if let Some(ref mut gi) = viewer.gi {
                let ns = dirs.saturating_mul(4).max(8);
                gi.update_ssao_settings(&viewer.queue, |s| {
                    s.num_samples = ns;
                });
            };
        }
        ViewerCmd::SetSsaoTemporalAlpha(a) | ViewerCmd::SetAoTemporalAlpha(a) => {
            if let Some(ref mut gi) = viewer.gi {
                gi.set_ssao_temporal_alpha(&viewer.queue, *a);
            };
        }
        ViewerCmd::SetSsaoTemporalEnabled(on) => {
            apply_if!(let Some(ref mut gi) = viewer.gi => gi.set_ssao_temporal(*on));
        }
        ViewerCmd::SetSsaoTechnique(tech) => {
            if let Some(ref mut gi) = viewer.gi {
                gi.update_ssao_settings(&viewer.queue, |s| {
                    s.technique = if *tech != 0 { 1 } else { 0 };
                });
            };
        }
        ViewerCmd::SetAoBlur(on) => {
            apply_if!(let Some(ref mut gi) = viewer.gi => gi.set_ssao_blur(*on));
            viewer.ssao_blur_enabled = *on;
        }
        ViewerCmd::SetSsaoComposite(on) => {
            viewer.use_ssao_composite = *on;
        }
        ViewerCmd::SetSsaoCompositeMul(v) => {
            viewer.ssao_composite_mul = v.max(0.0);
            if let Some(ref mut gi) = viewer.gi {
                gi.set_ssao_composite_multiplier(&viewer.queue, *v);
            };
        }
        ViewerCmd::QuerySsrEnable => {
            println!(
                "ssr-enable = {}",
                if viewer.ssr_params.ssr_enable {
                    "on"
                } else {
                    "off"
                }
            );
        }
        ViewerCmd::QuerySsrMaxSteps => {
            println!("ssr-max-steps = {}", viewer.ssr_params.ssr_max_steps);
        }
        ViewerCmd::QuerySsrThickness => {
            println!("ssr-thickness = {:.6}", viewer.ssr_params.ssr_thickness);
        }
        ViewerCmd::SetGiAoWeight(w) => {
            viewer.gi_ao_weight = *w;
        }
        ViewerCmd::SetGiSsgiWeight(w) => {
            viewer.gi_ssgi_weight = *w;
        }
        ViewerCmd::SetGiSsrWeight(w) => {
            viewer.gi_ssr_weight = *w;
        }
        ViewerCmd::QueryGiAoWeight => {
            println!("ao-weight = {:.6}", viewer.gi_ao_weight);
        }
        ViewerCmd::QueryGiSsgiWeight => {
            println!("ssgi-weight = {:.6}", viewer.gi_ssgi_weight);
        }
        ViewerCmd::QueryGiSsrWeight => {
            println!("ssr-weight = {:.6}", viewer.gi_ssr_weight);
        }
        ViewerCmd::SetSsgiSteps(n) => {
            if let Some(ref mut gi) = viewer.gi {
                gi.update_ssgi_settings(&viewer.queue, |s| {
                    s.num_steps = *n;
                });
            };
        }
        ViewerCmd::SetSsgiRadius(r) => {
            if let Some(ref mut gi) = viewer.gi {
                gi.update_ssgi_settings(&viewer.queue, |s| {
                    s.radius = r.max(0.0);
                });
            };
        }
        ViewerCmd::SetSsgiHalf(on) => {
            if let Some(ref mut gi) = viewer.gi {
                gi.set_ssgi_half_res_with_queue(&viewer.device, &viewer.queue, *on);
            };
        }
        ViewerCmd::SetSsgiTemporalAlpha(a) => {
            if let Some(ref mut gi) = viewer.gi {
                gi.update_ssgi_settings(&viewer.queue, |s| {
                    s.temporal_alpha = a.clamp(0.0, 1.0);
                });
            };
        }
        ViewerCmd::SetSsgiTemporalEnabled(on) => {
            if let Some(ref mut gi) = viewer.gi {
                gi.update_ssgi_settings(&viewer.queue, |s| {
                    s.temporal_enabled = if *on { 1 } else { 0 };
                });
                gi.ssgi_reset_history();
            };
        }
        ViewerCmd::SetSsgiEdges(on) => {
            if let Some(ref mut gi) = viewer.gi {
                gi.update_ssgi_settings(&viewer.queue, |s| {
                    s.use_edge_aware = if *on { 1 } else { 0 };
                });
            };
        }
        ViewerCmd::SetSsgiUpsampleSigmaDepth(sig) => {
            if let Some(ref mut gi) = viewer.gi {
                gi.update_ssgi_settings(&viewer.queue, |s| {
                    s.upsample_depth_sigma = sig.max(1e-4);
                });
            };
        }
        ViewerCmd::SetSsgiUpsampleSigmaNormal(sig) => {
            if let Some(ref mut gi) = viewer.gi {
                gi.update_ssgi_settings(&viewer.queue, |s| {
                    s.upsample_normal_sigma = sig.max(1e-4);
                });
            };
        }
        ViewerCmd::SetSsrMaxSteps(steps) => {
            viewer.ssr_params.set_max_steps(*steps);
            println!("[SSR] max steps set to {}", viewer.ssr_params.ssr_max_steps);
            viewer.sync_ssr_params_to_gi();
        }
        ViewerCmd::SetSsrThickness(thickness) => {
            viewer.ssr_params.set_thickness(*thickness);
            println!(
                "[SSR] thickness set to {:.3}",
                viewer.ssr_params.ssr_thickness
            );
            viewer.sync_ssr_params_to_gi();
        }
        _ => return print_gi_query(viewer, cmd),
    }
    true
}

fn print_gi_query(viewer: &Viewer, cmd: &ViewerCmd) -> bool {
    use crate::cli::gi_formatting::format_bool_word as on_off;
    use ViewerCmd::*;

    const UNAVAILABLE: &str = "<unavailable>";
    let manager = viewer
        .gi
        .as_ref()
        .ok_or("<unavailable: GI manager not initialized>");
    let ssao = || manager.map(|gi| gi.ssao_settings());
    let ssgi = || manager.and_then(|gi| gi.ssgi_settings().ok_or(UNAVAILABLE));

    macro_rules! report {
        ($name:literal, $format:literal, $result:expr) => {
            match $result {
                Ok(value) => println!(concat!($name, " = ", $format), value),
                Err(message) => println!("{} = {}", $name, message),
            }
        };
    }

    match cmd {
        QuerySsaoRadius => report!("ssao-radius", "{:.6}", ssao().map(|s| s.radius)),
        QuerySsaoIntensity => report!("ssao-intensity", "{:.6}", ssao().map(|s| s.intensity)),
        QuerySsaoBias => report!("ssao-bias", "{:.6}", ssao().map(|s| s.bias)),
        QuerySsaoSamples => report!("ssao-samples", "{}", ssao().map(|s| s.num_samples)),
        QuerySsaoDirections => report!(
            "ssao-directions",
            "{}",
            ssao().map(|s| (s.num_samples / 4).max(1))
        ),
        QuerySsaoTemporalAlpha => report!(
            "ssao-temporal-alpha",
            "{:.6}",
            manager.map(|gi| gi.ssao_temporal_alpha())
        ),
        QuerySsaoTemporalEnabled => report!(
            "ssao-temporal",
            "{}",
            manager.map(|gi| on_off(gi.ssao_temporal_enabled()))
        ),
        QuerySsaoBlur => report!(
            "ssao-blur",
            "{}",
            manager.map(|_| on_off(viewer.ssao_blur_enabled))
        ),
        QuerySsaoComposite => report!(
            "ssao-composite",
            "{}",
            manager.map(|_| on_off(viewer.use_ssao_composite))
        ),
        QuerySsaoMul => report!(
            "ssao-mul",
            "{:.6}",
            manager.map(|_| viewer.ssao_composite_mul)
        ),
        QuerySsaoTechnique => report!(
            "ssao-technique",
            "{}",
            ssao().map(|s| if s.technique != 0 { "gtao" } else { "ssao" })
        ),
        QuerySsgiSteps => report!("ssgi-steps", "{}", ssgi().map(|s| s.num_steps)),
        QuerySsgiRadius => report!("ssgi-radius", "{:.6}", ssgi().map(|s| s.radius)),
        QuerySsgiHalf => report!(
            "ssgi-half",
            "{}",
            manager
                .and_then(|gi| gi.ssgi_half_res().ok_or(UNAVAILABLE))
                .map(on_off)
        ),
        QuerySsgiTemporalAlpha => report!(
            "ssgi-temporal-alpha",
            "{:.6}",
            ssgi().map(|s| s.temporal_alpha)
        ),
        QuerySsgiTemporalEnabled => report!(
            "ssgi-temporal",
            "{}",
            ssgi().map(|s| on_off(s.temporal_enabled != 0))
        ),
        QuerySsgiEdges => report!(
            "ssgi-edges",
            "{}",
            ssgi().map(|s| on_off(s.use_edge_aware != 0))
        ),
        QuerySsgiUpsampleSigmaDepth => report!(
            "ssgi-upsample-sigma-depth",
            "{:.6}",
            ssgi().map(|s| s.upsample_depth_sigma)
        ),
        QuerySsgiUpsampleSigmaNormal => report!(
            "ssgi-upsample-sigma-normal",
            "{:.6}",
            ssgi().map(|s| s.upsample_normal_sigma)
        ),
        _ => return false,
    }
    true
}
