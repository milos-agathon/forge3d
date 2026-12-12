use super::*;

screen_space_methods! {
    "SSR", "screen-space reflections", ssr_enabled, ssr_settings: PySSRSettings,
    enable_ssr, disable_ssr, is_ssr_enabled, set_ssr_settings, get_ssr_settings,
    [
        max_steps, max_distance, thickness, stride,
        intensity, roughness_fade, edge_fade, temporal_alpha,
    ]
}
