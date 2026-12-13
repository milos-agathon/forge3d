use super::*;

screen_space_methods! {
    "SSGI", "screen-space global illumination", ssgi_enabled, ssgi_settings: PySSGISettings,
    enable_ssgi, disable_ssgi, is_ssgi_enabled, set_ssgi_settings, get_ssgi_settings,
    [
        ray_steps, ray_radius, ray_thickness, intensity,
        temporal_alpha, use_half_res != 0, ibl_fallback,
    ]
}
