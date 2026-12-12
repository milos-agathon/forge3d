use super::parse::{extract_array_attr, extract_attr, read_attrs, read_settings};
use super::*;

pub(super) fn parse_probe_settings(params: &Bound<'_, PyAny>) -> ProbeSettingsNative {
    read_settings::<ProbeSettingsNative>(params, "probes", |probes, settings| {
        read_attrs!(probes, settings; enabled);
        if !settings.enabled {
            return;
        }
        read_attrs!(probes, settings; grid_dims);
        settings.origin = extract_attr(probes, "origin").ok();
        settings.spacing = extract_attr(probes, "spacing").ok();
        read_attrs!(probes, settings; height_offset, ray_count);
        settings.fallback_blend_distance = extract_attr(probes, "fallback_blend_distance").ok();
        settings.sky_color = extract_array_attr(probes, "sky_color", settings.sky_color);
        read_attrs!(probes, settings; sky_intensity);
    })
}

pub(super) fn parse_reflection_probe_settings(
    params: &Bound<'_, PyAny>,
) -> ReflectionProbeSettingsNative {
    read_settings::<ReflectionProbeSettingsNative>(params, "reflection_probes", |probes, settings| {
        read_attrs!(probes, settings; enabled);
        if !settings.enabled {
            return;
        }
        read_attrs!(probes, settings; grid_dims);
        settings.origin = extract_attr(probes, "origin").ok();
        settings.spacing = extract_attr(probes, "spacing").ok();
        read_attrs!(probes, settings; height_offset, resolution, ray_count, trace_steps, trace_refine_steps);
        settings.fallback_blend_distance = probes.getattr("fallback_blend_distance").ok().and_then(|value| {
            select_value!(let Ok(single) = value.extract::<f32>() =>
                Some((single, single)); otherwise value.extract::<(f32, f32)>().ok())
        });
        // Preserve the legacy reads even though reflection probes ignore the sky values.
        let _unused_sky_color = extract_array_attr(probes, "sky_color", [0.6, 0.75, 1.0]);
        let _unused_sky_intensity: f32 = extract_attr(probes, "sky_intensity").unwrap_or(1.0);
        read_attrs!(probes, settings; strength);
    })
}
