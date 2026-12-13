use super::parse::{extract_array_attr, extract_attr, read_attrs, read_settings};
use super::*;

fn optional_path(materials: &Bound<'_, PyAny>, name: &str) -> Option<String> {
    extract_attr::<Option<String>>(materials, name)
        .ok()
        .flatten()
        .filter(|value| !value.is_empty())
}

pub(super) fn parse_material_layer_settings(
    params: &Bound<'_, PyAny>,
) -> MaterialLayerSettingsNative {
    read_settings::<MaterialLayerSettingsNative>(params, "materials", |materials, settings| {
        let variation = materials.getattr("variation").ok();
        settings.normal_path = optional_path(materials, "normal_path");
        settings.roughness_path = optional_path(materials, "roughness_path");
        settings.mask_path = optional_path(materials, "mask_path");
        settings.albedo_path = optional_path(materials, "albedo_path");

        read_attrs!(materials, settings;
            snow_enabled, snow_altitude_min, snow_altitude_blend,
            snow_slope_max, snow_slope_blend, snow_aspect_influence,
        );
        settings.snow_color = extract_array_attr(materials, "snow_color", settings.snow_color);
        read_attrs!(materials, settings; snow_roughness, snow_subsurface_strength);
        settings.snow_subsurface_tint =
            extract_array_attr(materials, "snow_subsurface_tint", settings.snow_subsurface_tint);

        read_attrs!(materials, settings; rock_enabled, rock_slope_min, rock_slope_blend);
        settings.rock_color = extract_array_attr(materials, "rock_color", settings.rock_color);
        read_attrs!(materials, settings; rock_roughness, rock_subsurface_strength);
        settings.rock_subsurface_tint =
            extract_array_attr(materials, "rock_subsurface_tint", settings.rock_subsurface_tint);

        read_attrs!(materials, settings;
            wetness_enabled, wetness_strength, wetness_slope_influence, wetness_subsurface_strength,
        );
        settings.wetness_subsurface_tint =
            extract_array_attr(materials, "wetness_subsurface_tint", settings.wetness_subsurface_tint);

        if let Some(variation) = variation.as_ref() {
            let mut noise = MaterialNoiseSettingsNative::default();
            read_attrs!(variation, noise;
                macro_scale, detail_scale, octaves,
                snow_macro_amplitude, snow_detail_amplitude,
                rock_macro_amplitude, rock_detail_amplitude,
                wetness_macro_amplitude, wetness_detail_amplitude,
            );
            settings.variation = noise;
        }

        read_attrs!(materials, settings; physical_normals, albedo_linear_light);
    })
}

pub(super) fn parse_vector_overlay_settings(
    params: &Bound<'_, PyAny>,
) -> VectorOverlaySettingsNative {
    read_settings::<VectorOverlaySettingsNative>(params, "vector_overlay", |overlay, settings| {
        read_attrs!(overlay, settings; depth_test, depth_bias, depth_bias_slope, halo_enabled, halo_width);
        settings.halo_color = extract_array_attr(overlay, "halo_color", settings.halo_color);
        read_attrs!(overlay, settings; halo_blur, contour_enabled, contour_width);
        settings.contour_color = extract_array_attr(overlay, "contour_color", settings.contour_color);
    })
}
