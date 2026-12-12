use super::native_vt::{TerrainVTSettingsNative, VTLayerFamilyNative};
use super::parse::{extract_attr, read_attrs, read_optional_settings};
use pyo3::prelude::*;

pub(super) fn parse_vt_settings(params: &Bound<'_, PyAny>) -> TerrainVTSettingsNative {
    read_optional_settings::<TerrainVTSettingsNative>(params, "vt", |vt_obj, settings| {
        read_attrs!(vt_obj, settings; enabled);
        return_if!(!settings.enabled);
        read_attrs!(vt_obj, settings; atlas_size, residency_budget_mb, max_mip_levels, use_feedback);
        // Extract layers
        if let Ok(layers_obj) = vt_obj.getattr("layers") {
            if let Ok(layers_list) = layers_obj.extract::<Vec<Bound<'_, PyAny>>>() {
                for layer_obj in layers_list {
                    if let Ok(family) = extract_attr::<String>(&layer_obj, "family") {
                        let virtual_size_px: (u32, u32) =
                            extract_attr(&layer_obj, "virtual_size_px").unwrap_or((4096, 4096));

                        let tile_size: u32 = extract_attr(&layer_obj, "tile_size").unwrap_or(248);

                        let tile_border: u32 = extract_attr(&layer_obj, "tile_border").unwrap_or(4);

                        let fallback: [f32; 4] = layer_obj
                            .getattr("fallback")
                            .and_then(|v| {
                                let list: Vec<f32> = v.extract()?;
                                result_if!(
                                    list.len() >= 4 => [list[0], list[1], list[2], list[3]],
                                    PyErr::new::<pyo3::exceptions::PyValueError, _>(""),
                                )
                            })
                            .unwrap_or([0.5, 0.5, 0.5, 1.0]);

                        settings.layers.push(VTLayerFamilyNative {
                            family,
                            virtual_size: virtual_size_px,
                            tile_size,
                            tile_border,
                            fallback,
                        });
                    }
                }
            }
        }
    })
}
