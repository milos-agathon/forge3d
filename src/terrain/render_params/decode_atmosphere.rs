use super::parse::{extract_attr, read_attrs, read_optional_settings};
use super::*;

pub(super) fn parse_volumetrics_settings(params: &Bound<'_, PyAny>) -> VolumetricsSettingsNative {
    read_optional_settings::<VolumetricsSettingsNative>(params, "volumetrics", |volumetrics, settings| {
        let mode = extract_attr::<String>(volumetrics, "mode").ok();
        read_attrs!(volumetrics, settings; enabled);
        settings.mode = match mode.as_deref() {
            Some("height") => VolumetricsModeNative::Height,
            Some("exponential") => VolumetricsModeNative::Exponential,
            _ => VolumetricsModeNative::Uniform,
        };
        read_attrs!(volumetrics, settings;
            density, height_falloff, base_height, scattering, absorption, phase_g,
            light_shafts, shaft_intensity, shaft_samples, use_shadows, half_res,
        );
    })
}

fn optional_attr<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    match obj.getattr(name) {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(obj.py()) => {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

/// Only a missing attribute selects the default. Keep getter and conversion errors.
fn sky_attr<'py, T: FromPyObject<'py>>(sky: &Bound<'py, PyAny>, name: &str) -> PyResult<Option<T>> {
    optional_attr(sky, name)?
        .map(|value| value.extract())
        .transpose()
}

pub(super) fn parse_sky_settings(params: &Bound<'_, PyAny>) -> PyResult<SkySettingsNative> {
    let Some(sky) = optional_attr(params, "sky")?.filter(|value| !value.is_none()) else {
        return Ok(SkySettingsNative::default());
    };

    let model_name =
        sky_attr::<String>(&sky, "model")?.unwrap_or_else(|| "hosek-wilkie".to_string());
    let model = match model_name.as_str() {
        "preetham" => 0,
        "hosek-wilkie" | "hosek_wilkie" | "hosekwilkie" => 1,
        "approximate" | "legacy" => 2,
        "aether" => 3,
        // The scene's environment map drawn as the background; see sky_hdri.wgsl.
        "hdri" => crate::terrain::renderer::atmosphere::SKY_MODEL_HDRI,
        _ => {
            return Err(PyValueError::new_err(format!(
            "sky.model must be preetham, hosek-wilkie, approximate, aether, or hdri; got {model_name:?}"
        )))
        }
    };
    let provided_lut_handle = match optional_attr(&sky, "lut_handle")? {
        Some(value) if !value.is_none() => {
            let handle = value
                .extract::<PyRef<'_, crate::py_types::PyAtmosphereLutHandle>>()
                .map_err(|_| {
                    pyo3::exceptions::PyTypeError::new_err(
                        "sky.lut_handle must be an AtmosphereLutHandle returned by atmosphere_bake_luts()",
                    )
                })?;
            Some(handle.core_handle().clone())
        }
        _ => None,
    };
    reject_if!(provided_lut_handle.is_some() && model != 3 =>
        PyValueError::new_err("sky.lut_handle requires sky.model='aether'"));

    let number = |name: &str| sky_attr::<f32>(&sky, name);
    let defaults = SkySettingsNative::default();
    let turbidity_supplied = number("turbidity")?;
    let ground_albedo_supplied = number("ground_albedo")?;
    let ozone_du_supplied = number("ozone_du")?;
    let mie_g_supplied = number("mie_g")?;
    if let Some(handle) = provided_lut_handle.as_ref() {
        let config = handle.config();
        let mismatched = [
            ("turbidity", turbidity_supplied, config.turbidity),
            (
                "ground_albedo",
                ground_albedo_supplied,
                config.ground_albedo,
            ),
            ("ozone_du", ozone_du_supplied, config.ozone_du),
            ("mie_g", mie_g_supplied, config.mie_g),
        ]
        .into_iter()
        .find_map(|(name, supplied, expected)| {
            supplied
                .filter(|actual| actual.to_bits() != expected.to_bits())
                .map(|actual| (name, actual, expected))
        });
        apply_if!(let Some((name, actual, expected)) = mismatched =>
            return Err(PyValueError::new_err(format!(
                "sky.{name}={actual} does not match the exact LUT handle value {expected}; refusing to substitute or relabel transport"
            ))));
    }
    let handle_config = provided_lut_handle.as_ref().map(|handle| handle.config());
    let turbidity = turbidity_supplied
        .unwrap_or_else(|| handle_config.map_or(defaults.turbidity, |config| config.turbidity));
    let ground_albedo = ground_albedo_supplied.unwrap_or_else(|| {
        handle_config.map_or(defaults.ground_albedo, |config| config.ground_albedo)
    });
    let ozone_du = ozone_du_supplied
        .unwrap_or_else(|| handle_config.map_or(defaults.ozone_du, |config| config.ozone_du));
    let mie_g = mie_g_supplied
        .unwrap_or_else(|| handle_config.map_or(defaults.mie_g, |config| config.mie_g));

    let sun_intensity = number("sun_intensity")?.unwrap_or(defaults.sun_intensity);
    let sun_size = number("sun_size")?.unwrap_or(defaults.sun_size);
    let aerial_density = number("aerial_density")?.unwrap_or(defaults.aerial_density);
    let sky_exposure = number("sky_exposure")?.unwrap_or(defaults.sky_exposure);
    reject_if! {
        via PyValueError::new_err;
        !turbidity.is_finite() || !(1.0..=10.0).contains(&turbidity) =>
            "sky.turbidity must be finite and in [1, 10]",
        !ground_albedo.is_finite() || !(0.0..=1.0).contains(&ground_albedo) =>
            "sky.ground_albedo must be finite and in [0, 1]",
        !ozone_du.is_finite() || !(0.0..=600.0).contains(&ozone_du) =>
            "sky.ozone_du must be finite and in [0, 600] DU",
        !mie_g.is_finite() || !(0.0..=0.99).contains(&mie_g) =>
            "sky.mie_g must be finite and in [0.0, 0.99]",
        !sun_intensity.is_finite() || sun_intensity < 0.0 => "sky.sun_intensity must be finite and >= 0",
        !sun_size.is_finite() || sun_size < 0.0 => "sky.sun_size must be finite and >= 0",
        !aerial_density.is_finite() || !(0.0..=10.0).contains(&aerial_density) =>
            "sky.aerial_density must be finite and in [0.0, 10.0]",
        !sky_exposure.is_finite() || sky_exposure < 0.0 => "sky.sky_exposure must be finite and >= 0",
    }
    let lut_handle = if model == 3 {
        match provided_lut_handle {
            Some(handle) => Some(handle),
            None => {
                let config = crate::core::atmosphere::AtmosphereConfig {
                    turbidity,
                    ozone_du,
                    mie_g,
                    ground_albedo,
                    ..Default::default()
                };
                Some(
                    crate::core::atmosphere::AtmosphereLutHandle::load_shipped(config).map_err(
                        format_error!(block py error => pyo3::exceptions::PyRuntimeError;
                            "AETHER TerrainRenderer could not resolve the shipped LUT bank: {error}. Custom physical inputs require lut_handle=atmosphere_bake_luts(...) from an atmosphere-bake build; no nearby or legacy LUT was substituted."
                        ),
                    )?,
                )
            }
        }
    } else {
        None
    };
    Ok(SkySettingsNative {
        enabled: sky_attr::<bool>(&sky, "enabled")?.unwrap_or(defaults.enabled),
        model,
        turbidity,
        ground_albedo,
        ozone_du,
        mie_g,
        sun_intensity,
        sun_size,
        aerial_perspective: sky_attr::<bool>(&sky, "aerial_perspective")?
            .unwrap_or(defaults.aerial_perspective),
        aerial_density,
        sky_exposure,
        lut_handle,
    })
}
