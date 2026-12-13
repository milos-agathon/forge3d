use crate::core::error::OrError as _;
use super::parse::*;
use super::private_impl::NestedTerrainInputs;
use super::*;

fn typed_value<'py, T: FromPyObject<'py>>(
    value: &Bound<'py, PyAny>,
    error: &'static str,
) -> PyResult<T> {
    value.extract().map_err(|_| PyValueError::new_err(error))
}

impl TerrainRenderParams {
    pub(crate) fn from_python_params(py: Python<'_>, object: Bound<'_, PyAny>) -> PyResult<Self> {
        let params = &object;
        let finite = |name: &str| to_finite_f32(params.getattr(name)?.as_gil_ref(), name);
        let size_px = tuple_to_u32_pair(params.getattr("size_px")?.as_gil_ref(), "size_px")?;
        let render_scale = finite("render_scale")?;
        let terrain_span = finite("terrain_span")?;
        let msaa_samples: u32 = typed_value(
            &params.getattr("msaa_samples")?,
            "msaa_samples must be an integer >= 1",
        )?;
        let z_scale = finite("z_scale")?;
        reject_if! {
            via PyValueError::new_err;
            !matches!(msaa_samples, 1 | 2 | 4 | 8) => "msaa_samples must be one of 1, 2, 4, or 8",
            render_scale <= 0.0 => "render_scale must be positive",
            terrain_span <= 0.0 => "terrain_span must be positive",
            z_scale <= 0.0 => "z_scale must be positive",
        }

        let cam_target = list_to_vec3(params.getattr("cam_target")?.as_gil_ref(), "cam_target")?;
        let cam_radius = finite("cam_radius")?;
        let cam_phi_deg = finite("cam_phi_deg")?;
        let cam_theta_deg = finite("cam_theta_deg")?;
        reject_if!(cam_radius <= 0.0 => PyValueError::new_err("cam_radius must be positive"));
        let cam_gamma_deg: f32 = typed_value(
            &params.getattr("cam_gamma_deg")?,
            "cam_gamma_deg must be a float value",
        )?;
        let fov_y_deg = finite("fov_y_deg")?;
        reject_if!(!(0.0..=180.0).contains(&fov_y_deg) =>
            PyValueError::new_err("fov_y_deg must be within [0, 180]"));
        let clip = tuple_to_f32_pair(params.getattr("clip")?.as_gil_ref(), "clip")?;
        reject_if!(clip.0 <= 0.0 || clip.0 >= clip.1 =>
            PyValueError::new_err("clip tuple must satisfy near > 0 and near < far"));

        let exposure = finite("exposure")?;
        let gamma = finite("gamma")?;
        reject_if!(gamma <= 0.0 => PyValueError::new_err("gamma must be positive"));
        let albedo_mode: String = typed_value(
            &params.getattr("albedo_mode")?,
            "albedo_mode must be a string",
        )?;
        let colormap_strength = finite("colormap_strength")?;
        match albedo_mode.as_str() {
            "colormap" | "mix" | "material" => {}
            other => {
                return Err(PyValueError::new_err(format!("albedo_mode '{other}' is not supported")))
            }
        }
        reject_if!(!(0.0..=1.0).contains(&colormap_strength) =>
            PyValueError::new_err("colormap_strength must be between 0 and 1"));
        let finite_or = |name: &str, fallback| match params.getattr(name) {
            Ok(value) => to_finite_f32(value.as_gil_ref(), name),
            Err(_) => Ok(fallback),
        };
        let hue_variation_strength = finite_or("hue_variation_strength", 0.08)?.clamp(0.0, 0.2);
        let material_slope_bias = finite_or("material_slope_bias", 1.0)?.clamp(0.0, 1.0);
        let optional = |name: &str| params.getattr(name).ok().filter(|value| !value.is_none());
        let material_layer_centers = if let Some(value) = optional("material_layer_centers") {
            let centers: Vec<f32> = typed_value(
                &value,
                "material_layer_centers must be a sequence of floats",
            )?;
            validate_material_layer_centers(&centers)?;
            Some(centers)
        } else {
            None
        };
        let nodata_height_below = optional("nodata_height_below")
            .map(|value| to_finite_f32(value.as_gil_ref(), "nodata_height_below"))
            .transpose()?;

        let ao_weight = extract_attr::<f32>(params, "ao_weight")
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);

        let height_curve_mode: String = typed_value(
            &params.getattr("height_curve_mode")?,
            "height_curve_mode must be a string",
        )?;
        let valid_modes = ["linear", "pow", "smoothstep", "lut"];
        reject_if!(!valid_modes.contains(&height_curve_mode.as_str()) =>
            PyValueError::new_err(format!(
                "height_curve_mode must be one of {valid_modes:?}, got {height_curve_mode}"
            )));
        let height_curve_strength = finite("height_curve_strength")?.clamp(0.0, 1.0);
        let height_curve_power = finite("height_curve_power")?;
        reject_if!(height_curve_power <= 0.0 =>
            PyValueError::new_err("height_curve_power must be greater than zero"));

        let lambert_contrast = extract_attr::<f32>(params, "lambert_contrast")
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let colormap_srgb = extract_attr::<bool>(params, "colormap_srgb").unwrap_or(false);
        let output_srgb_eotf = extract_attr::<bool>(params, "output_srgb_eotf").unwrap_or(false);

        let string_or = |name: &str, fallback: &str| {
            extract_attr::<String>(params, name).unwrap_or_else(|_| fallback.to_owned())
        };
        let camera_mode = string_or("camera_mode", "screen");
        let culling = string_or("culling", "frustum");
        reject_if!(!matches!(culling.as_str(), "none" | "frustum" | "hzb_two_phase") =>
            PyValueError::new_err("culling must be one of 'none', 'frustum', or 'hzb_two_phase'"));
        let shading = string_or("shading", "forward");
        reject_if!(!matches!(shading.as_str(), "forward" | "visibility") =>
            PyValueError::new_err("shading must be one of 'forward' or 'visibility'"));
        let terrain_shading_model = match params.getattr("terrain_shading_model") {
            Ok(value) => value
                .extract::<String>().or_value_error("terrain_shading_model must be a string")?,
            Err(error)
                if error.is_instance_of::<pyo3::exceptions::PyAttributeError>(params.py()) =>
            {
                "stylized".to_string()
            }
            Err(error) => return Err(error),
        };
        reject_if! {
            !matches!(terrain_shading_model.as_str(), "stylized" | "lambert_physical") => PyValueError::new_err(
                "terrain_shading_model must be one of 'stylized' or 'lambert_physical'",
            ),
        }
        let vt_store_path = optional("vt_store").and_then(|value| {
            value
                .extract::<String>()
                .ok()
                .or_else(|| value.getattr("path").ok()?.extract::<String>().ok())
        });
        let prefetch_horizon_ms =
            extract_attr::<f32>(params, "prefetch_horizon_ms").unwrap_or(100.0);
        reject_if!(!prefetch_horizon_ms.is_finite() || prefetch_horizon_ms < 0.0 =>
            PyValueError::new_err("prefetch_horizon_ms must be finite and >= 0"));
        let vt_upload_budget_bytes =
            extract_attr::<u64>(params, "vt_upload_budget_bytes").unwrap_or(16 * 1024 * 1024);
        reject_if!(vt_upload_budget_bytes == 0 =>
            PyValueError::new_err("vt_upload_budget_bytes must be greater than zero"));
        let debug_mode = extract_attr::<u32>(params, "debug_mode").unwrap_or(0);
        let aa_samples = extract_attr::<u32>(params, "aa_samples")
            .unwrap_or(1)
            .max(1);
        let aa_seed = extract_optional_value::<u64>(params, "aa_seed");
        let terrain_data_revision = optional("terrain_data_revision")
            .map(|value| {
                typed_value::<u64>(
                    &value,
                    "terrain_data_revision must be a non-negative integer",
                )
            })
            .transpose()?;
        let chronos_frame_json = optional("chronos_frame_json")
            .map(|value| typed_value::<String>(&value, "chronos_frame_json must be a string"))
            .transpose()?;

        let height_curve_lut = read_height_curve_lut(params, &height_curve_mode)?;
        let nested =
            NestedTerrainInputs::read(params, chronos_frame_json.as_deref(), aa_seed, aa_samples)?;

        Ok(record_fields! { Self;
            (fields
                size_px,
                render_scale,
                terrain_span,
                msaa_samples,
                z_scale,
                cam_target,
                cam_radius,
                cam_phi_deg,
                cam_theta_deg,
                cam_gamma_deg,
                fov_y_deg,
                clip,
                exposure,
                gamma,
                albedo_mode,
                colormap_strength,
                hue_variation_strength,
                material_slope_bias,
                material_layer_centers,
                nodata_height_below,
                ao_weight,
                height_curve_mode,
                height_curve_strength,
                height_curve_power,
                lambert_contrast,
                colormap_srgb,
                output_srgb_eotf,
                camera_mode,
                culling,
                shading,
                terrain_shading_model,
                vt_store_path,
                prefetch_horizon_ms,
                vt_upload_budget_bytes,
                debug_mode,
                aa_samples,
                aa_seed,
                terrain_data_revision,
                chronos_frame: nested.chronos_frame,
                height_curve_lut,
            )
            (from nested; overlays, light, ibl, shadows, triplanar, pom, lod, sampling, clamp)
            (fields
                python_object: object.into_py(py),
            )
            (from nested; media, anamnesis_input_snapshot, decoded, water_optics)
        })
    }
}

fn read_height_curve_lut(params: &Bound<'_, PyAny>, mode: &str) -> PyResult<Option<Arc<Vec<f32>>>> {
    return_if!(mode != "lut" => Ok(None));
    let raw_lut = params.getattr("height_curve_lut")?;
    let lut_vec: Vec<f32> = raw_lut.extract()
        .or_value_error("height_curve_lut must be convertible to a 1D float array")?;
    reject_if! {
        via PyValueError::new_err;
        lut_vec.len() != 256 => "height_curve_lut must have length 256 when height_curve_mode='lut'",
        lut_vec.iter().any(|v| !v.is_finite() || *v < 0.0 || *v > 1.0) =>
            "height_curve_lut values must be finite floats within [0, 1]",
    }
    Ok(Some(Arc::new(lut_vec)))
}

/// One centre per material layer (at most four), each finite and inside
/// `[0, 1]`, strictly increasing so every layer owns a distinct height band.
fn validate_material_layer_centers(centers: &[f32]) -> PyResult<()> {
    reject_if! {
        via PyValueError::new_err;
        centers.is_empty() || centers.len() > 4 => "material_layer_centers must hold 1 to 4 values",
        centers.iter().any(|c| !c.is_finite() || !(0.0..=1.0).contains(c)) =>
            "material_layer_centers values must be finite and within [0, 1]",
        centers.windows(2).any(|pair| pair[1] <= pair[0]) =>
            "material_layer_centers must be strictly increasing",
    }
    Ok(())
}
