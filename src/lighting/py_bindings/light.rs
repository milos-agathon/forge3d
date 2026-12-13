use crate::core::error::OrError as _;
use crate::lighting::types::Light;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

fn extract_f32_array<const N: usize>(obj: &PyAny, name: &str) -> PyResult<[f32; N]> {
    let list: &PyList = obj
        .downcast()
        .map_err(|_| PyValueError::new_err(format!("{} must be a list", name)))?;

    reject_if!(list.len() != N => PyValueError::new_err(format!("{} must have {} elements", name, N)));

    let mut arr = [0.0f32; N];
    for (i, item) in list.iter().enumerate() {
        arr[i] = item
            .extract::<f32>()
            .map_err(|_| PyValueError::new_err(format!("{} elements must be floats", name)))?;
    }
    Ok(arr)
}

#[cfg(feature = "extension-module")]
#[pyclass(get_all, set_all, module = "forge3d._forge3d", name = "Light")]
#[derive(Clone)]
pub struct PyLight {
    pub light_type: String,
    pub intensity: f32,
    pub color: Vec<f32>,
    pub azimuth: f32,
    pub elevation: f32,
    pub position: Vec<f32>,
    pub direction: Vec<f32>,
    pub range: f32,
    pub spot_inner: f32,
    pub spot_outer: f32,
    pub env_texture_index: u32,
    pub area_width: f32,
    pub area_height: f32,
}

#[cfg(feature = "extension-module")]
#[pymethods]
impl PyLight {
    #[new]
    #[pyo3(signature = (light_type="Directional", intensity=3.0, color=None, azimuth=135.0, elevation=35.0, position=None, direction=None, range=2000.0, spot_inner=20.0, spot_outer=35.0, env_texture_index=0, area_width=1.0, area_height=1.0))]
    pub fn new(
        light_type: &str,
        intensity: f32,
        color: Option<Vec<f32>>,
        azimuth: f32,
        elevation: f32,
        position: Option<Vec<f32>>,
        direction: Option<Vec<f32>>,
        range: f32,
        spot_inner: f32,
        spot_outer: f32,
        env_texture_index: u32,
        area_width: f32,
        area_height: f32,
    ) -> PyResult<Self> {
        let color = color.unwrap_or(vec![1.0, 1.0, 1.0]);
        let position = position.unwrap_or(vec![0.0, 0.0, 0.0]);
        let direction = direction.unwrap_or(vec![0.0, -1.0, 0.0]);

        reject_if! {
            via PyValueError::new_err;
            color.len() != 3 => "color must have 3 elements (RGB)",
            position.len() != 3 => "position must have 3 elements (XYZ)",
            direction.len() != 3 => "direction must have 3 elements (XYZ)",
        }

        Ok(Self {
            light_type: light_type.to_string(),
            intensity,
            color,
            azimuth,
            elevation,
            position,
            direction,
            range,
            spot_inner,
            spot_outer,
            env_texture_index,
            area_width,
            area_height,
        })
    }
}

impl PyLight {
    pub fn to_native(&self) -> PyResult<Light> {
        let color = [self.color[0], self.color[1], self.color[2]];
        let position = [self.position[0], self.position[1], self.position[2]];
        let direction = [self.direction[0], self.direction[1], self.direction[2]];

        let light = match self.light_type.as_str() {
            "Directional" => {
                Light::directional(self.azimuth, self.elevation, self.intensity, color)
            }
            "Point" => Light::point(position, self.range, self.intensity, color),
            "Spot" => Light::spot(
                position,
                direction,
                self.range,
                self.spot_inner,
                self.spot_outer,
                self.intensity,
                color,
            ),
            "Environment" => Light::environment(self.intensity, self.env_texture_index),
            "AreaRect" => Light::area_rect(
                position,
                direction,
                self.area_width,
                self.area_height,
                self.intensity,
                color,
            ),
            "AreaDisk" => {
                Light::area_disk(position, direction, self.area_width, self.intensity, color)
            }
            "AreaSphere" => Light::area_sphere(position, self.area_width, self.intensity, color),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown light type: {}",
                    self.light_type
                )))
            }
        };

        Ok(light)
    }
}

#[cfg(feature = "extension-module")]
pub fn parse_light_dict(_py: Python, dict: &PyAny) -> PyResult<Light> {
    let dict = dict
        .downcast::<PyDict>().or_value_error("Light spec must be a dict")?;

    let light_type: String = dict
        .get_item("type")?.or_value_error("Light dict must have 'type' key")?
        .extract()?;

    // A present primary key wins even when its value is None. Historical
    // aliases ignore lookup errors, while primary lookup errors propagate.
    let aliased = |key: &str, alias: &str| -> PyResult<Option<&PyAny>> {
        Ok(dict.get_item(key)?.or_else(|| dict.get_item(alias).ok().flatten()))
    };
    let scalar = |key: &str| dict.get_item(key)?.map(PyAny::extract::<f32>).transpose();
    let position = |missing: &'static str| {
        aliased("position", "pos")?
            .ok_or_else(|| PyValueError::new_err(missing))?
            .extract::<[f32; 3]>()
    };
    let area_direction = || {
        aliased("direction", "dir")?.map(PyAny::extract::<[f32; 3]>).transpose()
    };

    let intensity = aliased("intensity", "power")?.map(PyAny::extract).transpose()?.unwrap_or(1.0);
    let color = aliased("color", "rgb")?
        .map(|v| extract_f32_array::<3>(v, "color"))
        .transpose()?
        .unwrap_or([1.0; 3]);

    match light_type.to_lowercase().as_str() {
        "directional" => {
            let azimuth = scalar("azimuth")?.unwrap_or(135.0);
            let elevation = scalar("elevation")?.unwrap_or(35.0);
            Ok(Light::directional(azimuth, elevation, intensity, color))
        }
        "point" => {
            let position = position("Point light requires 'position'")?;
            let range = scalar("range")?.unwrap_or(100.0);
            Ok(Light::point(position, range, intensity, color))
        }
        "spot" => {
            let position = position("Spot light requires 'position'")?;
            let direction = aliased("direction", "dir")?
                .or_value_error("Spot light requires 'direction'")?
                .extract::<[f32; 3]>()?;
            let range = scalar("range")?.unwrap_or(100.0);
            let outer_angle = aliased("cone_angle", "angle")?
                .map(PyAny::extract)
                .transpose()?
                .unwrap_or(35.0);
            let inner_angle = scalar("inner_angle")?.unwrap_or(outer_angle * 0.6);
            Ok(Light::spot(
                position, direction, range, inner_angle, outer_angle, intensity, color,
            ))
        }
        "environment" | "env" => {
            let texture_index = aliased("texture_index", "env_texture_index")?
                .map(PyAny::extract)
                .transpose()?
                .unwrap_or(0);
            Ok(Light::environment(intensity, texture_index))
        }
        "area_rect" | "arearect" => {
            let position = position("Area rect light requires 'position'")?;
            let direction = area_direction()?.unwrap_or([0.0, -1.0, 0.0]);
            let area_extent = dict
                .get_item("area_extent")?.or_value_error("Area rect light requires 'area_extent'")?;
            let [width, height] = extract_f32_array::<2>(area_extent, "area_extent")?;
            Ok(Light::area_rect(
                position, direction, width, height, intensity, color,
            ))
        }
        "area_disk" | "areadisk" => {
            let position = position("Area disk light requires 'position'")?;
            let direction = area_direction()?.unwrap_or([0.0, -1.0, 0.0]);
            let radius = scalar("radius")?.unwrap_or(1.0);
            Ok(Light::area_disk(position, direction, radius, intensity, color))
        }
        "area_sphere" | "areasphere" => {
            let position = position("Area sphere light requires 'position'")?;
            let radius = scalar("radius")?.unwrap_or(1.0);
            Ok(Light::area_sphere(position, radius, intensity, color))
        }
        _ => Err(PyValueError::new_err(format!("Unknown light type: {light_type}"))),
    }
}
