use std::{collections::HashMap, path::PathBuf};

use crate::gis::error::{GisError, GisResult};

pub const WARNING_MISSING_CRS: &str = "missing_crs";
pub const WARNING_MISSING_TRANSFORM: &str = "missing_transform";
pub const WARNING_NOT_GEOREFERENCED: &str = "not_georeferenced";
pub const WARNING_ROTATED_OR_SHEARED: &str = "rotated_or_sheared_transform";
pub const WARNING_PER_BAND_NODATA_MISMATCH: &str = "per_band_nodata_mismatch";
pub const WARNING_METADATA_UNAVAILABLE: &str = "metadata_unavailable";
pub const WARNING_ASSIGNMENT_NOT_REPROJECTION: &str = "assignment_not_reprojection";

#[derive(Debug, Clone, PartialEq)]
pub struct RasterWarning {
    pub code: String,
    pub message: String,
    pub field: Option<String>,
}

impl RasterWarning {
    pub(super) fn rotated_or_sheared() -> Self {
        Self::new(
            WARNING_ROTATED_OR_SHEARED,
            "transform contains rotation or shear terms",
            Some("transform"),
        )
    }

    pub(super) fn crs_assignment() -> Self {
        Self::new(
            WARNING_ASSIGNMENT_NOT_REPROJECTION,
            "CRS assignment updates metadata only; coordinates and pixel values were not reprojected",
            Some("crs"),
        )
    }

    pub fn new(
        code: &'static str,
        message: impl Into<String>,
        field: Option<&'static str>,
    ) -> Self {
        Self {
            code: code.to_string(),
            message: message.into(),
            field: field.map(str::to_string),
        }
    }
}

pub(super) fn warnings_json(warnings: &[RasterWarning]) -> serde_json::Value {
    serde_json::Value::Array(
        crate::util::map_collect(warnings.iter(), |warning| {
            serde_json::json!({
                "code": warning.code,
                "message": warning.message,
                "field": warning.field,
            })
        }),
    )
}

// The raster storage variant, NumPy type and TIFF sample tags describe the same samples.
macro_rules! raster_sample_types {
    ($declare:ident) => {
        $declare! {
            U8,  u8,  UInt8,   "uint8",    8, 1;
            I16, i16, Int16,   "int16",   16, 2;
            U16, u16, UInt16,  "uint16",  16, 1;
            I32, i32, Int32,   "int32",   32, 2;
            U32, u32, UInt32,  "uint32",  32, 1;
            F32, f32, Float32, "float32", 32, 3;
            F64, f64, Float64, "float64", 64, 3;
        }
    };
}

pub(super) use raster_sample_types;

macro_rules! raster_dtypes {
    ($($data:ident, $sample:ty, $kind:ident, $name:literal, $bits:literal, $format:literal;)+) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum RasterDType { $($kind),+ }

        impl RasterDType {
            pub fn name(self) -> &'static str {
                match self { $(Self::$kind => $name),+ }
            }

            pub(super) fn from_name(name: &str) -> Option<Self> {
                match name { $($name => Some(Self::$kind),)+ _ => None }
            }

            pub fn is_float(self) -> bool {
                matches!(self, Self::Float32 | Self::Float64)
            }

            pub fn nodata_fits(self, value: f64) -> bool {
                return_if!(value.is_nan() => self.is_float(), !value.is_finite() => false);
                let limits = match self {
                    $(Self::$kind => f64::from(<$sample>::MIN)..=f64::from(<$sample>::MAX),)+
                };
                (self.is_float() || value.fract() == 0.0) && limits.contains(&value)
            }

            pub(super) fn tiff_tags(self) -> (u16, u16) {
                match self { $(Self::$kind => ($bits, $format)),+ }
            }

            pub(super) fn from_tiff_tags(bits: u16, format: u16) -> Option<Self> {
                match (bits, format) { $(($bits, $format) => Some(Self::$kind),)+ _ => None }
            }
        }
    };
}

raster_sample_types!(raster_dtypes);

#[cfg_attr(
    feature = "extension-module",
    pyo3::pyclass(module = "forge3d._forge3d", name = "AffineTransform")
)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineTransform {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl AffineTransform {
    pub fn new(coefficients: [f64; 6]) -> GisResult<Self> {
        reject_if!(coefficients.iter().any(|value| !value.is_finite()) =>
            GisError::transform_message("transform coefficients must be finite"));
        let transform = Self {
            a: coefficients[0],
            b: coefficients[1],
            c: coefficients[2],
            d: coefficients[3],
            e: coefficients[4],
            f: coefficients[5],
        };
        let resolution = transform.resolution();
        reject_if!(resolution.0 <= 0.0 || resolution.1 <= 0.0 =>
            GisError::transform_message("transform must have positive pixel resolution"));
        Ok(transform)
    }

    pub fn tuple(self) -> (f64, f64, f64, f64, f64, f64) {
        (self.a, self.b, self.c, self.d, self.e, self.f)
    }

    pub fn resolution(self) -> (f64, f64) {
        (
            (self.a.mul_add(self.a, self.d * self.d)).sqrt(),
            (self.b.mul_add(self.b, self.e * self.e)).sqrt(),
        )
    }

    pub fn bounds(self, width: u32, height: u32) -> RasterBounds {
        let width = width as f64;
        let height = height as f64;
        let corners = [
            self.apply(0.0, 0.0),
            self.apply(width, 0.0),
            self.apply(0.0, height),
            self.apply(width, height),
        ];
        corners
            .into_iter()
            .map(RasterBounds::point)
            .fold(RasterBounds::EMPTY, RasterBounds::union)
    }

    pub fn is_rotated_or_sheared(self) -> bool {
        self.b != 0.0 || self.d != 0.0
    }

    pub(crate) fn apply(self, col: f64, row: f64) -> (f64, f64) {
        (
            self.a.mul_add(col, self.b.mul_add(row, self.c)),
            self.d.mul_add(col, self.e.mul_add(row, self.f)),
        )
    }
}

#[cfg(feature = "extension-module")]
#[pyo3::pymethods]
impl AffineTransform {
    #[new]
    fn py_new(a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) -> pyo3::PyResult<Self> {
        Self::new([a, b, c, d, e, f]).map_err(Into::into)
    }

    #[getter]
    fn coefficients(&self) -> (f64, f64, f64, f64, f64, f64) {
        self.tuple()
    }

    #[getter(resolution)]
    fn resolution_py(&self) -> (f64, f64) {
        self.resolution()
    }

    #[getter]
    fn rotated_or_sheared(&self) -> bool {
        self.is_rotated_or_sheared()
    }

    fn __repr__(&self) -> String {
        format!("AffineTransform{:?}", self.tuple())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterBounds {
    pub left: f64,
    pub bottom: f64,
    pub right: f64,
    pub top: f64,
}

impl RasterBounds {
    pub(super) const EMPTY: Self = Self {
        left: f64::INFINITY,
        bottom: f64::INFINITY,
        right: f64::NEG_INFINITY,
        top: f64::NEG_INFINITY,
    };

    pub(super) fn point((x, y): (f64, f64)) -> Self {
        Self {
            left: x,
            bottom: y,
            right: x,
            top: y,
        }
    }

    pub(super) fn union(self, other: Self) -> Self {
        Self {
            left: self.left.min(other.left),
            bottom: self.bottom.min(other.bottom),
            right: self.right.max(other.right),
            top: self.top.max(other.top),
        }
    }

    pub(super) fn include_point(bounds: &mut Option<Self>, x: f64, y: f64) {
        let point = Self::point((x, y));
        *bounds = Some(bounds.map_or(point, |current| current.union(point)));
    }

    pub fn tuple(self) -> (f64, f64, f64, f64) {
        (self.left, self.bottom, self.right, self.top)
    }
}

#[cfg_attr(
    feature = "extension-module",
    pyo3::pyclass(module = "forge3d._forge3d", name = "RasterInfo")
)]
#[derive(Debug, Clone)]
pub struct RasterInfo {
    pub path: String,
    pub driver: String,
    pub width: u32,
    pub height: u32,
    pub band_count: u16,
    pub dtype_per_band: Vec<String>,
    pub crs_wkt: Option<String>,
    pub crs_authority: Option<HashMap<String, String>>,
    pub transform: Option<(f64, f64, f64, f64, f64, f64)>,
    pub registration: PixelRegistration,
    pub bounds: Option<(f64, f64, f64, f64)>,
    pub resolution: Option<(f64, f64)>,
    pub nodata_per_band: Vec<Option<f64>>,
    pub block_size: Option<Vec<(u32, u32)>>,
    pub tiling: Option<String>,
    pub compression: Option<String>,
    pub is_georeferenced: bool,
    /// MENSURA M-03: vertical datum of the pixel values. Starts `"unspecified"`
    /// and is only set from an explicit caller declaration or a producer that
    /// knows its datum (e.g. Terrarium). NEVER inferred from a horizontal CRS.
    /// One of [`HEIGHT_SYSTEM_UNSPECIFIED`], [`HEIGHT_SYSTEM_ELLIPSOIDAL`],
    /// [`HEIGHT_SYSTEM_ORTHOMETRIC_EGM96`], [`HEIGHT_SYSTEM_CHART_DATUM`].
    pub height_system: String,
    pub warnings: Vec<RasterWarning>,
}

/// Physical meaning of a sample. RasterInfo always stores the corner affine.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PixelRegistration {
    /// GeoTIFF defines Area as its default when the key is absent.
    #[default]
    Area,
    Point,
}

impl PixelRegistration {
    #[cfg(feature = "extension-module")]
    pub(crate) fn from_py_dict(
        dict: &pyo3::Bound<'_, pyo3::types::PyDict>,
    ) -> pyo3::PyResult<Self> {
        use pyo3::{types::PyDictMethods, types::PyAnyMethods};

        match dict.get_item("registration")? {
            Some(value) => Ok(Self::parse(&value.extract::<String>()?)?),
            None => Ok(Self::Area),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Area => "area",
            Self::Point => "point",
        }
    }

    pub(crate) fn parse(value: &str) -> GisResult<Self> {
        match value {
            "area" => Ok(Self::Area),
            "point" => Ok(Self::Point),
            _ => Err(GisError::InvalidArgument(format!(
                "invalid raster registration {value:?}; expected 'area' or 'point'"
            ))),
        }
    }

    enum_properties! {
        [Area, Point];
        pub(crate) fn geokey(self) -> u16 = [1, 2];
        pub(crate) fn native_sample_offset(self) -> f64 = [0.0, 0.5];
    }

    /// Shift a native point affine to the corner lattice, or back on write.
    pub(crate) fn shift_origin(
        self,
        transform: AffineTransform,
        shift: f64,
    ) -> GisResult<AffineTransform> {
        let offset = shift * self.native_sample_offset();
        return_if!(offset == 0.0 => Ok(transform));
        let (x, y) = transform.apply(offset, offset);
        AffineTransform::new([
            transform.a, transform.b, x, transform.d, transform.e, y,
        ])
    }
}

/// Vertical datum is unknown; must be declared before entering an Earth-fixed
/// render path (ECEF / 3D Tiles).
pub const HEIGHT_SYSTEM_UNSPECIFIED: &str = "unspecified";
/// Height above the reference ellipsoid (what ECEF math requires).
pub const HEIGHT_SYSTEM_ELLIPSOIDAL: &str = "ellipsoidal";
/// Height above the EGM96 geoid (typical DEM encoding).
pub const HEIGHT_SYSTEM_ORTHOMETRIC_EGM96: &str = "orthometric_egm96";
/// Height above a nautical chart datum.
pub const HEIGHT_SYSTEM_CHART_DATUM: &str = "chart_datum";

/// True if `value` is a recognized height-system tag.
pub fn is_valid_height_system(value: &str) -> bool {
    matches!(
        value,
        HEIGHT_SYSTEM_UNSPECIFIED
            | HEIGHT_SYSTEM_ELLIPSOIDAL
            | HEIGHT_SYSTEM_ORTHOMETRIC_EGM96
            | HEIGHT_SYSTEM_CHART_DATUM
    )
}

impl RasterInfo {
    pub fn new(path: PathBuf, width: u32, height: u32, band_count: u16) -> Self {
        Self {
            path: path.to_string_lossy().to_string(),
            driver: "GTiff".to_string(),
            width,
            height,
            band_count,
            dtype_per_band: Vec::new(),
            crs_wkt: None,
            crs_authority: None,
            transform: None,
            registration: PixelRegistration::Area,
            bounds: None,
            resolution: None,
            nodata_per_band: vec![None; band_count as usize],
            block_size: None,
            tiling: None,
            compression: None,
            is_georeferenced: false,
            height_system: HEIGHT_SYSTEM_UNSPECIFIED.to_string(),
            warnings: Vec::new(),
        }
    }
}

#[cfg(feature = "extension-module")]
crate::gis::py_json::metadata_accessors! {
    RasterInfo
    fields {
        path: String => clone,
        driver: String => clone,
        width: u32,
        height: u32,
        band_count: u16,
        dtype_per_band: Vec<String> => clone,
        crs_wkt: Option<String> => clone,
        crs_authority: Option<HashMap<String, String>> => clone,
        transform: Option<(f64, f64, f64, f64, f64, f64)>,
        bounds: Option<(f64, f64, f64, f64)>,
        resolution: Option<(f64, f64)>,
        nodata_per_band: Vec<Option<f64>> => clone,
        block_size: Option<Vec<(u32, u32)>> => clone,
        tiling: Option<String> => clone,
        compression: Option<String> => clone,
        is_georeferenced: bool,
        registration: &'static str => name,
        height_system: String => clone,
    }
    methods {
        #[getter]
        fn warnings<'py>(&self, py: pyo3::Python<'py>) -> pyo3::PyResult<pyo3::PyObject> {
            super::py_json::warnings_to_py(py, &self.warnings)
        }

        fn as_dict<'py>(&self, py: pyo3::Python<'py>) -> pyo3::PyResult<pyo3::PyObject> {
            super::raster_info_to_py_dict(py, self)
        }

        fn __repr__(&self) -> String {
            format!(
                "RasterInfo(path={:?}, driver={:?}, width={}, height={}, band_count={})",
                self.path, self.driver, self.width, self.height, self.band_count
            )
        }
    }
}
