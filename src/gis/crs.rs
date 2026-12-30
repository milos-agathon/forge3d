use std::collections::HashMap;

use crate::geo::body::Body;
use crate::geo::projections::{
    epsg_projection_definition, ProjError, ProjResult, ProjectionDefinition,
};
use crate::gis::{affine::validate_bounds_tuple, error::{GisError, GisResult}};
use crate::gis::raster_write::CrsSpec;
use crate::gis::types::{RasterBounds, RasterInfo, RasterWarning, WARNING_MISSING_CRS};

const WEB_MERCATOR_MAX_LAT: f64 = 85.051_128_78;

#[derive(Debug, Clone)]
pub struct CrsInspection {
    pub source_kind: String,
    pub missing: bool,
    pub wkt: Option<String>,
    pub authority: Option<HashMap<String, String>>,
    pub axis_order: Option<String>,
    pub axis_order_policy: String,
    pub warnings: Vec<RasterWarning>,
}

pub(super) fn validate_wkt_structure(value: &str) -> GisResult<String> {
    let trimmed = value.trim();
    reject_if!(!looks_like_wkt(trimmed) =>
        GisError::crs_message("CRS WKT must start with a supported WKT CRS token"));
    let mut depth = 0i32;
    for ch in trimmed.chars() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                reject_if!(
                    depth < 0 => GisError::crs_message("CRS WKT has unbalanced brackets")
                );
            }
            _ => {}
        }
    }
    reject_if!(depth != 0 => GisError::crs_message("CRS WKT has unbalanced brackets"));
    Ok(trimmed.to_string())
}

pub(super) fn looks_like_wkt(value: &str) -> bool {
    let upper = value.trim_start().to_ascii_uppercase();
    ["GEOGCRS[", "PROJCRS[", "GEOGCS[", "PROJCS["]
        .iter()
        .any(|prefix| upper.starts_with(prefix))
}

pub fn inspect_info_crs(info: &RasterInfo, source_kind: &str) -> GisResult<CrsInspection> {
    let warnings = info
        .warnings
        .iter()
        .filter(|warning| warning.code == WARNING_MISSING_CRS)
        .cloned()
        .collect::<Vec<_>>();
    Ok(CrsInspection {
        source_kind: source_kind.to_string(),
        missing: info.crs_wkt.is_none() && info.crs_authority.is_none(),
        wkt: info.crs_wkt.clone(),
        authority: info.crs_authority.clone(),
        axis_order: info.crs_authority.as_ref().map(|_| "xy".to_string()),
        axis_order_policy: "traditional_gis_xy".to_string(),
        warnings,
    })
}

pub fn inspect_crs_spec(spec: &CrsSpec, source_kind: &str) -> CrsInspection {
    CrsInspection {
        source_kind: source_kind.to_string(),
        missing: false,
        wkt: spec.wkt.clone(),
        authority: authority_map(spec),
        axis_order: Some("xy".to_string()),
        axis_order_policy: "traditional_gis_xy".to_string(),
        warnings: Vec::new(),
    }
}

pub fn require_crs(info: &RasterInfo) -> GisResult<CrsSpec> {
    CrsSpec::from_raster_info(info)
        .ok_or_else(|| GisError::missing_crs("raster has no CRS metadata"))
}

pub fn crs_equal(left: &CrsSpec, right: &CrsSpec) -> bool {
    left.equivalent_to(right)
}

pub fn authority_map(spec: &CrsSpec) -> Option<HashMap<String, String>> {
    let (name, code) = spec.authority.as_ref()?;
    let mut authority = HashMap::new();
    authority.insert("name".to_string(), name.to_ascii_uppercase());
    authority.insert("code".to_string(), code.to_string());
    Some(authority)
}

pub fn epsg_code(spec: &CrsSpec) -> Option<u32> {
    if let Some((name, code)) = &spec.authority {
        return_if!(name.eq_ignore_ascii_case("EPSG") => code.parse().ok());
    }
    return_if! {
        spec
            .wkt
            .as_deref()
            .is_some_and(|wkt| wkt.to_ascii_uppercase().contains("WGS 84")) => Some(4326),
    }
    None
}

pub fn iau_code(spec: &CrsSpec) -> Option<u32> {
    let (name, code) = spec.authority.as_ref()?;
    name.eq_ignore_ascii_case("IAU")
        .then(|| code.parse().ok())
        .flatten()
}

fn iau_body(code: u32) -> GisResult<&'static crate::geo::body::Body> {
    if crate::geo::projections::iau_is_mars_ographic(code) {
        return Err(GisError::InvalidCrs(format!(
            "unsupported IAU:{code} Mars planetographic/ographic west-positive CRS; \
             SELENE supports planetocentric +East only"
        )));
    }
    crate::geo::projections::iau_body(code)
        .ok_or_else(|| GisError::InvalidCrs(format!("unsupported IAU code {code}")))
}

fn body_fixed_code(spec: &CrsSpec) -> Option<u32> {
    let (name, code) = spec.authority.as_ref()?;
    name.eq_ignore_ascii_case("FORGE3D")
        .then(|| code.parse().ok())
        .flatten()
}

fn body_fixed_body(code: u32) -> GisResult<&'static crate::geo::body::Body> {
    match code {
        301 => Ok(&crate::geo::body::MOON),
        499 => Ok(&crate::geo::body::MARS),
        _ => Err(GisError::crs_message(format_args!("unsupported FORGE3D body-fixed code {code}"))),
    }
}

fn explicit_planetocentric_projection(
    spec: &CrsSpec,
) -> Option<crate::geo::projections::ProjectionDefinition> {
    use crate::geo::projections::ProjectionDefinition as P;
    match spec.projection? {
        projection @ (P::PlanetocentricEquirectangular(_)
        | P::PlanetocentricPolarStereographicA(_)) => Some(projection),
        _ => None,
    }
}

fn iau_ellipsoid(body: &Body, code: u32) -> GisResult<crate::geo::projections::Ellipsoid> {
    crate::geo::projections::iau_ellipsoid(body, code)
        .ok_or_else(|| GisError::InvalidCrs(format!("unsupported IAU code {code}")))
}

fn validate_planetocentric_projection(
    code: u32,
    projection: crate::geo::projections::ProjectionDefinition,
) -> GisResult<&'static crate::geo::body::Body> {
    let body = iau_body(code)?;
    let expected = iau_ellipsoid(body, code)?;
    let actual = planetocentric_projection_ellipsoid(projection)?;
    reject_if!(!ellipsoids_equivalent(actual, expected) =>
        GisError::InvalidCrs(format!(
            "body mismatch: explicit projection ellipsoid does not match {} IAU:{code}",
            body.name
        )));
    Ok(body)
}

fn planetocentric_projection_ellipsoid(
    projection: crate::geo::projections::ProjectionDefinition,
) -> GisResult<crate::geo::projections::Ellipsoid> {
    use crate::geo::projections::ProjectionDefinition as P;
    match projection {
        P::PlanetocentricEquirectangular(projection) => Ok(projection.ellipsoid),
        P::PlanetocentricPolarStereographicA(projection) => Ok(projection.ellipsoid),
        _ => Err(GisError::crs_message("custom projection is not planetocentric")),
    }
}

fn planetocentric_projection_body(
    projection: crate::geo::projections::ProjectionDefinition,
) -> GisResult<&'static crate::geo::body::Body> {
    let ellipsoid = planetocentric_projection_ellipsoid(projection)?;
    let mars_sphere = crate::geo::projections::Ellipsoid {
        a: crate::geo::body::MARS.ellipsoid.a,
        f: 0.0,
    };
    select_value! {
        ellipsoids_equivalent(ellipsoid, crate::geo::body::MOON.ellipsoid) =>
            Ok(&crate::geo::body::MOON),
        ellipsoids_equivalent(ellipsoid, crate::geo::body::MARS.ellipsoid)
            || ellipsoids_equivalent(ellipsoid, mars_sphere) => Ok(&crate::geo::body::MARS);
        otherwise Err(GisError::InvalidCrs(
            "explicit planetocentric projection ellipsoid does not match a registered body"
                .to_string(),
        )),
    }
}

fn ellipsoids_equivalent(
    left: crate::geo::projections::Ellipsoid,
    right: crate::geo::projections::Ellipsoid,
) -> bool {
    (left.a - right.a).abs() <= left.a.abs().max(right.a.abs()) * 1e-12
        && (left.f - right.f).abs() <= 1e-12
}

/// Kind of an EPSG CRS for geographic-versus-planar dispatch. `CrsSpec`
/// parsing admits the whole EPSG 4000-4999 block plus the curated projection
/// table, and that block is NOT homogeneous: alongside geographic 2D CRSs it
/// contains projected members (4087/4088 World Equidistant Cylindrical, the
/// CGCS2000/Xian80 Gauss-Kruger zones, ...) and geocentric/3D members
/// (4978 WGS84 geocentric, 4936 ETRS89 geocentric, ...). Classification is
/// therefore an explicit curated table, never a numeric-range heuristic; a
/// code the table does not know is `Unclassified` and callers must raise a
/// stable error rather than guess.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EpsgCrsKind {
    /// EPSG:4326 â€” the one geographic CRS with geodesic/dateline support.
    GeographicWgs84,
    /// A known geographic (degree-axis) CRS other than EPSG:4326.
    Geographic,
    /// A known geocentric (3D Cartesian) CRS; meaningless for 2D geometry.
    Geocentric,
    /// A known projected CRS (planar, CRS units).
    Projected,
    /// Parseable but not in the curated classification table.
    Unclassified,
}

pub(crate) fn epsg_crs_kind(code: u32) -> EpsgCrsKind {
    match code {
        4326 => EpsgCrsKind::GeographicWgs84,
        // Projected members of the 4000-4999 parse block.
        4087 | 4088 => EpsgCrsKind::Projected,
        // Geocentric members of the parse block (WGS84 and ETRS89).
        4936 | 4978 => EpsgCrsKind::Geocentric,
        // Curated common geographic CRSs: RGF93, ED50, ETRS89, NAD27, NAD83,
        // OSGB36, GDA94, CGCS2000, JGD2000, NAD83(CSRS), SIRGAS2000,
        // NAD83(NSRS2007), ETRS89 3D, WGS84 3D.
        4171 | 4230 | 4258 | 4267 | 4269 | 4277 | 4283 | 4490 | 4612 | 4617 | 4674 | 4759
        | 4937 | 4979 => EpsgCrsKind::Geographic,
        code if crate::geo::projections::epsg_projection_definition(code).is_some() => {
            EpsgCrsKind::Projected
        }
        _ => EpsgCrsKind::Unclassified,
    }
}

/// Authority metadata is intentionally restricted to supported, identified EPSG codes.
pub(crate) fn native_crs_metadata(
    spec: &CrsSpec,
) -> GisResult<(&'static str, &'static str, Option<f64>)> {
    let code = spec.authority.as_ref().and_then(|(name, code)| {
        name.eq_ignore_ascii_case("EPSG")
            .then(|| code.parse::<u32>().ok())
            .flatten()
    });
    match code {
        Some(4326 | 4979) => Ok(("geographic", "yx", None)),
        Some(4978) => Ok(("geocentric", "xyz", Some(1.0))),
        Some(code) if crate::geo::projections::epsg_projection_definition(code).is_some() => {
            Ok(("projected", "xy", Some(1.0)))
        }
        _ => Err(GisError::BackendUnavailable(
            "Unknown CRS authority axis order and unit".to_string(),
        )),
    }
}

pub fn canonical_label(spec: &CrsSpec) -> GisResult<String> {
    apply_if! {
        let Some(projection) = spec.projection => return Ok(format!("forge3d:{projection:?}")),
        let Some((name, code)) = &spec.authority =>
            return Ok(format!("{}:{code}", name.to_ascii_uppercase())),
        let Some(wkt) = &spec.wkt => return Ok(wkt.clone()),
    }
    Err(GisError::missing_crs("CRS definition is empty"))
}

pub fn transform_bounds(
    bounds: RasterBounds,
    src: &CrsSpec,
    dst: &CrsSpec,
) -> GisResult<RasterBounds> {
    // densify = 1 samples exactly the four corners (legacy behaviour).
    transform_bounds_densified(bounds, src, dst, 1)
}

/// Transform bounds by densifying each edge into `densify` segments before
/// reprojecting â€” required for correctness under any projection with curved
/// parallels/meridians, where the extremum of an edge lies between corners.
pub fn transform_bounds_densified(
    bounds: RasterBounds,
    src: &CrsSpec,
    dst: &CrsSpec,
    densify: u32,
) -> GisResult<RasterBounds> {
    return_if!(crs_equal(src, dst) => Ok(bounds));
    reject_if!(
        densify == 0 => GisError::invalid_argument("transform_bounds densify must be at least 1")
    );
    let n = densify as usize;
    let mut extent = RasterBounds::EMPTY;
    let mut fold = |x: f64, y: f64| -> GisResult<()> {
        extent = extent.union(RasterBounds::point(transform_point(x, y, src, dst)?));
        Ok(())
    };
    for i in 0..=n {
        let t = i as f64 / n as f64;
        let x = bounds.left + t * (bounds.right - bounds.left);
        let y = bounds.bottom + t * (bounds.top - bounds.bottom);
        fold(x, bounds.bottom)?;
        fold(x, bounds.top)?;
        fold(bounds.left, y)?;
        fold(bounds.right, y)?;
    }
    validate_bounds_tuple(extent.tuple(), false)
}

/// Check whether a CRS pair is dispatchable by the built-in engine without
/// evaluating any coordinate.
fn unsupported_transform<T>(src: &CrsSpec, dst: &CrsSpec) -> GisResult<T> {
    Err(GisError::BackendUnavailable(format!(
        "BackendUnavailable: CRS transform {} to {} requires an unavailable PROJ backend",
        canonical_label(src)?,
        canonical_label(dst)?
    )))
}

fn common_iau_body(
    src: &CrsSpec,
    source: u32,
    dst: &CrsSpec,
    target: u32,
) -> GisResult<&'static Body> {
    let source_body = iau_body(source)?;
    let target_body = iau_body(target)?;
    reject_if!(source_body != target_body =>
        GisError::InvalidCrs(format!(
            "body mismatch: {} CRS {} cannot transform to {} CRS {}",
            source_body.name,
            canonical_label(src)?,
            target_body.name,
            canonical_label(dst)?
        )));
    Ok(source_body)
}

/// Compare two resolved registry bodies, retaining the caller's CRS terminology.
fn matching_bodies(
    (source, source_kind): (&'static Body, &str),
    (target, target_kind): (&'static Body, &str),
) -> GisResult<&'static Body> {
    result_if!(
        source == target => source,
        GisError::InvalidCrs(format!(
            "body mismatch: {}{source_kind} cannot transform to {}{target_kind}",
            source.name, target.name
        )),
    )
}

pub fn transform_pair_supported(src: &CrsSpec, dst: &CrsSpec) -> GisResult<()> {
    let (src_iau, dst_iau) = (iau_code(src), iau_code(dst));
    let (src_fixed, dst_fixed) = (body_fixed_code(src), body_fixed_code(dst));
    try_each!(code in [src_iau, dst_iau].into_iter().flatten() => iau_body(code));
    try_each!(code in [src_fixed, dst_fixed].into_iter().flatten() => body_fixed_body(code));
    return_if!(crs_equal(src, dst) => Ok(()));
    let (src_planetocentric, dst_planetocentric) = (
        explicit_planetocentric_projection(src),
        explicit_planetocentric_projection(dst),
    );
    apply_if!(let Some((code, projection)) = dst_iau
        .zip(src_planetocentric)
        .or(src_iau.zip(dst_planetocentric)) =>
        return validate_planetocentric_projection(code, projection).map(|_| ()));
    let projection_and_fixed = match (src_planetocentric, dst_fixed, src_fixed, dst_planetocentric)
    {
        (Some(projection), Some(fixed), None, None)
        | (None, None, Some(fixed), Some(projection)) => Some((projection, fixed)),
        _ => None,
    };
    apply_if!(let Some((projection, fixed)) = projection_and_fixed =>
        return matching_bodies(
            (planetocentric_projection_body(projection)?, " projection"),
            (body_fixed_body(fixed)?, " body-fixed CRS"),
        )
        .map(|_| ()));
    if src_planetocentric.is_some() || dst_planetocentric.is_some() {
        apply_if!(let (Some(source), Some(target)) = (src_planetocentric, dst_planetocentric) =>
            return matching_bodies(
                (planetocentric_projection_body(source)?, " projection"),
                (planetocentric_projection_body(target)?, " projection"),
            )
            .map(|_| ()));
        return Err(GisError::crs_message(
            "planetocentric custom projections cannot be mixed with Earth or untyped custom CRSs",
        ));
    }
    if src.projection.is_some() || dst.projection.is_some() {
        if src_iau.is_some() || dst_iau.is_some() || src_fixed.is_some() || dst_fixed.is_some() {
            return Err(GisError::crs_message(
                "planetary IAU/body-fixed CRSs cannot be mixed with custom Earth projections",
            ));
        }
        return Ok(());
    }
    match (src_iau, src_fixed, dst_iau, dst_fixed) {
        (Some(iau), None, None, Some(fixed)) | (None, Some(fixed), Some(iau), None) => {
            return matching_bodies(
                (iau_body(iau)?, " planetary CRS"),
                (body_fixed_body(fixed)?, " body-fixed CRS"),
            )
            .map(|_| ());
        }
        (None, Some(source), None, Some(target)) => {
            return Err(GisError::InvalidCrs(format!(
                "body mismatch: {} body-fixed CRS cannot transform to {} body-fixed CRS",
                body_fixed_body(source)?.name,
                body_fixed_body(target)?.name
            )));
        }
        _ => {}
    }
    match (src_iau, dst_iau) {
        (Some(source), Some(target)) => {
            return common_iau_body(src, source, dst, target).map(|_| ())
        }
        (Some(code), None) | (None, Some(code)) => {
            let body = iau_body(code)?;
            return Err(GisError::InvalidCrs(format!(
                "body mismatch: {} planetary CRS cannot transform to an Earth EPSG CRS",
                body.name
            )));
        }
        (None, None) => {}
    }
    let is_geocentric_pair = matches!(
        (epsg_code(src), epsg_code(dst)),
        (Some(4326 | 4979), Some(4978)) | (Some(4978), Some(4326 | 4979))
    );
    return_if!(is_geocentric_pair => Ok(()));
    let ok = |code: u32| code == 4326 || epsg_projection_definition(code).is_some();
    match (epsg_code(src), epsg_code(dst)) {
        (Some(s), Some(d)) if ok(s) && ok(d) => Ok(()),
        _ => unsupported_transform(src, dst),
    }
}

/// Stable diagnostic code for a reported EPSG datum operation.
pub const WARNING_DATUM_OPERATION: &str = "datum_null_transformation";

/// The datum operations the built-in engine applies for `src → dst`, in
/// order. Transforms pivot through WGS 84, so a non-WGS 84 source contributes
/// its operation forward and a non-WGS 84 destination contributes its
/// operation in reverse; a pair sharing one datum needs none. Explicit Earth
/// `CrsSpec.projection` definitions consume WGS 84 geodetic coordinates by
/// contract. Supported same-body planetary pairs have no EPSG datum steps.
/// Unsupported pairs raise the same error as the transform itself.
pub fn datum_steps(
    src: &CrsSpec,
    dst: &CrsSpec,
) -> GisResult<Vec<crate::geo::projections::DatumStep>> {
    use crate::geo::projections::{epsg_geodetic_datum, DatumStep, GeodeticDatum};

    transform_pair_supported(src, dst)?;
    return_if!(crs_equal(src, dst) => Ok(Vec::new()));
    let is_planetary = |spec: &CrsSpec| {
        iau_code(spec).is_some()
            || body_fixed_code(spec).is_some()
            || explicit_planetocentric_projection(spec).is_some()
    };
    // A supported planetary pair has already passed the body and convention
    // checks above. EPSG datum operations describe Earth datum changes and do
    // not apply to same-body IAU/body-fixed/planetocentric transforms.
    return_if!(is_planetary(src) || is_planetary(dst) => Ok(Vec::new()));
    let datum = |spec: &CrsSpec| -> GisResult<GeodeticDatum> {
        return_if!(spec.projection.is_some() => Ok(GeodeticDatum::Wgs84));
        epsg_code(spec)
            .and_then(epsg_geodetic_datum)
            .ok_or_else(|| {
                GisError::BackendUnavailable(format!(
                    "BackendUnavailable: CRS {} has no built-in datum definition",
                    canonical_label(spec).unwrap_or_else(|_| "<unknown>".to_string())
                ))
            })
    };
    let (src_datum, dst_datum) = (datum(src)?, datum(dst)?);
    return_if!(src_datum == dst_datum => Ok(Vec::new()));
    let forward = src_datum.operation_to_wgs84().map(|operation| DatumStep {
        operation,
        reverse: false,
    });
    let reverse = dst_datum.operation_to_wgs84().map(|operation| DatumStep {
        operation,
        reverse: true,
    });
    Ok(forward.into_iter().chain(reverse).collect())
}

/// One structured diagnostic per applied datum operation, so reprojection
/// results never hide a datum assumption.
pub fn datum_step_warnings(src: &CrsSpec, dst: &CrsSpec) -> GisResult<Vec<RasterWarning>> {
    Ok(datum_steps(src, dst)?
        .iter()
        .map(|step| {
            RasterWarning::new(
                WARNING_DATUM_OPERATION,
                format!(
                    "{} -> {} via EPSG:{} ({}; null geocentric translation, published \
                     accuracy {} m{})",
                    step.source_datum().name(),
                    step.target_datum().name(),
                    step.operation.epsg_code,
                    step.operation.name,
                    step.operation.accuracy_m,
                    if step.reverse {
                        ", applied in reverse"
                    } else {
                        ""
                    },
                ),
                Some("crs"),
            )
        })
        .collect())
}

/// A planar endpoint resolves to either a projection or geographic longitude/latitude.
enum PlanarCrs {
    Projected(ProjectionDefinition),
    Geographic,
}

impl PlanarCrs {
    fn iau(body: &Body, code: u32) -> Option<Self> {
        crate::geo::projections::iau_projection(body, code)
            .map(Self::Projected)
            .or_else(|| {
                crate::geo::projections::iau_geographic(body, code).then_some(Self::Geographic)
            })
    }

    fn from_spec(spec: &CrsSpec) -> Option<Self> {
        let code = epsg_code(spec);
        spec.projection
            .or_else(|| code.and_then(epsg_projection_definition))
            .map(Self::Projected)
            .or_else(|| (code == Some(4326)).then_some(Self::Geographic))
    }

    fn inverse(&self, x: f64, y: f64) -> ProjResult<(f64, f64)> {
        match self {
            Self::Projected(projection) => projection.inverse(x, y),
            Self::Geographic => Ok((x, y)),
        }
    }

    fn forward(&self, lon: f64, lat: f64) -> ProjResult<(f64, f64)> {
        match self {
            Self::Projected(projection) => projection.forward(lon, lat),
            Self::Geographic => Ok((lon, lat)),
        }
    }
}

/// Transform geographic/projected 3D coordinates to/from body-fixed Cartesian
/// coordinates for WGS84 Earth or a registered planetocentric IAU body. The
/// WGS84 path uses typed ellipsoidal height for EPSG method 9602. Planar-only
/// calls remain on [`transform_point`].
pub fn transform_point3(
    x: f64,
    y: f64,
    z: f64,
    src: &CrsSpec,
    dst: &CrsSpec,
) -> GisResult<(f64, f64, f64)> {
    use crate::geo::projections::geocentric::{
        ecef_to_planetocentric, planetocentric_to_ecef, wgs84_ecef_to_geodetic,
        wgs84_geodetic_to_ecef,
    };
    use crate::geo::units::{Ellipsoidal, Height};
    use glam::DVec3;

    reject_if!(!x.is_finite() || !y.is_finite() || !z.is_finite() =>
        GisError::TransformFailed("coordinate values must be finite".to_string()));
    return_if!(crs_equal(src, dst) => Ok((x, y, z)));
    let map_err = |error: ProjError| GisError::TransformFailed(error.to_string());
    for (surface, fixed, to_fixed) in [(src, dst, true), (dst, src, false)] {
        let_or!(Some(fixed_code) = body_fixed_code(fixed) => continue);
        // Resolve errors in input-to-output order, including for a malformed pair.
        let check_body = |body: GisResult<&'static Body>, kind, fixed_kind| {
            let fixed = body_fixed_body(fixed_code);
            select_value! {
                to_fixed => matching_bodies((body?, kind), (fixed?, fixed_kind));
                otherwise matching_bodies((fixed?, fixed_kind), (body?, kind)),
            }
        };
        let (planar, ellipsoid) = if let Some(p) = explicit_planetocentric_projection(surface) {
            check_body(
                planetocentric_projection_body(p),
                " projection",
                " body-fixed CRS",
            )?;
            (
                PlanarCrs::Projected(p),
                planetocentric_projection_ellipsoid(p)?,
            )
        } else if let Some(code) = iau_code(surface) {
            let body = check_body(iau_body(code), "", "")?;
            let planar = PlanarCrs::iau(body, code)
                .ok_or_else(|| GisError::InvalidCrs(format!("unsupported IAU code {code}")))?;
            (planar, iau_ellipsoid(body, code)?)
        } else {
            continue;
        };
        if to_fixed {
            let (lon, lat) = planar.inverse(x, y).map_err(map_err)?;
            let point = planetocentric_to_ecef(&ellipsoid, lon, lat, z).map_err(map_err)?;
            return Ok((point.x, point.y, point.z));
        }
        let (lon, lat, height) =
            ecef_to_planetocentric(&ellipsoid, DVec3::new(x, y, z)).map_err(map_err)?;
        let (out_x, out_y) = planar.forward(lon, lat).map_err(map_err)?;
        return Ok((out_x, out_y, height));
    }
    match (epsg_code(src), epsg_code(dst)) {
        (Some(4326 | 4979), Some(4978)) => {
            // EPSG:4979's third axis is ellipsoidal height; EPSG:4326 input
            // carries the same ellipsoidal-height convention for `z`.
            let point =
                wgs84_geodetic_to_ecef(x, y, Height::<Ellipsoidal>::new(z)).map_err(map_err)?;
            Ok((point.x, point.y, point.z))
        }
        (Some(4978), Some(4326 | 4979)) => wgs84_ecef_to_geodetic(DVec3::new(x, y, z))
            .map(|(lon, lat, h)| (lon, lat, h.metres()))
            .map_err(map_err),
        _ => Err(GisError::BackendUnavailable(format!(
            "BackendUnavailable: CRS transform {} to {} has no built-in 3D path",
            canonical_label(src)?,
            canonical_label(dst)?
        ))),
    }
}

/// Dispatch a coordinate through the built-in pure-Rust projection engine
/// (src/geo/projections) via the authoritative `epsg_projection_definition`
/// table (4326 geographic, plus 3857, WGS84 UTM zones, 3395, 2154, 5070, 5041,
/// and 5042), or an explicit `CrsSpec.projection`. Anything else is an explicit
/// `BackendUnavailable` â€” the engine never silently passes coordinates through.
pub fn transform_point(x: f64, y: f64, src: &CrsSpec, dst: &CrsSpec) -> GisResult<(f64, f64)> {
    finite_xy(x, y)?;
    transform_pair_supported(src, dst)?;
    return_if!(crs_equal(src, dst) => Ok((x, y)));
    project_xy(x, y, &planar_endpoints(src, dst)?, src, dst)
}

fn finite_xy(x: f64, y: f64) -> GisResult<()> {
    reject_if!(!x.is_finite() || !y.is_finite() =>
        GisError::TransformFailed("coordinate values must be finite".to_string()));
    Ok(())
}

fn planar_endpoints(
    src: &CrsSpec,
    dst: &CrsSpec,
) -> GisResult<(Option<PlanarCrs>, Option<PlanarCrs>)> {
    let endpoints = match (
        iau_code(src),
        iau_code(dst),
        explicit_planetocentric_projection(src),
        explicit_planetocentric_projection(dst),
    ) {
        (Some(s), Some(t), _, _) => {
            let body = common_iau_body(src, s, dst, t)?;
            (PlanarCrs::iau(body, s), PlanarCrs::iau(body, t))
        }
        (_, Some(t), Some(projection), _) => {
            let body = validate_planetocentric_projection(t, projection)?;
            (
                Some(PlanarCrs::Projected(projection)),
                PlanarCrs::iau(body, t),
            )
        }
        (Some(s), _, _, Some(projection)) => {
            let body = validate_planetocentric_projection(s, projection)?;
            (
                PlanarCrs::iau(body, s),
                Some(PlanarCrs::Projected(projection)),
            )
        }
        (Some(_), _, _, _) | (_, Some(_), _, _) => {
            reject_if!(body_fixed_code(src).is_some() || body_fixed_code(dst).is_some() =>
                GisError::BackendUnavailable(
                    "planetary geographic/body-fixed conversion requires transform_point3"
                        .to_string(),
                ));
            return Err(GisError::crs_message(
                "body mismatch: planetary IAU and Earth EPSG CRSs cannot be mixed",
            ));
        }
        _ => (PlanarCrs::from_spec(src), PlanarCrs::from_spec(dst)),
    };
    Ok(endpoints)
}

fn project_xy(
    x: f64,
    y: f64,
    (source, target): &(Option<PlanarCrs>, Option<PlanarCrs>),
    src: &CrsSpec,
    dst: &CrsSpec,
) -> GisResult<(f64, f64)> {
    let map_err = |err| match err {
        ProjError::Domain(msg) => GisError::InvalidBounds(msg),
        other => GisError::TransformFailed(other.to_string()),
    };
    let_or!(Some(source) = source => return unsupported_transform(src, dst));
    let (lon, lat) = source.inverse(x, y).map_err(map_err)?;
    let_or!(Some(target) = target => return unsupported_transform(src, dst));
    target.forward(lon, lat).map_err(map_err)
}

pub fn web_mercator_bounds(bounds: RasterBounds, src: &CrsSpec) -> GisResult<RasterBounds> {
    let src_epsg = epsg_code(src);
    validate_bounds_tuple(bounds.tuple(), src_epsg == Some(4326))?;
    if src_epsg == Some(4326) {
        reject_if!(bounds.left > bounds.right =>
            GisError::InvalidBounds(
                "antimeridian_bounds_unsupported: split antimeridian bounds before transforming"
                    .to_string(),
            ));
        reject_if!(bounds.bottom < -WEB_MERCATOR_MAX_LAT || bounds.top > WEB_MERCATOR_MAX_LAT =>
            GisError::InvalidBounds(format!(
                "invalid_latitude_range: Web Mercator supports latitudes within +/-{WEB_MERCATOR_MAX_LAT}"
            )));
    }
    let dst = CrsSpec::from_string("EPSG:3857".to_string())?;
    transform_bounds(bounds, src, &dst)
}

pub fn parse_crs_string(value: String) -> GisResult<CrsSpec> {
    apply_if!(let Some(code) = parse_epsg_code(&value) =>
        return CrsSpec::from_string(format!("EPSG:{code}")));
    CrsSpec::from_string(value)
}

fn parse_epsg_code(crs: &str) -> Option<u32> {
    let trimmed = crs.trim();
    let (authority, code) = trimmed.split_once(':')?;
    select_value!(authority.eq_ignore_ascii_case("EPSG") =>
        code.parse::<u32>().ok(); otherwise None)
}

#[cfg(feature = "extension-module")]
use pyo3::{prelude::*, types::PyAny};

#[cfg_attr(
    feature = "extension-module",
    pyo3::pyclass(module = "forge3d._forge3d", name = "CrsTransform")
)]
#[derive(Debug, Clone)]
pub struct CrsTransform {
    pub src: CrsSpec,
    pub dst: CrsSpec,
    pub axis_order_policy: String,
}

impl CrsTransform {
    pub fn new(src: CrsSpec, dst: CrsSpec, always_xy: bool) -> GisResult<Self> {
        // Check dispatchability once so unsupported pairs fail at creation,
        // not first use. (A numeric probe point would false-negative on
        // domain limits, e.g. UTM-south coordinates outside Web Mercator's
        // latitude range.)
        transform_pair_supported(&src, &dst)?;
        apply_if!(all !always_xy; native_crs_metadata(&src)?, native_crs_metadata(&dst)?);
        Ok(Self {
            src,
            dst,
            axis_order_policy: if always_xy { "always_xy" } else { "native" }.to_string(),
        })
    }
    fn swap_axes(&self, spec: &CrsSpec) -> GisResult<bool> {
        Ok(self.axis_order_policy == "native" && native_crs_metadata(spec)?.1 == "yx")
    }

    fn ordered_xy(&self, spec: &CrsSpec, x: f64, y: f64) -> GisResult<(f64, f64)> {
        select_value!(self.swap_axes(spec)? => Ok((y, x)); otherwise Ok((x, y)))
    }

    pub(crate) fn apply_point(&self, x: f64, y: f64) -> GisResult<(f64, f64)> {
        let (x, y) = self.ordered_xy(&self.src, x, y)?;
        let (x, y) = transform_point(x, y, &self.src, &self.dst)?;
        self.ordered_xy(&self.dst, x, y)
    }

    pub(crate) fn apply_point3(&self, x: f64, y: f64, z: f64) -> GisResult<(f64, f64, f64)> {
        let (x, y) = self.ordered_xy(&self.src, x, y)?;
        let (x, y, z) = transform_point3(x, y, z, &self.src, &self.dst)?;
        let (x, y) = self.ordered_xy(&self.dst, x, y)?;
        Ok((x, y, z))
    }

    pub(crate) fn apply_bounds(
        &self,
        bounds: (f64, f64, f64, f64),
    ) -> GisResult<(f64, f64, f64, f64)> {
        validate_bounds_tuple(bounds, false)?;
        let (left, bottom) = self.ordered_xy(&self.src, bounds.0, bounds.1)?;
        let (right, top) = self.ordered_xy(&self.src, bounds.2, bounds.3)?;
        let out = transform_bounds(
            validate_bounds_tuple((left, bottom, right, top), false)?,
            &self.src,
            &self.dst,
        )?;
        let (left, bottom) = self.ordered_xy(&self.dst, out.left, out.bottom)?;
        let (right, top) = self.ordered_xy(&self.dst, out.right, out.top)?;
        Ok((left, bottom, right, top))
    }
}

#[cfg(feature = "extension-module")]
#[pyo3::pymethods]
impl CrsTransform {
    #[staticmethod]
    #[pyo3(signature = (src_crs, dst_crs, *, always_xy = true))]
    fn from_crs(
        src_crs: &Bound<'_, PyAny>,
        dst_crs: &Bound<'_, PyAny>,
        always_xy: bool,
    ) -> PyResult<Self> {
        Self::new(
            crate::gis::extract_required_crs(Some(src_crs))?,
            crate::gis::extract_required_crs(Some(dst_crs))?,
            always_xy,
        )
        .map_err(Into::into)
    }

    #[getter]
    fn src_crs(&self) -> PyResult<String> {
        canonical_label(&self.src).map_err(Into::into)
    }

    #[getter]
    fn dst_crs(&self) -> PyResult<String> {
        canonical_label(&self.dst).map_err(Into::into)
    }

    #[getter]
    fn src_authority(&self) -> Option<HashMap<String, String>> {
        authority_map(&self.src)
    }

    #[getter]
    fn dst_authority(&self) -> Option<HashMap<String, String>> {
        authority_map(&self.dst)
    }

    #[getter]
    fn axis_order_policy(&self) -> String {
        self.axis_order_policy.clone()
    }

    /// EPSG datum operations this transform applies, in order (empty when
    /// both CRSs share a datum).
    #[getter]
    fn datum_operations(&self, py: Python<'_>) -> PyResult<PyObject> {
        let list = pyo3::types::PyList::empty_bound(py);
        for step in datum_steps(&self.src, &self.dst)? {
            let entry = pyo3::types::PyDict::new_bound(py);
            set_dict_fields!(entry, step.operation; epsg_code, name, method, method_epsg_code);
            entry.set_item("source_datum", step.source_datum().name())?;
            entry.set_item("target_datum", step.target_datum().name())?;
            entry.set_item("reverse", step.reverse)?;
            entry.set_item("translation_m", step.operation.translation_m.to_vec())?;
            entry.set_item("accuracy_m", step.operation.accuracy_m)?;
            list.append(entry)?;
        }
        Ok(list.into_py(py))
    }

    fn transform_point(&self, x: f64, y: f64) -> PyResult<(f64, f64)> {
        self.apply_point(x, y).map_err(Into::into)
    }

    /// Transform a private, contiguous copy made by crs.transform_coords.
    fn _transform_xy_inplace(&self, coords: &Bound<'_, numpy::PyArray2<f64>>) -> PyResult<()> {
        use numpy::{PyArrayMethods, PyUntypedArrayMethods};
        use pyo3::exceptions::PyValueError;

        if coords.shape()[1] != 2 || !coords.is_contiguous() || !coords.data().is_aligned() {
            return Err(PyValueError::new_err(
                "expected an aligned, contiguous (N, 2) array",
            ));
        }
        let mut output = coords
            .try_readwrite()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut points = output.as_array_mut();
        if points.nrows() == 0 {
            return Ok(());
        }
        // Construction validated the pair. Keep the scalar error order even
        // for a 3D-only pair with a non-finite first coordinate.
        finite_xy(points[[0, 0]], points[[0, 1]])?;
        let swap_in = usize::from(self.swap_axes(&self.src)?);
        let swap_out = usize::from(self.swap_axes(&self.dst)?);
        let endpoints = if crs_equal(&self.src, &self.dst) {
            None
        } else {
            Some(planar_endpoints(&self.src, &self.dst)?)
        };
        for mut row in points.rows_mut() {
            let (x, y) = (row[swap_in], row[1 - swap_in]);
            finite_xy(x, y)?;
            let (x, y) = match &endpoints {
                Some(pair) => project_xy(x, y, pair, &self.src, &self.dst)?,
                None => (x, y),
            };
            row[swap_out] = x;
            row[1 - swap_out] = y;
        }
        Ok(())
    }

    fn transform_point3(&self, x: f64, y: f64, z: f64) -> PyResult<(f64, f64, f64)> {
        self.apply_point3(x, y, z).map_err(Into::into)
    }

    fn transform_bounds(&self, bounds: (f64, f64, f64, f64)) -> PyResult<(f64, f64, f64, f64)> {
        self.apply_bounds(bounds).map_err(Into::into)
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "CrsTransform(src_crs={:?}, dst_crs={:?}, axis_order_policy={:?})",
            canonical_label(&self.src)?,
            canonical_label(&self.dst)?,
            self.axis_order_policy
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(code: &str) -> CrsSpec {
        CrsSpec::from_string(code.to_string()).expect("valid CRS code")
    }

    /// Forward WGS84 lon/lat into `code`, inverse back, return recovered lon/lat.
    fn round_trip(code: &str, lon: f64, lat: f64) -> (f64, f64) {
        let wgs84 = spec("EPSG:4326");
        let proj = spec(code);
        let (e, n) = transform_point(lon, lat, &wgs84, &proj).expect("forward");
        transform_point(e, n, &proj, &wgs84).expect("inverse")
    }

    #[test]
    fn authority_axis_order_points_bounds_and_inverse() {
        for always_xy in [true, false] {
            let forward =
                CrsTransform::new(spec("EPSG:4326"), spec("EPSG:3857"), always_xy).unwrap();
            let inverse =
                CrsTransform::new(spec("EPSG:3857"), spec("EPSG:4326"), always_xy).unwrap();
            let input = if always_xy { (10., 2.) } else { (2., 10.) };
            let xy = forward.apply_point(input.0, input.1).unwrap();
            let expected =
                transform_point(10., 2., &spec("EPSG:4326"), &spec("EPSG:3857")).unwrap();
            assert_eq!(xy, expected);
            let back = inverse.apply_point(xy.0, xy.1).unwrap();
            assert!((back.0 - input.0).abs() < 1e-9 && (back.1 - input.1).abs() < 1e-9);
            let bounds = if always_xy {
                (10., 1., 20., 2.)
            } else {
                (1., 10., 2., 20.)
            };
            let out = forward.apply_bounds(bounds).unwrap();
            let min = transform_point(10., 1., &spec("EPSG:4326"), &spec("EPSG:3857")).unwrap();
            let max = transform_point(20., 2., &spec("EPSG:4326"), &spec("EPSG:3857")).unwrap();
            assert_eq!(out, (min.0, min.1, max.0, max.1));
            let back = inverse.apply_bounds(out).unwrap();
            for (a, b) in [back.0, back.1, back.2, back.3]
                .into_iter()
                .zip([bounds.0, bounds.1, bounds.2, bounds.3])
            {
                assert!((a - b).abs() < 1e-9);
            }
            let to_ecef =
                CrsTransform::new(spec("EPSG:4979"), spec("EPSG:4978"), always_xy).unwrap();
            let from_ecef =
                CrsTransform::new(spec("EPSG:4978"), spec("EPSG:4979"), always_xy).unwrap();
            let xyz = to_ecef.apply_point3(input.0, input.1, 123.).unwrap();
            let expected =
                transform_point3(10., 2., 123., &spec("EPSG:4979"), &spec("EPSG:4978")).unwrap();
            assert_eq!(xyz, expected);
            let back = from_ecef.apply_point3(xyz.0, xyz.1, xyz.2).unwrap();
            assert!(
                (back.0 - input.0).abs() < 1e-9
                    && (back.1 - input.1).abs() < 1e-9
                    && (back.2 - 123.).abs() < 1e-6
            );
        }
        assert!(CrsTransform::new(spec("EPSG:4269"), spec("EPSG:4269"), false).is_err());
        assert!(CrsTransform::new(spec("EPSG:4269"), spec("EPSG:4269"), true).is_ok());
    }

    #[test]
    fn every_curated_projection_is_reachable_by_epsg_code_and_round_trips() {
        // (code, interior lon, interior lat)
        let cases = [
            ("EPSG:3857", 12.5, 41.9),   // Web Mercator (Rome)
            ("EPSG:32633", 15.0, 45.0),  // UTM 33N
            ("EPSG:32733", 15.0, -30.0), // UTM 33S (southern false northing)
            ("EPSG:3395", 10.0, 45.0),   // World Mercator (variant A)
            ("EPSG:2154", 2.5, 47.0),    // Lambert-93 (LCC 2SP, France)
            ("EPSG:5070", -96.0, 38.0),  // Conus Albers (AEA)
            ("EPSG:5041", 30.0, 85.0),   // UPS North (Polar Stereographic A)
            ("EPSG:5042", 30.0, -85.0),  // UPS South (Polar Stereographic A)
        ];
        for (code, lon, lat) in cases {
            let (rlon, rlat) = round_trip(code, lon, lat);
            let residual = (rlon - lon).abs().max((rlat - lat).abs());
            assert!(
                residual < 1e-9,
                "{code} round-trip residual {residual:.3e} deg exceeds 1e-9"
            );
        }
    }

    #[test]
    fn datum_steps_name_every_non_wgs84_pivot_operation() {
        let codes = |src: &str, dst: &str| -> Vec<(u32, bool)> {
            datum_steps(&spec(src), &spec(dst))
                .expect("supported pair")
                .iter()
                .map(|step| (step.operation.epsg_code, step.reverse))
                .collect()
        };
        assert_eq!(codes("EPSG:4326", "EPSG:2154"), vec![(1671, true)]);
        assert_eq!(codes("EPSG:2154", "EPSG:4326"), vec![(1671, false)]);
        assert_eq!(
            codes("EPSG:5070", "EPSG:2154"),
            vec![(1188, false), (1671, true)]
        );
        assert_eq!(codes("EPSG:32633", "EPSG:3857"), Vec::<(u32, bool)>::new());
        assert_eq!(codes("EPSG:2154", "EPSG:2154"), Vec::<(u32, bool)>::new());
        assert_eq!(codes("EPSG:4979", "EPSG:4978"), Vec::<(u32, bool)>::new());
        assert!(matches!(
            datum_steps(&spec("EPSG:4326"), &spec("EPSG:4269")),
            Err(GisError::BackendUnavailable(_))
        ));
        let warnings = datum_step_warnings(&spec("EPSG:5070"), &spec("EPSG:4326")).unwrap();
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].code, WARNING_DATUM_OPERATION);
        assert!(warnings[0]
            .message
            .contains("NAD83 -> WGS 84 via EPSG:1188"));
        assert!(warnings[0].message.contains("accuracy 4 m"));
    }

    #[test]
    fn reported_null_datum_operation_leaves_coordinates_unchanged() {
        use crate::geo::projections::epsg_projection_definition;
        let lambert93 = epsg_projection_definition(2154).unwrap();
        let (lon, lat) = (2.5, 47.0);
        let direct = lambert93.forward(lon, lat).unwrap();
        let routed = transform_point(lon, lat, &spec("EPSG:4326"), &spec("EPSG:2154")).unwrap();
        assert_eq!(direct, routed);
    }

    #[test]
    fn unsupported_epsg_pair_raises_rather_than_passing_through() {
        // EPSG:4269 (NAD83 geographic) parses (4000-4999) but has no built-in
        // path to a projected CRS: it must raise, never pass coordinates through.
        let src = spec("EPSG:4326");
        let dst = spec("EPSG:4269");
        assert!(matches!(
            transform_point(1.0, 2.0, &src, &dst),
            Err(GisError::BackendUnavailable(_))
        ));
    }

    #[test]
    fn identity_transform_returns_input() {
        let s = spec("EPSG:3857");
        assert_eq!(
            transform_point(100.0, 200.0, &s, &s).unwrap(),
            (100.0, 200.0)
        );
    }

    #[test]
    fn internal_body_fixed_tags_parse_only_for_known_bodies() {
        let moon_fixed = spec("FORGE3D:301");
        transform_pair_supported(&moon_fixed, &moon_fixed).unwrap();
        assert_eq!(canonical_label(&moon_fixed).unwrap(), "FORGE3D:301");
        assert!(CrsSpec::from_string("FORGE3D:999".to_string()).is_err());
    }

    #[test]
    fn raster_metadata_cannot_bypass_iau_convention_validation() {
        let ographic = CrsSpec {
            authority: Some(("IAU".to_string(), "49901".to_string())),
            wkt: None,
            projection: None,
        };
        assert!(transform_pair_supported(&ographic, &ographic)
            .unwrap_err()
            .to_string()
            .contains("planetocentric +East"));
    }

    #[test]
    fn planetary_crs_cannot_construct_with_custom_earth_projection() {
        let moon = spec("IAU:30100");
        let custom =
            CrsSpec::from_projection(crate::geo::projections::ProjectionDefinition::WebMercator);
        assert!(transform_pair_supported(&moon, &custom).is_err());
        let fixed = spec("FORGE3D:301");
        assert!(transform_pair_supported(&fixed, &custom).is_err());
    }

    #[test]
    fn explicit_planetocentric_projections_reject_untyped_and_mismatched_bodies() {
        use crate::geo::projections::{eqc::Equirectangular, Ellipsoid, ProjectionDefinition};
        let projection = |ellipsoid| {
            CrsSpec::from_projection(ProjectionDefinition::PlanetocentricEquirectangular(
                Equirectangular {
                    ellipsoid,
                    lat0_deg: 0.0,
                    lon0_deg: 0.0,
                    lat_ts_deg: 0.0,
                    false_easting: 0.0,
                    false_northing: 0.0,
                },
            ))
        };
        let mars = projection(crate::geo::body::MARS.ellipsoid);
        let moon = projection(crate::geo::body::MOON.ellipsoid);
        assert!(transform_pair_supported(&mars, &spec("EPSG:4326")).is_err());
        assert!(transform_pair_supported(&mars, &moon).is_err());

        let bogus_mars = projection(Ellipsoid {
            a: crate::geo::body::MARS.ellipsoid.a,
            f: 0.5,
        });
        assert!(transform_pair_supported(&bogus_mars, &spec("FORGE3D:499")).is_err());
    }

    #[test]
    fn explicit_planetocentric_projection_routes_through_matching_iau_body() {
        let mars = spec("IAU:49902");
        let explicit = CrsSpec::from_projection(
            crate::geo::projections::ProjectionDefinition::PlanetocentricEquirectangular(
                crate::geo::projections::eqc::Equirectangular {
                    ellipsoid: crate::geo::body::MARS.ellipsoid,
                    lat0_deg: 0.0,
                    lon0_deg: 0.0,
                    lat_ts_deg: 0.0,
                    false_easting: 0.0,
                    false_northing: 0.0,
                },
            ),
        );
        transform_pair_supported(&mars, &explicit).unwrap();
        let projected = transform_point(10.0, 20.0, &mars, &explicit).unwrap();
        assert!((projected.0 - 592_746.975_233_062_2).abs() < 1e-6);
        assert!((projected.1 - 1_198_439.570_168_155_2).abs() < 1e-6);
        let recovered = transform_point(projected.0, projected.1, &explicit, &mars).unwrap();
        assert!((recovered.0 - 10.0).abs() < 1e-12);
        assert!((recovered.1 - 20.0).abs() < 1e-12);

        let fixed = spec("FORGE3D:499");
        transform_pair_supported(&explicit, &fixed).unwrap();
        let xyz = transform_point3(projected.0, projected.1, 1_234.5, &explicit, &fixed).unwrap();
        let recovered = transform_point3(xyz.0, xyz.1, xyz.2, &fixed, &explicit).unwrap();
        assert!((recovered.0 - projected.0).abs() < 1e-6);
        assert!((recovered.1 - projected.1).abs() < 1e-6);
        assert!((recovered.2 - 1_234.5).abs() < 1e-6);
    }

    #[test]
    fn spherical_iau_projection_definition_is_accepted_as_explicit_planetocentric() {
        let moon = spec("IAU:30100");
        let projection =
            crate::geo::projections::iau_projection(&crate::geo::body::MOON, 30110).unwrap();
        let explicit = CrsSpec::from_projection(projection);
        transform_pair_supported(&moon, &explicit).unwrap();
        let projected = transform_point(10.0, 20.0, &moon, &explicit).unwrap();
        let recovered = transform_point(projected.0, projected.1, &explicit, &moon).unwrap();
        assert!((recovered.0 - 10.0).abs() < 1e-12);
        assert!((recovered.1 - 20.0).abs() < 1e-12);

        let fixed = spec("FORGE3D:301");
        transform_pair_supported(&explicit, &fixed).unwrap();
        let xyz = transform_point3(projected.0, projected.1, 100.0, &explicit, &fixed).unwrap();
        let recovered = transform_point3(xyz.0, xyz.1, xyz.2, &fixed, &explicit).unwrap();
        assert!((recovered.0 - projected.0).abs() < 1e-6);
        assert!((recovered.1 - projected.1).abs() < 1e-6);
        assert!((recovered.2 - 100.0).abs() < 1e-6);
    }

    #[test]
    fn projection_domain_edges_are_handled() {
        let wgs84 = spec("EPSG:4326");
        // North pole -> UPS North (Polar Stereographic A) maps to the false
        // origin (2e6, 2e6), and inverts back to lat = 90.
        let ups_n = spec("EPSG:5041");
        let (e, n) = transform_point(0.0, 90.0, &wgs84, &ups_n).expect("pole forward");
        assert!((e - 2_000_000.0).abs() < 1e-3, "pole easting {e}");
        assert!((n - 2_000_000.0).abs() < 1e-3, "pole northing {n}");
        let (_lon, lat) = transform_point(e, n, &ups_n, &wgs84).expect("pole inverse");
        assert!((lat - 90.0).abs() < 1e-9, "recovered pole lat {lat}");

        // UTM 33N central meridian (lon 15) at the equator sits at the false
        // easting with zero northing.
        let utm33n = spec("EPSG:32633");
        let (e, n) = transform_point(15.0, 0.0, &wgs84, &utm33n).expect("cm forward");
        assert!(
            (e - 500_000.0).abs() < 1e-3 && n.abs() < 1e-3,
            "cm ({e},{n})"
        );

        // Southern UTM carries the 10,000,000 m false northing.
        let utm33s = spec("EPSG:32733");
        let (_e, n) = transform_point(15.0, -0.001, &wgs84, &utm33s).expect("south forward");
        assert!(n > 9_999_000.0, "southern false northing {n}");

        // Non-finite input is rejected, never projected.
        assert!(transform_point(f64::INFINITY, 0.0, &wgs84, &utm33n).is_err());
        assert!(transform_point(0.0, f64::NAN, &wgs84, &utm33n).is_err());
        let web_mercator = spec("EPSG:3857");
        assert!(transform_point(f64::NAN, 2.0, &wgs84, &web_mercator).is_err());

        // An out-of-zone longitude (30 deg from the central meridian) still
        // yields a finite, distorted result rather than NaN or a panic.
        let (e, n) = transform_point(45.0, 10.0, &wgs84, &utm33n).expect("out-of-zone");
        assert!(e.is_finite() && n.is_finite(), "out-of-zone ({e},{n})");
    }

    #[test]
    fn projection_roundtrip_residual_per_method_is_far_under_1mm() {
        // MENSURA M-02 evidence: forward then inverse over an interior grid for
        // every curated method, reporting the worst closure residual PER METHOD
        // in millimetres. This is self-consistency, not external G7-2
        // conformance (the kernels' own worked-example unit tests assert that,
        // bounded by the published reference precision); it proves each method
        // is internally consistent orders of magnitude below 1 mm.
        const DEG_TO_M: f64 = 111_320.0; // nominal metres/degree
                                         // (code, centre lon, centre lat, lon span, lat span)
        let cases: &[(&str, f64, f64, f64, f64)] = &[
            ("EPSG:3857", 0.0, 0.0, 300.0, 140.0),
            ("EPSG:32633", 15.0, 0.0, 6.0, 160.0),
            ("EPSG:3395", 0.0, 0.0, 300.0, 140.0),
            ("EPSG:2154", 3.0, 46.5, 10.0, 8.0),
            ("EPSG:5070", -96.0, 38.0, 50.0, 20.0),
            ("EPSG:5041", 0.0, 85.0, 300.0, 8.0),
            ("EPSG:5042", 0.0, -85.0, 300.0, 8.0),
        ];
        let wgs84 = spec("EPSG:4326");
        for (code, lon0, lat0, dlon, dlat) in cases {
            let proj = spec(code);
            let mut worst_mm = 0.0f64;
            for i in 0..=6 {
                for j in 0..=6 {
                    let lon = lon0 - dlon / 2.0 + dlon * i as f64 / 6.0;
                    let lat = lat0 - dlat / 2.0 + dlat * j as f64 / 6.0;
                    if lat.abs() > 89.5 {
                        continue;
                    }
                    let (e, n) = transform_point(lon, lat, &wgs84, &proj).unwrap_or_else(|error| {
                        panic!("{code} forward transform at ({lon}, {lat}): {error}")
                    });
                    let (rlon, rlat) = transform_point(e, n, &proj, &wgs84).unwrap_or_else(|error| {
                        panic!("{code} inverse transform at ({e}, {n}): {error}")
                    });
                    let dlon = (rlon - lon).abs();
                    let dlat = (rlat - lat).abs();
                    assert!(dlon.is_finite() && dlat.is_finite(), "{code} at ({lon}, {lat})");
                    worst_mm = worst_mm.max(dlon.max(dlat) * DEG_TO_M * 1000.0);
                }
            }
            println!("{code}: worst round-trip residual {worst_mm:.6e} mm");
            assert!(
                worst_mm < 1.0,
                "{code} round-trip residual {worst_mm} mm exceeds 1 mm"
            );
        }
    }
}
