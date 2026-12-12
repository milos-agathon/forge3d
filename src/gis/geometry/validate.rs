use serde_json::{json, Value};

use crate::gis::{error::{GisError, GisResult}, types::{warnings_json, RasterWarning}};

use super::math::{ring_self_intersects, ring_signed_area_and_centroid};
use super::model::{
    empty_geometry_error, Geometry, GeometryParts, NormalizedInput, ValidationState,
    EMPTY_GEOMETRY, INVALID_GEOMETRY, UNSUPPORTED_GEOMETRY_TYPE,
};
use super::parse::{normalize_input, raw_geometry_type};

pub(super) fn validate_geometry_value(source: &Value) -> Value {
    let raw_type = raw_geometry_type(source);
    match normalize_input(source, true) {
        Ok(input) => {
            let mut warnings = Vec::new();
            let mut state = if input.geometries.is_empty() {
                ValidationState {
                    valid: false,
                    reason: Some(format!("{EMPTY_GEOMETRY}: geometry collection is empty")),
                }
            } else {
                ValidationState {
                    valid: true,
                    reason: None,
                }
            };
            for geometry in &input.geometries {
                let item_state = validate_parsed_geometry(geometry);
                exit_if!(!item_state.valid => state = item_state; break)
            }
            apply_if!(let Some(reason) = state.reason.as_deref() =>
                warnings.push(warning_for_reason(reason)));
            validation_result_value(
                state.valid,
                state.reason,
                input.input_geometry_type,
                warnings,
            )
        }
        Err(err) => {
            let reason = err.message();
            validation_result_value(
                false,
                Some(reason.clone()),
                raw_type,
                vec![warning_for_reason(&reason)],
            )
        }
    }
}

pub(super) fn validate_input_or_error(input: &NormalizedInput) -> GisResult<()> {
    reject_if!(input.geometries.is_empty() => empty_geometry_error());
    try_each!(geometry in &input.geometries => validate_geometry_or_error(geometry));
    Ok(())
}

pub(super) fn validate_geometry_or_error(geometry: &Geometry) -> GisResult<()> {
    let state = validate_parsed_geometry(geometry);
    result_if!(
        state.valid => (),
        GisError::InvalidGeometry(state.reason.unwrap_or_else(
            || format!("{INVALID_GEOMETRY}: invalid geometry"),
        )),
    )
}

fn validate_parsed_geometry(geometry: &Geometry) -> ValidationState {
    fn first_invalid(mut states: impl Iterator<Item = ValidationState>) -> ValidationState {
        states
            .find(|state| !state.valid)
            .unwrap_or_else(valid_state)
    }
    repeat_calls! { match geometry.parts(); using [function invalid_state; before (EMPTY_GEOMETRY)];
        GeometryParts::Empty => ("geometry is empty"),
        _ if geometry.is_empty() => (format!("{} is empty", geometry.geometry_type())),
        ; after {
            GeometryParts::Points(_) => valid_state(),
            GeometryParts::Lines(lines) => {
                let label = if matches!(geometry, Geometry::LineString(_)) {
                    "LineString"
                } else {
                    "MultiLineString member"
                };
                first_invalid(lines.iter().map(|line| validate_line(line, label)))
            }
            GeometryParts::Polygons(polygons) => {
                first_invalid(polygons.iter().map(|rings| validate_polygon(rings)))
            }
            GeometryParts::Collection(items) => {
                first_invalid(items.iter().map(validate_parsed_geometry))
            }
        }
    }
}

fn validate_line(points: &[super::model::Coord], label: &str) -> ValidationState {
    select_value! {
        points.is_empty() => invalid_state(EMPTY_GEOMETRY, format!("{label} is empty")),
        points.len() < 2 => invalid_state(
            INVALID_GEOMETRY,
            format!("{label} requires at least two positions"),
        );
        otherwise valid_state(),
    }
}

fn validate_polygon(rings: &[Vec<super::model::Coord>]) -> ValidationState {
    return_if!(rings.is_empty() => invalid_state(EMPTY_GEOMETRY, "Polygon is empty"));
    for (index, ring) in rings.iter().enumerate() {
        return_if! {
            ring.len() < 4 => invalid_state(
                INVALID_GEOMETRY,
                format!("Polygon ring {index} requires at least four positions"),
            ),
            ring.first() != ring.last() =>
                invalid_state(INVALID_GEOMETRY, format!("Polygon ring {index} is not closed")),
            ring_self_intersects(ring) => invalid_state(
                INVALID_GEOMETRY,
                format!("Polygon ring {index} has an obvious self-intersection"),
            ),
            ring_signed_area_and_centroid(ring).is_none() =>
                invalid_state(INVALID_GEOMETRY, format!("Polygon ring {index} has zero area")),
        }
    }
    valid_state()
}

fn valid_state() -> ValidationState {
    ValidationState {
        valid: true,
        reason: None,
    }
}

fn invalid_state(code: &str, message: impl Into<String>) -> ValidationState {
    ValidationState {
        valid: false,
        reason: Some(format!("{code}: {}", message.into())),
    }
}

fn warning_for_reason(reason: &str) -> RasterWarning {
    let code = select_value! {
        reason.contains(UNSUPPORTED_GEOMETRY_TYPE) => UNSUPPORTED_GEOMETRY_TYPE,
        reason.contains(EMPTY_GEOMETRY) => EMPTY_GEOMETRY;
        otherwise INVALID_GEOMETRY,
    };
    RasterWarning::new(code, reason.to_string(), Some("geometry"))
}

fn validation_result_value(
    valid: bool,
    reason: Option<String>,
    geometry_type: String,
    warnings: Vec<RasterWarning>,
) -> Value {
    json!({
        "valid": valid,
        "reason": reason,
        "geometry_type": geometry_type,
        "warnings": warnings_json(&warnings),
    })
}
