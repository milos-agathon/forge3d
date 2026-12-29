use crate::core::error::RenderError;
use crate::vector::{api::PointDef, data::{validate_point_instances, PointInstance}};

/// Convert point definitions to point instances
pub(super) fn pack_points(points: &[PointDef]) -> Result<Vec<PointInstance>, RenderError> {
    let mut instances = Vec::with_capacity(points.len());

    for point in points {
        // Validate point data
        reject_if!(!point.position.x.is_finite() || !point.position.y.is_finite() =>
            RenderError::Upload(format!(
                "Point has non-finite coordinates: ({}, {})",
                point.position.x, point.position.y
            )));

        reject_if!(point.style.point_size <= 0.0 || !point.style.point_size.is_finite() =>
            RenderError::Upload(format!(
                "Point size must be positive and finite, got {}",
                point.style.point_size
            )));

        instances.push(PointInstance {
            position: [point.position.x, point.position.y],
            size: point.style.point_size,
            color: point.style.fill_color,
            rotation: 0.0,         // Default rotation (H21)
            uv_offset: [0.0, 0.0], // Default UV offset (H21)
            _pad: 0.0,
        });
    }

    // Validate packed instances
    let validation_result = validate_point_instances(&instances);
    reject_if!(!validation_result.is_valid =>
        RenderError::Upload(
            validation_result
                .error_message
                .unwrap_or_else(|| "Point instance validation failed".to_string()),
        ));

    Ok(instances)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pack_simple_points() {
        super::super::test_cases::pack_simple_points(pack_points);
    }

    #[test]
    fn test_reject_invalid_point_size() {
        super::super::test_cases::reject_invalid_point_size(pack_points);
    }

    #[test]
    fn test_reject_non_finite_coordinates() {
        super::super::test_cases::reject_non_finite_coordinates(pack_points);
    }
}
