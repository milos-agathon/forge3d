use crate::core::error::RenderError;
use crate::vector::{api::PointDef, data::{validate_point_instances, PointInstance}};
#[cfg(test)]
use glam::Vec2;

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

/// Calculate point clustering for high-density datasets (H20)
#[cfg(test)]
fn cluster_points(points: &[Vec2], cluster_radius: f32) -> Vec<(Vec2, u32)> {
    if points.is_empty() {
        return Vec::new();
    }

    let mut clusters = Vec::new();
    let mut used = vec![false; points.len()];

    for (i, &point) in points.iter().enumerate() {
        if used[i] {
            continue;
        }

        let mut cluster_center = point;
        let mut cluster_count = 1;
        used[i] = true;

        // Find nearby points to cluster
        for (j, &other_point) in points.iter().enumerate().skip(i + 1) {
            if used[j] {
                continue;
            }

            let distance = (other_point - point).length();
            if distance <= cluster_radius {
                cluster_center = (cluster_center * cluster_count as f32 + other_point)
                    / (cluster_count + 1) as f32;
                cluster_count += 1;
                used[j] = true;
            }
        }

        clusters.push((cluster_center, cluster_count));
    }

    clusters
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

    #[test]
    fn test_point_clustering() {
        super::super::test_cases::point_clustering(cluster_points);
    }

    #[test]
    fn test_no_clustering_when_all_far_apart() {
        super::super::test_cases::no_clustering_when_all_far_apart(cluster_points);
    }
}
