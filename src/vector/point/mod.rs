//! H11,H20: Instanced point rendering with texture atlas support
//! GPU-based point sprite rendering with anti-aliasing

mod instance;
pub mod renderer;
pub mod types;

pub use renderer::*;
pub use types::*;

#[cfg(test)]
mod test_cases {
    use crate::core::error::RenderError;
    use crate::vector::api::{PointDef, VectorStyle};
    use crate::vector::data::PointInstance;
    use glam::Vec2;

    pub(super) fn pack_simple_points(
        pack_points: impl FnOnce(&[PointDef]) -> Result<Vec<PointInstance>, RenderError>,
    ) {
        let points = vec![
            PointDef {
                position: Vec2::new(0.0, 0.0),
                style: VectorStyle {
                    point_size: 4.0,
                    fill_color: [1.0, 0.0, 0.0, 1.0],
                    ..Default::default()
                },
            },
            PointDef {
                position: Vec2::new(1.0, 1.0),
                style: VectorStyle {
                    point_size: 6.0,
                    fill_color: [0.0, 1.0, 0.0, 1.0],
                    ..Default::default()
                },
            },
        ];

        let instances = pack_points(&points).unwrap();

        assert_eq!(instances.len(), 2);
        assert_eq!(instances[0].size, 4.0);
        assert_eq!(instances[0].color, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(instances[1].size, 6.0);
        assert_eq!(instances[1].color, [0.0, 1.0, 0.0, 1.0]);
    }

    pub(super) fn reject_invalid_point_size(
        pack_points: impl FnOnce(&[PointDef]) -> Result<Vec<PointInstance>, RenderError>,
    ) {
        let invalid_point = PointDef {
            position: Vec2::new(0.0, 0.0),
            style: VectorStyle {
                point_size: -1.0, // Invalid negative size
                ..Default::default()
            },
        };

        let result = pack_points(&[invalid_point]);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("positive and finite"));
    }

    pub(super) fn reject_non_finite_coordinates(
        pack_points: impl FnOnce(&[PointDef]) -> Result<Vec<PointInstance>, RenderError>,
    ) {
        let invalid_point = PointDef {
            position: Vec2::new(f32::NAN, 0.0),
            style: VectorStyle::default(),
        };

        let result = pack_points(&[invalid_point]);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("non-finite coordinates"));
    }

    pub(super) fn point_clustering(cluster_points: impl FnOnce(&[Vec2], f32) -> Vec<(Vec2, u32)>) {
        let points = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(0.1, 0.1), // Close to first point
            Vec2::new(5.0, 5.0), // Far away
            Vec2::new(5.1, 5.1), // Close to third point
        ];

        let clusters = cluster_points(&points, 1.0);

        // Should create 2 clusters
        assert_eq!(clusters.len(), 2);

        // First cluster should have 2 points
        assert_eq!(clusters[0].1, 2);
        // Second cluster should have 2 points
        assert_eq!(clusters[1].1, 2);
    }

    pub(super) fn no_clustering_when_all_far_apart(
        cluster_points: impl FnOnce(&[Vec2], f32) -> Vec<(Vec2, u32)>,
    ) {
        let points = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(20.0, 20.0),
        ];

        let clusters = cluster_points(&points, 1.0);

        // Should create 3 clusters (no clustering)
        assert_eq!(clusters.len(), 3);
        assert!(clusters.iter().all(|(_, count)| *count == 1));
    }
}
