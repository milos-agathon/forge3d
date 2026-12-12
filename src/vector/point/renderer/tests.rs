use super::*;

#[test]
fn test_pack_simple_points() {
    let Some(device) = crate::core::gpu::create_device_for_test() else {
        return;
    };
    let renderer = PointRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb).unwrap();

    super::super::test_cases::pack_simple_points(|points| renderer.pack_points(points));
}

#[test]
fn test_reject_invalid_point_size() {
    let Some(device) = crate::core::gpu::create_device_for_test() else {
        return;
    };
    let renderer = PointRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb).unwrap();

    super::super::test_cases::reject_invalid_point_size(|points| renderer.pack_points(points));
}

#[test]
fn test_reject_non_finite_coordinates() {
    let Some(device) = crate::core::gpu::create_device_for_test() else {
        return;
    };
    let renderer = PointRenderer::new(&device, wgpu::TextureFormat::Rgba8UnormSrgb).unwrap();

    super::super::test_cases::reject_non_finite_coordinates(|points| renderer.pack_points(points));
}

#[test]
fn test_point_clustering() {
    super::super::test_cases::point_clustering(cluster_points);
}

#[test]
fn test_no_clustering_when_all_far_apart() {
    super::super::test_cases::no_clustering_when_all_far_apart(cluster_points);
}
