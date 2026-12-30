use super::*;

#[test]
fn test_point_clustering() {
    super::super::test_cases::point_clustering(cluster_points);
}

#[test]
fn test_no_clustering_when_all_far_apart() {
    super::super::test_cases::no_clustering_when_all_far_apart(cluster_points);
}
