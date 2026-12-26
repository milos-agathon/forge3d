use super::frame::light_type_name;
use super::types::MAX_LIGHTS;

#[test]
fn test_max_lights_constant() {
    assert_eq!(MAX_LIGHTS, 16);
}

#[test]
fn test_r2_sequence_deterministic() {
    // Verify R2 sequence is deterministic
    let seed1a = super::r2::r2_sample(42);
    let seed1b = super::r2::r2_sample(42);
    assert_eq!(seed1a, seed1b);

    // Different indices produce different seeds
    let seed2 = super::r2::r2_sample(43);
    assert_ne!(seed1a, seed2);
}

#[test]
fn test_r2_sequence_range() {
    // Verify R2 samples stay in [0, 1] range
    for i in 0..100 {
        let sample = super::r2::r2_sample(i);
        assert!(
            sample[0] >= 0.0 && sample[0] <= 1.0,
            "R2 x sample {} out of range: {}",
            i,
            sample[0]
        );
        assert!(
            sample[1] >= 0.0 && sample[1] <= 1.0,
            "R2 y sample {} out of range: {}",
            i,
            sample[1]
        );
    }
}

#[test]
fn r2_samples_are_distinct_for_consecutive_indices() {
    let seeds: Vec<_> = (0..10).map(super::r2::r2_sample).collect();

    // Verify all 10 seeds are unique
    for i in 0..seeds.len() {
        for j in (i + 1)..seeds.len() {
            assert_ne!(
                seeds[i], seeds[j],
                "Seeds at frames {} and {} should differ",
                i, j
            );
        }
    }
}

#[test]
fn test_light_type_names() {
    // Test all light type names (u32 values)
    assert_eq!(light_type_name(0), "Directional");
    assert_eq!(light_type_name(1), "Point");
    assert_eq!(light_type_name(2), "Spot");
    assert_eq!(light_type_name(3), "Environment");
    assert_eq!(light_type_name(4), "AreaRect");
    assert_eq!(light_type_name(5), "AreaDisk");
    assert_eq!(light_type_name(6), "AreaSphere");
}
