use super::hdr::{check_hdr_budget, validate_config};
use super::*;

#[test]
fn test_hdr_format_bytes_per_pixel() {
    assert_eq!(HdrFormat::Rgba16Float.bytes_per_pixel(), 8);
    assert_eq!(HdrFormat::Rgba32Float.bytes_per_pixel(), 16);
}

#[test]
fn test_hdr_budget_boundaries_and_existing_overuse() {
    let mut metrics = crate::core::memory_tracker::ResourceRegistry::new().get_metrics();
    metrics.total_bytes = metrics.limit_bytes - 4;
    assert!(check_hdr_budget(4, &metrics).is_ok());
    assert!(check_hdr_budget(5, &metrics).is_err());
    metrics.total_bytes = metrics.limit_bytes + 1;
    assert!(check_hdr_budget(1, &metrics).is_err());
    metrics.total_bytes = u64::MAX;
    assert!(check_hdr_budget(1, &metrics).is_err());
}

#[test]
fn test_validate_config() {
    let mut config = HdrTextureConfig::default();

    config.width = 512;
    config.height = 512;
    assert!(validate_config(&config).is_ok());

    config.width = 0;
    assert!(validate_config(&config).is_err());

    config.width = 512;
    config.height = 0;
    assert!(validate_config(&config).is_err());

    config.width = 20000;
    config.height = 20000;
    assert!(validate_config(&config).is_err());
}
