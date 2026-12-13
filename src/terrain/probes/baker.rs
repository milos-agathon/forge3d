use crate::terrain::probes::types::{ProbeError, ProbeIrradianceSet, ProbePlacement};

/// Abstract probe baker backend.
pub trait ProbeBaker {
    fn bake(&self, placement: &ProbePlacement) -> Result<ProbeIrradianceSet, ProbeError>;
}

/// Reconstruct probe height when finite corners cover at least half the footprint.
pub(super) fn reconstruct_height(
    heights: &[f32],
    width: u32,
    [x0, x1]: [u32; 2],
    [y0, y1]: [u32; 2],
    [tx, ty]: [f32; 2],
) -> Option<f32> {
    let sample = |x, y| {
        let value = heights[(y * width + x) as usize];
        value.is_finite().then_some(value)
    };
    let samples = [
        ((1.0 - tx) * (1.0 - ty), sample(x0, y0)),
        (tx * (1.0 - ty), sample(x1, y0)),
        ((1.0 - tx) * ty, sample(x0, y1)),
        (tx * ty, sample(x1, y1)),
    ];
    let mut sum = 0.0;
    let mut weight = 0.0;
    for (wgt, height) in samples {
        apply_if!(all let Some(value) = height; sum += value * wgt, weight += wgt);
    }
    (weight >= 0.5).then(|| sum / weight)
}
