use anyhow::{anyhow, Result};

use crate::core::atmosphere::{
    tracked_lut_upload_bytes, AtmosphereLutHandle, AtmosphereLuts, LutUpload,
    ACCUMULATED_SCATTERING_LUT_SEMANTICS,
};
use crate::core::resource_tracker::TrackedTexture;

pub(in crate::terrain::renderer) const AETHER_LUT_CACHE_CAPACITY: usize = 16;

pub(in crate::terrain::renderer) struct AtmosphereGpuLuts {
    pub(super) deterministic_sha256: [u8; 32],
    pub(super) dimensions: crate::core::atmosphere::LutDimensions,
    pub(super) transmittance_view: wgpu::TextureView,
    pub(super) scattering_view: wgpu::TextureView,
    pub(super) aerial_view: wgpu::TextureView,
    _transmittance_texture: TrackedTexture,
    _scattering_texture: TrackedTexture,
    _aerial_texture: TrackedTexture,
    byte_size: u64,
}

impl AtmosphereGpuLuts {
    pub(super) fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        handle: &AtmosphereLutHandle,
    ) -> Result<Self> {
        let luts = handle.luts();
        validate_luts(luts)?;

        let [transmittance, scattering, aerial] = luts.gpu_uploads();
        let upload = |label, lut| upload_lut(device, queue, label, lut);
        let (transmittance_texture, transmittance_view) =
            upload("terrain.aether.transmittance", transmittance)?;
        let (scattering_texture, scattering_view) =
            upload("terrain.aether.accumulated_scattering", scattering)?;
        let (aerial_texture, aerial_view) =
            upload("terrain.aether.aerial", aerial)?;
        let byte_size = luts.transmittance.byte_size()
            + luts.multiple_scattering.byte_size()
            + luts.aerial_perspective.byte_size();

        Ok(Self {
            deterministic_sha256: handle.deterministic_sha256(),
            dimensions: luts.metadata.dimensions,
            transmittance_view,
            scattering_view,
            aerial_view,
            _transmittance_texture: transmittance_texture,
            _scattering_texture: scattering_texture,
            _aerial_texture: aerial_texture,
            byte_size,
        })
    }

    pub(super) fn byte_size(&self) -> u64 {
        self.byte_size
    }

    pub(super) fn scattering_view(&self) -> wgpu::TextureView {
        self._scattering_texture
            .create_view(&wgpu::TextureViewDescriptor {
                label: Some("terrain.aether.accumulated_scattering.material-view"),
                dimension: Some(wgpu::TextureViewDimension::D3),
                ..Default::default()
            })
    }
}

fn validate_luts(luts: &AtmosphereLuts) -> Result<()> {
    reject_if! {
        luts.metadata.storage_format != "rgba16float" => anyhow!(
            "AETHER runtime requires rgba16float LUTs, got {}",
            luts.metadata.storage_format
        ),
        luts.metadata.scattering_lut_semantics != ACCUMULATED_SCATTERING_LUT_SEMANTICS => anyhow!(
            "AETHER runtime requires accumulated single+higher-order scattering, got {}",
            luts.metadata.scattering_lut_semantics
        ),
    }
    let [expected_transmittance, _, expected_scattering, expected_aerial] = luts
        .metadata
        .dimensions
        .expected_lut_shapes()
        .map_err(|_| anyhow!("AETHER scattering depth overflow"))?;
    reject_if!(for (name, actual, expected) in [
        (
            "transmittance",
            luts.transmittance.dimensions,
            expected_transmittance,
        ),
        (
            "accumulated_scattering",
            luts.multiple_scattering.dimensions,
            expected_scattering,
        ),
        (
            "aerial",
            luts.aerial_perspective.dimensions,
            expected_aerial,
        ),
    ]; actual != expected =>
            anyhow!("AETHER {name} LUT dimensions {actual:?} do not match metadata {expected:?}"));
    Ok(())
}

fn upload_lut(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &'static str,
    (data, dimension, view_dimension): LutUpload<'_>,
) -> Result<(TrackedTexture, wgpu::TextureView)> {
    let [width, height, depth] = data.dimensions;
    reject_if!(width == 0 || height == 0 || depth == 0 =>
        anyhow!("AETHER {label} LUT has an empty axis"));
    let expected = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|value| value.checked_mul(u64::from(depth)))
        .and_then(|value| value.checked_mul(8))
        .ok_or_else(|| anyhow!("AETHER {label} LUT byte size overflow"))?;
    let bytes = tracked_lut_upload_bytes(data, "terrain.aether.lut-upload-staging")?;
    reject_if!(bytes.as_slice().len() as u64 != expected =>
        anyhow!("AETHER {label} LUT payload has {} bytes, expected {expected}", bytes.as_slice().len()));

    Ok(bytes.upload(device, queue, label, data.dimensions, dimension, view_dimension)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_lut_metadata_matches_gpu_packing() {
        let handle = AtmosphereLutHandle::load_shipped(Default::default()).unwrap();
        let luts = handle.luts();
        validate_luts(luts).unwrap();
        assert_eq!(
            luts.multiple_scattering.dimensions[2],
            luts.metadata.dimensions.scattering_height * luts.metadata.dimensions.scattering_nu
        );
    }
}
