//! Viewport allocation and installation. Preparation never changes the live viewer.

use crate::core::{gpu_types::texture_2d_descriptor, error::{RenderError, RenderResult}};
use crate::core::resource_tracker::{tracked_create_texture, TrackedTexture};
use crate::core::{screen_space_effects::PreparedScreenSpaceTargets, taa::PreparedTaaTargets};
use crate::viewer::{init::sky_output_descriptor, Viewer};
use wgpu::{Device, TextureDescriptor, TextureFormat, TextureUsages, TextureView};

#[derive(Clone, Copy)]
pub(crate) enum TargetKind {
    Lit,
    GiBaseline,
    GiDiffuse,
    GiSpecular,
    GiOutput,
    GiDebug,
    Sky,
    Depth,
    FogOutput,
    FogHistory,
    FogOutputHalf,
    FogHistoryHalf,
}

impl TargetKind {
    pub(crate) fn descriptor(self, width: u32, height: u32) -> TextureDescriptor<'static> {
        use TargetKind::*;
        use TextureUsages as U;
        return_if!(matches!(self, Sky) => sky_output_descriptor(width, height));
        let (label, format, usage) = match self {
            Lit => (
                "viewer.lit.output",
                TextureFormat::Rgba8Unorm,
                U::STORAGE_BINDING | U::TEXTURE_BINDING,
            ),
            GiDebug => (
                "viewer.gi.debug",
                TextureFormat::Rgba16Float,
                U::STORAGE_BINDING | U::TEXTURE_BINDING,
            ),
            Depth => (
                "viewer.gbuf.z",
                TextureFormat::Depth32Float,
                U::RENDER_ATTACHMENT | U::TEXTURE_BINDING,
            ),
            FogHistory | FogHistoryHalf => (
                select_value!(matches!(self, FogHistory) =>
                    "viewer.fog.history"; otherwise "viewer.fog.history.half"),
                TextureFormat::Rgba16Float,
                U::TEXTURE_BINDING | U::COPY_DST,
            ),
            _ => {
                let label = match self {
                    GiBaseline => "viewer.gi.baseline.hdr",
                    GiDiffuse => "viewer.gi.baseline.diffuse.hdr",
                    GiSpecular => "viewer.gi.baseline.spec.hdr",
                    GiOutput => "viewer.gi.output.hdr",
                    FogOutput => "viewer.fog.output",
                    FogOutputHalf => "viewer.fog.output.half",
                    _ => unreachable!(),
                };
                (
                    label,
                    TextureFormat::Rgba16Float,
                    U::STORAGE_BINDING | U::TEXTURE_BINDING | U::COPY_SRC,
                )
            }
        };
        let (width, height) = select_value!(matches!(self, FogOutputHalf | FogHistoryHalf) =>
            ((width / 2).max(1), (height / 2).max(1)); otherwise (width, height));
        texture_2d_descriptor(label, width, height, format, usage)
    }

    pub(crate) fn create(self, device: &Device, width: u32, height: u32) -> RenderResult<Target> {
        Target::create(device, &self.descriptor(width, height))
    }
}

pub(crate) struct Target {
    pub(crate) texture: TrackedTexture,
    pub(crate) view: TextureView,
}

impl Target {
    fn create(device: &Device, descriptor: &TextureDescriptor<'_>) -> RenderResult<Self> {
        let texture = tracked_create_texture(device, descriptor)?;
        let view = texture.default_view();
        Ok(Self { texture, view })
    }
}

pub(crate) struct PreparedViewportTargets {
    width: u32,
    height: u32,
    lit: Target,
    gi_baseline: Target,
    gi_diffuse: Target,
    gi_specular: Target,
    gi_output: Target,
    gi_debug: Target,
    sky: Target,
    depth: Option<Target>,
    fog_output: Target,
    fog_history: Target,
    fog_output_half: Target,
    fog_history_half: Target,
    gi: Option<PreparedScreenSpaceTargets>,
    taa: Option<PreparedTaaTargets>,
}

impl PreparedViewportTargets {
    pub(crate) fn prepare(viewer: &Viewer, width: u32, height: u32) -> RenderResult<Self> {
        Self::prepare_with(viewer, width, height, Target::create)
    }

    fn prepare_with(
        viewer: &Viewer,
        width: u32,
        height: u32,
        mut allocate: impl FnMut(&Device, &TextureDescriptor<'_>) -> RenderResult<Target>,
    ) -> RenderResult<Self> {
        let device = &viewer.device;
        let limit = device.limits().max_texture_dimension_2d;
        reject_if!(width == 0 || height == 0 || width > limit || height > limit =>
            RenderError::Render(format!(
                "Invalid viewport size {width}x{height}; device maximum is {limit}"
            )));
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = (|| {
            let mut target = |kind: TargetKind| allocate(device, &kind.descriptor(width, height));
            Ok(Self {
                width,
                height,
                lit: target(TargetKind::Lit)?,
                gi_baseline: target(TargetKind::GiBaseline)?,
                gi_diffuse: target(TargetKind::GiDiffuse)?,
                gi_specular: target(TargetKind::GiSpecular)?,
                gi_output: target(TargetKind::GiOutput)?,
                gi_debug: target(TargetKind::GiDebug)?,
                sky: target(TargetKind::Sky)?,
                depth: viewer
                    .geometry.geom_pipeline
                    .as_ref()
                    .map(|_| target(TargetKind::Depth))
                    .transpose()?,
                fog_output: target(TargetKind::FogOutput)?,
                fog_history: target(TargetKind::FogHistory)?,
                fog_output_half: target(TargetKind::FogOutputHalf)?,
                fog_history_half: target(TargetKind::FogHistoryHalf)?,
                gi: viewer
                    .gi
                    .as_ref()
                    .map(|gi| gi.prepare_resize(device, width, height))
                    .transpose()?,
                taa: viewer
                    .taa_renderer
                    .as_ref()
                    .map(|taa| taa.prepare_resize(device, width, height))
                    .transpose()?,
            })
        })();
        let validation = pollster::block_on(device.pop_error_scope());
        let allocation = pollster::block_on(device.pop_error_scope());
        apply_if!(let Some(error) = validation.or(allocation) =>
            return Err(RenderError::Device(format!(
                "Viewport allocation {width}x{height} failed: {error}"
            ))));
        result
    }

    /// No allocation or fallible operation may occur after preparation succeeds.
    pub(crate) fn install(self, viewer: &mut Viewer) {
        viewer.lit.output = self.lit;
        viewer.gi_targets.gi_baseline = self.gi_baseline;
        viewer.gi_targets.gi_diffuse = self.gi_diffuse;
        viewer.gi_targets.gi_specular = self.gi_specular;
        viewer.gi_targets.gi_output = self.gi_output;
        viewer.gi_targets.gi_debug = self.gi_debug;
        viewer.sky_resources.sky = self.sky;
        viewer.fog_resources.fog_output = self.fog_output;
        viewer.fog_resources.fog_history = self.fog_history;
        viewer.fog_resources.fog_output_half = self.fog_output_half;
        viewer.fog_resources.fog_history_half = self.fog_history_half;
        (viewer.geometry.z_texture, viewer.geometry.z_view) = match self.depth {
            Some(target) => (Some(target.texture), Some(target.view)),
            None => (None, None),
        };
        apply_if!(let (Some(gi), Some(prepared)) = (viewer.gi.as_mut(), self.gi) =>
            gi.install_resize(prepared, &viewer.queue));
        apply_if!(let Some(pass) = viewer.gi_pass.as_mut() => pass.resize(self.width, self.height));
        apply_if!(let (Some(taa), Some(prepared)) = (viewer.taa_renderer.as_mut(), self.taa) =>
            taa.install_resize(prepared));
        viewer.lit_bind_group_cache.borrow_mut().take();
        viewer.comp_bind_group_cache.borrow_mut().clear();
        viewer.sky_bg0_cache.borrow_mut().take();
        viewer.sky_present_bg_cache.borrow_mut().take();
        viewer.fog_bg0_cache.borrow_mut().take();
        viewer.fog_bg2_cache.borrow_mut().take();
        viewer.fog_bg2_half_cache.borrow_mut().take();
        viewer.fog_upsample_bg_cache.borrow_mut().take();
        viewer.invalidate_viewport_histories(self.width, self.height);
        viewer.hud.set_resolution(self.width, self.height);
    }
}

impl Viewer {
    pub(crate) fn render_targets_match(&self, width: u32, height: u32) -> bool {
        (self.lit.output.texture.width(), self.lit.output.texture.height()) == (width, height)
    }
}

#[cfg(test)]
mod tests;
