use std::{collections::HashMap, sync::Arc};

use super::{categorical::CategoricalOverlay, OverlayLayerGpu};
use crate::core::resource_tracker::TrackedTexture;
use crate::gis::types::RasterInfo;

pub struct OverlayStack {
    pub(super) device: Arc<wgpu::Device>,
    pub(super) queue: Arc<wgpu::Queue>,
    pub(super) layers: Vec<OverlayLayerGpu>,
    categorical: Option<CategoricalLayer>,
    categorical_fallback_view: Option<wgpu::TextureView>,
    _categorical_fallback_texture: Option<TrackedTexture>,
    registered_grids: HashMap<u32, RasterInfo>,
    pub(super) next_id: u32,
    pub(super) composite_texture: Option<TrackedTexture>,
    pub(super) composite_view: Option<wgpu::TextureView>,
    pub(super) composite_dimensions: (u32, u32),
    pub(super) linear_light: bool,
    pub(super) dirty: bool,
    pub(super) sampler: wgpu::Sampler,
}

#[derive(Clone)]
struct CategoricalLayer {
    id: u32,
    data: Arc<CategoricalOverlay>,
    opacity: f32,
    visible: bool,
    z_order: i32,
}

pub(in crate::viewer::terrain) struct CategoricalOverlayBindings<'a> {
    pub ids: &'a wgpu::TextureView,
    pub palette: &'a wgpu::TextureView,
    pub dimensions: [u32; 2],
    pub extent: [f32; 4],
    pub opacity: f32,
}

mod composite;
mod core;
