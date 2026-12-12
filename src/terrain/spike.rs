use crate::core::error::OrError as _;
use super::helpers::{build_grid_xyuv, build_view_matrices};
use super::*;
use crate::core::resource_tracker::{
    tracked_create_buffer_init, TrackedBuffer, TrackedTexture,
};
// ---------- Render spike object used by tests ----------

const TEXTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[pyclass(module = "forge3d._forge3d", name = "TerrainSpike")]
pub struct TerrainSpike {
    width: u32,
    height: u32,
    _grid: u32,

    // Arc so per-render helpers that need shared device ownership (e.g. the
    // certificate timing manager) can clone handles to this spike's own
    // device (it is NOT the global-context device).
    device: std::sync::Arc<wgpu::Device>,
    queue: std::sync::Arc<wgpu::Queue>,

    // T33-BEGIN:tp-and-bgs
    tp: crate::terrain::pipeline::TerrainPipeline,
    bg0_globals: wgpu::BindGroup,
    bg1_height: wgpu::BindGroup,
    bg2_lut: wgpu::BindGroup,
    // T33-END:tp-and-bgs
    vbuf: TrackedBuffer,
    ibuf: TrackedBuffer,
    nidx: u32,

    ubo: TrackedBuffer,
    tile_ubo: TrackedBuffer,          // E2: per-tile uniforms buffer
    tile_slot_ubo: TrackedBuffer,     // E1b: per-draw tile slot buffer
    mosaic_params_ubo: TrackedBuffer, // E1b: mosaic params buffer
    colormap_lut: ColormapLUT,
    lut_format: &'static str,

    color: TrackedTexture,
    color_view: wgpu::TextureView,
    _normal: TrackedTexture,
    normal_view: wgpu::TextureView,

    globals: Globals,
    last_uniforms: TerrainUniforms,

    // T33: optional height texture state
    height_view: Option<wgpu::TextureView>,
    height_sampler: Option<wgpu::Sampler>,
    // E6: whether the current pipeline expects a filterable height sampler
    height_filterable: bool,

    // B11: Tiling system for large DEMs
    tiling_system: Option<TilingSystem>,

    // E1: GPU height mosaic (R32Float) for streamed tiles
    height_mosaic: Option<crate::terrain::stream::HeightMosaic>,
    // E3: Optional overlay mosaic (RGBA8) for basemap streaming
    overlay_mosaic: Option<crate::terrain::stream::ColorMosaic>,
    // E3: Overlay compositor
    overlay_renderer: Option<crate::core::overlays::OverlayRenderer>,
    // E2: tile uniforms bind group
    bg5_tile: wgpu::BindGroup,
    // E1: Optional page table buffer
    page_table: Option<PageTable>,
    // E1c: Optional background async tile loader
    async_loader: Option<crate::terrain::page_table::AsyncTileLoader>,
    // E1c/E1e: Optional background async overlay loader
    async_overlay_loader: Option<crate::terrain::page_table::AsyncOverlayLoader>,
    // E1e: track previous visible tiles for cancellation (height/overlay)
    prev_visible_height: HashSet<TileId>,
    prev_visible_overlay: HashSet<TileId>,
}

fn require_tiling<T>(value: Option<T>) -> PyResult<T> {
    value.or_runtime_error("Tiling system not enabled. Call enable_tiling() first.")
}

fn require_height_mosaic<T>(value: Option<T>) -> PyResult<T> {
    value.or_runtime_error("Height mosaic not enabled. Call enable_height_mosaic() first.")
}

fn camera_frustum(
    camera_pos: (f32, f32, f32),
    camera_dir: (f32, f32, f32),
    fov_deg: Option<f32>,
    aspect: Option<f32>,
    near: Option<f32>,
    far: Option<f32>,
) -> Frustum {
    use glam::Vec3;
    Frustum::new(
        Vec3::new(camera_pos.0, camera_pos.1, camera_pos.2),
        Vec3::new(camera_dir.0, camera_dir.1, camera_dir.2).normalize(),
        fov_deg.unwrap_or(45.0).to_radians(),
        aspect.unwrap_or(1.0),
        near.unwrap_or(0.1),
        far.unwrap_or(1000.0),
    )
}

fn tile_key(id: &TileId) -> (u32, u32, u32) {
    (id.lod, id.x, id.y)
}

/// Enumerate visible tiles at the requested LOD, nearest first.
fn ordered_visible_tiles(tiling: &TilingSystem, frustum: &Frustum, lod: u32) -> Vec<TileId> {
    let mut ids = tiling.get_visible_tiles_at_lod(frustum, lod);
    let camera = glam::Vec2::new(frustum.position.x, frustum.position.z);
    let distance = |id| {
        let bounds = QuadTreeNode::calculate_bounds(&tiling.root_bounds, id, tiling.tile_size);
        camera.distance(bounds.center())
    };
    ids.sort_by(|a, b| {
        distance(*a)
            .partial_cmp(&distance(*b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    ids
}

fn cancel_stale_tiles(
    previous: &HashSet<TileId>,
    visible: &[TileId],
    cancel: impl FnOnce(&[TileId]) -> usize,
) {
    let stale: Vec<_> = previous
        .difference(&visible.iter().copied().collect())
        .copied()
        .collect();
    if !stale.is_empty() {
        let _ = cancel(&stale);
    }
}

/// Visit four-neighbor tiles outside the visible set in request priority order.
fn prefetch_candidates(visible: &[TileId], lod: u32) -> impl Iterator<Item = TileId> + '_ {
    let visible_keys: HashSet<_> = visible.iter().map(tile_key).collect();
    let axis = 1u32 << lod;
    visible
        .iter()
        .flat_map(|id| {
            let (lod, x, y) = tile_key(id);
            [
                (lod, x.saturating_sub(1), y),
                (lod, x + 1, y),
                (lod, x, y.saturating_sub(1)),
                (lod, x, y + 1),
            ]
        })
        .filter(move |key| key.1 < axis && key.2 < axis && !visible_keys.contains(key))
        .map(|(lod, x, y)| TileId::new(lod, x, y))
}

fn prefetch_tiles(
    mut candidates: impl Iterator<Item = TileId>,
    mut in_flight_budget: usize,
    mut request_missing: impl FnMut(TileId) -> bool,
) {
    while in_flight_budget > 0 {
        let_or!(Some(id) = candidates.next() => break);
        apply_if!(request_missing(id) => in_flight_budget -= 1)
    }
}

mod analysis;
mod async_loader;
mod constructor;
mod height_mosaic;
mod overlay_stream;
mod render;
mod terrain_ops;
mod tiling;
