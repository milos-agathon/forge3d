struct TileSlot { lod: u32, x: u32, y: u32, slot: u32 };
struct MosaicParams { inv_tiles_x: f32, inv_tiles_y: f32, tiles_x: u32, tiles_y: u32 };
@group(3) @binding(2) var<uniform> TileSlotU : TileSlot;
@group(3) @binding(3) var<uniform> MParams : MosaicParams;
@group(1) @binding(2) var height_coverage : texture_2d<f32>;

fn covered_height(uv: vec2<f32>) -> vec2<f32> {
  let sample = textureSampleLevel(height_tex,height_samp,uv,0.0).rg;
  var support = 1.0 - sample.g;
  if ((MParams.tiles_y & 0x80000000u) != 0u) {
    support = textureSampleLevel(height_coverage,height_samp,uv,0.0).r;
  }
  if (support >= 1.0) { return vec2<f32>(sample.r,1.0); }
  return vec2<f32>(sample.r / max(0.5,support), support);
}

// Analytic fallback height that varies across the grid. Amplitude ≈ ±0.5 (matches Globals defaults).
fn analytic_height(x: f32, z: f32) -> f32 {
  return sin(x * 1.3) * 0.25 + cos(z * 1.1) * 0.25;
}

fn tile_uv(uv: vec2<f32>) -> vec2<f32> {
  let inv = vec2<f32>(MParams.inv_tiles_x, MParams.inv_tiles_y);
  let tiles_x = max(MParams.tiles_x, 1u);
  let sx = f32(TileSlotU.slot % tiles_x);
  let sy = f32(TileSlotU.slot / tiles_x);
  let base = vec2<f32>(sx, sy) * inv;
  return clamp(uv * inv + base, vec2<f32>(0.0), vec2<f32>(1.0));
}

fn morphed_height(uv_tile: vec2<f32>, tex_dims_u32: vec2<u32>) -> f32 {
  let fine = covered_height(uv_tile);
  var h_tex = fine.x;

  let morph = clamp(globals._pad_tail.x, 0.0, 1.0);
  let coarse_factor = max(globals._pad_tail.y, 1.0);
  if (morph < 1.0) {
    // Quantize UVs to emulate a coarser grid without mips
    let tex_dims = vec2<f32>(max(f32(tex_dims_u32.x), 1.0), max(f32(tex_dims_u32.y), 1.0));
    let step = vec2<f32>(coarse_factor) / tex_dims;
    let uv_q = (floor(uv_tile / step) + 0.5) * step;
    let uv_qc = clamp(uv_q, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
    let coarse = covered_height(uv_qc);
    if (coarse.y >= 0.5) {
      h_tex = select(coarse.x, mix(coarse.x, h_tex, morph), fine.y >= 0.5);
    }
  }
  return h_tex;
}

fn height_normal(
  uv_tile: vec2<f32>, texel: vec2<f32>, center: vec2<f32>, spacing: f32,
  h_left: f32, h_right: f32, h_down: f32, h_up: f32
) -> vec3<f32> {
  let exaggeration = globals.spacing_h_exag_pad.z;
  let left = covered_height(clamp(uv_tile-vec2<f32>(texel.x,0.0),vec2<f32>(0.0),vec2<f32>(1.0))).y;
  let right = covered_height(clamp(uv_tile+vec2<f32>(texel.x,0.0),vec2<f32>(0.0),vec2<f32>(1.0))).y;
  let down = covered_height(clamp(uv_tile-vec2<f32>(0.0,texel.y),vec2<f32>(0.0),vec2<f32>(1.0))).y;
  let up = covered_height(clamp(uv_tile+vec2<f32>(0.0,texel.y),vec2<f32>(0.0),vec2<f32>(1.0))).y;
  var dx = h_right - h_left;
  var dz = h_up - h_down;
  if (left < 0.5 || right < 0.5) {
    dx = select(0.0, 2.0*(h_right-center.x), right >= 0.5) + select(0.0,2.0*(center.x-h_left),left >= 0.5);
  }
  if (down < 0.5 || up < 0.5) {
    dz = select(0.0, 2.0*(h_up-center.x), up >= 0.5) + select(0.0,2.0*(center.x-h_down),down >= 0.5);
  }
  let spacing_step_x = max(spacing * texel.x, 1e-5);
  let spacing_step_z = max(spacing * texel.y, 1e-5);
  let grad_x = (dx * exaggeration) / (2.0 * spacing_step_x);
  let grad_z = (dz * exaggeration) / (2.0 * spacing_step_z);
  return normalize(vec3<f32>(-grad_x, 1.0, -grad_z));
}
