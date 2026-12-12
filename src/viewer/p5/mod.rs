// src/viewer/p5/mod.rs
// P5 (Phase 5) screen-space effects module
// Split from viewer_p5*.rs files as part of the viewer refactoring

pub mod ao;
pub mod cornell;
mod gbuffer_dump;
pub mod gi_ablation;
pub mod gi_verification;
pub mod ssgi_cornell;
pub mod ssgi_temporal;
pub mod ssr_glossy;
pub mod ssr_helpers;
mod ssr_scene_impl;
pub mod ssr_thickness;

/// Arrange equally sized RGBA8 captures in a single comparison image.
fn comparison_strip<const N: usize>(width: u32, height: u32, panels: [&[u8]; N]) -> Vec<u8> {
    let output_width = width * N as u32;
    let mut image = vec![0; (output_width * height * 4) as usize];
    let row_bytes = width as usize * 4;
    for y in 0..height as usize {
        let src = y * row_bytes;
        let row_start = y * output_width as usize * 4;
        for (column, panel) in panels.iter().enumerate() {
            let dst = row_start + column * row_bytes;
            image[dst..dst + row_bytes].copy_from_slice(&panel[src..src + row_bytes]);
        }
    }
    image
}

/// Three columns of AO captures, with one full row per technique or radius.
fn ao_grid(tiles: &[Vec<u8>], width: u32, height: u32, rows: u32) -> (u32, u32, Vec<u8>) {
    let grid_width = width * 3;
    let grid_height = height * rows;
    let mut image = vec![0; grid_width as usize * grid_height as usize * 4];
    let row_bytes = width as usize * 4;
    for (row, col) in crate::util::grid_indices(0..rows as usize, 0..3) {
        let tile = &tiles[row * 3 + col];
        for y in 0..height as usize {
            let src = y * row_bytes;
            let dst_y = row * height as usize + y;
            let dst = (dst_y * grid_width as usize + col * width as usize) * 4;
            image[dst..dst + row_bytes].copy_from_slice(&tile[src..src + row_bytes]);
        }
    }
    (grid_width, grid_height, image)
}

fn write_comparison(
    dir: &std::path::Path,
    filename: &str,
    downscale_message: &str,
    image: &[u8],
    (width, height): (u32, u32),
    max_megapixels: f32,
) -> anyhow::Result<()> {
    let max_pixels = (max_megapixels * 1_000_000.0) as f64;
    let pixels = (width as u64 as f64) * (height as u64 as f64);
    let resized;
    let (w, h, data) = if pixels > max_pixels {
        let scale = (max_pixels / pixels).sqrt().clamp(0.0, 1.0);
        let w = (width as f64 * scale).floor().max(1.0) as u32;
        let h = (height as f64 * scale).floor().max(1.0) as u32;
        resized = super::viewer_image_utils::downscale_rgba8_bilinear(image, width, height, w, h);
        (w, h, resized.as_slice())
    } else {
        (width, height, image)
    };
    crate::util::image_write::write_png_rgba8_small(&dir.join(filename), data, w, h)?;
    if w != width || h != height {
        println!("{downscale_message} to {w}x{h} (from {width}x{height})");
    }
    println!("[P5] Wrote reports/p5/{filename}");
    Ok(())
}
