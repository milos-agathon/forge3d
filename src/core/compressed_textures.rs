mod bc4;
pub mod bc5;
pub mod bc7;
mod compression;
mod load;
mod types;
mod upload;

pub use bc5::{decode_bc5_rg8, encode_bc5_rg8};
pub use bc7::{decode_bc7_rgba8, encode_bc7_rgba8};
pub use types::{CompressedImage, CompressionOptions, CompressionStats};

/// Encode 4×4 blocks in row-major order, repeating edge texels in partial blocks.
fn encode_blocks<T, const BYTES: usize>(
    width: u32,
    height: u32,
    pixel: impl Fn(u32, u32) -> T,
    encode: impl Fn(&[T; 16]) -> [u8; BYTES],
) -> Vec<u8> {
    let nx = width.div_ceil(4);
    let ny = height.div_ceil(4);
    let mut encoded = Vec::with_capacity((nx * ny) as usize * BYTES);
    for (by, bx) in crate::util::grid_indices(0..ny, 0..nx) {
        let pixels = std::array::from_fn(|i| {
            let x = (bx * 4 + i as u32 % 4).min(width - 1);
            let y = (by * 4 + i as u32 / 4).min(height - 1);
            pixel(x, y)
        });
        encoded.extend_from_slice(&encode(&pixels));
    }
    encoded
}

/// Decode complete blocks, writing only the texels inside the image.
fn decode_blocks<const BYTES: usize, const CHANNELS: usize>(
    data: &[u8],
    width: u32,
    height: u32,
    format: &str,
    decode: impl Fn(&[u8; BYTES]) -> Result<[[u8; CHANNELS]; 16], String>,
) -> Result<Vec<u8>, String> {
    reject_if!(width == 0 || height == 0 => format!("{format} dimensions must be non-zero"));
    let nx = width.div_ceil(4);
    let ny = height.div_ceil(4);
    let expected = (nx * ny) as usize * BYTES;
    reject_if!(data.len() != expected =>
        format!("{format} block payload mismatch: got {} bytes, expected {expected}", data.len()));
    let mut decoded = vec![0; width as usize * height as usize * CHANNELS];
    for (by, bx) in crate::util::grid_indices(0..ny, 0..nx) {
        let start = (by * nx + bx) as usize * BYTES;
        let block = data[start..start + BYTES]
            .try_into()
            .expect("fixed-size block");
        for (i, texel) in decode(block)?.into_iter().enumerate() {
            let x = bx * 4 + i as u32 % 4;
            let y = by * 4 + i as u32 / 4;
            if x < width && y < height {
                let dst = ((y * width + x) * CHANNELS as u32) as usize;
                decoded[dst..dst + CHANNELS].copy_from_slice(&texel);
            }
        }
    }
    Ok(decoded)
}

#[cfg(test)]
mod tests;
