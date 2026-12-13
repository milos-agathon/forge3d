use std::sync::atomic::{AtomicU64, Ordering};
use wgpu::{BufferUsages, TextureFormat};

/// Resident estimate for one 2D mip, without transfer-row padding.
pub fn calculate_texture_size(width: u32, height: u32, format: TextureFormat) -> u64 {
    crate::core::texture_layout::resident_2d_size(width, height, format)
}

pub fn calculate_compressed_texture_size(
    width: u32,
    height: u32,
    bytes_per_block: u64,
    block_size: u32,
) -> u64 {
    crate::core::texture_layout::square_block_size(width, height, bytes_per_block, block_size)
}

pub fn is_host_visible_usage(usage: BufferUsages) -> bool {
    usage.contains(BufferUsages::MAP_READ) || usage.contains(BufferUsages::MAP_WRITE)
}

pub(in crate::core) fn release_bytes(counter: &AtomicU64, size: u64) {
    let _ = counter.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
        Some(current.saturating_sub(size))
    });
}

#[cfg(not(target_arch = "wasm32"))]
pub(in crate::core) mod free_blocks {
    use std::ops::{Add, AddAssign, Sub};

    pub(in crate::core) fn allocate<T>(blocks: &mut Vec<(T, T)>, size: T) -> Option<T>
    where
        T: Copy + Ord + Add<Output = T> + Sub<Output = T>,
    {
        let index = blocks
            .iter()
            .position(|&(_, free_size)| free_size >= size)?;
        let (offset, free_size) = blocks.remove(index);
        if free_size > size {
            blocks.push((offset + size, free_size - size));
            blocks.sort_by_key(|&(offset, _)| offset);
        }
        Some(offset)
    }

    pub(in crate::core) fn release<T>(blocks: &mut Vec<(T, T)>, offset: T, size: T)
    where
        T: Copy + Ord + Add<Output = T> + AddAssign,
    {
        blocks.push((offset, size));
        blocks.sort_by_key(|&(offset, _)| offset);
        merge(blocks);
    }

    pub(in crate::core) fn merge<T>(blocks: &mut Vec<(T, T)>)
    where
        T: Copy + PartialEq + Add<Output = T> + AddAssign,
    {
        let Some((&first, remaining)) = blocks.split_first() else {
            return;
        };
        let mut merged = Vec::new();
        let mut current = first;
        for &(offset, size) in remaining {
            if current.0 + current.1 == offset {
                current.1 += size;
            } else {
                merged.push(current);
                current = (offset, size);
            }
        }
        merged.push(current);
        *blocks = merged;
    }
}
