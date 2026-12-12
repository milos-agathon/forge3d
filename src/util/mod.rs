// src/util/mod.rs
// Utility module namespace for helper functions shared across components
// Exists to group reusable helpers like image encoding utilities
// RELEVANT FILES: src/util/image_write.rs, src/lib.rs, src/renderer/readback.rs, src/gpu.rs

use std::{collections::HashMap, time::Instant};

pub mod debug_pattern;
#[cfg(feature = "images")]
pub mod exr_write;
pub mod image_write;
pub mod memory_budget;

/// Gregorian leap years, including the century and 400-year rules.
pub(crate) const fn is_leap_year(year: i32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

pub(crate) const fn days_in_month(year: i32, month: u32) -> Option<u8> {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        4 | 6 | 9 | 11 => Some(30),
        2 if is_leap_year(year) => Some(29),
        2 => Some(28),
        _ => None,
    }
}

/// Add a fourth component to a position, direction or RGB triple.
pub(crate) fn with_w<T>([x, y, z]: [T; 3], w: T) -> [T; 4] {
    [x, y, z, w]
}

/// Visit a rectangular grid in row-major order. Both ranges may be empty,
/// signed or inclusive. The column range restarts at each row.
pub(crate) fn grid_indices<R, C>(rows: R, columns: C) -> impl Iterator<Item = (R::Item, C::Item)>
where
    R: Iterator,
    R::Item: Copy,
    C: Iterator + Clone,
{
    rows.flat_map(move |row| columns.clone().map(move |col| (row, col)))
}

/// Map directly into the caller's collection, preserving the iterator's order,
/// size hint and short-circuiting behavior (including Result and Option).
pub(crate) fn map_collect<I: Iterator, T, C: FromIterator<T>>(
    input: I,
    transform: impl FnMut(I::Item) -> T,
) -> C {
    input.map(transform).collect()
}

pub(crate) fn map_vec<I: Iterator, T>(
    input: I,
    transform: impl FnMut(I::Item) -> T,
) -> Vec<T> {
    map_collect(input, transform)
}

pub(crate) fn try_map_vec<I: Iterator, T, E>(
    input: I,
    transform: impl FnMut(I::Item) -> Result<T, E>,
) -> Result<Vec<T>, E> {
    map_collect(input, transform)
}

/// Collect successful conversions, discarding entries the caller maps to None.
pub(crate) fn filter_map_collect<I: Iterator, T, C: FromIterator<T>>(
    input: I,
    transform: impl FnMut(I::Item) -> Option<T>,
) -> C {
    input.filter_map(transform).collect()
}

/// Collect the matching items in iterator order.
pub(crate) fn filter_collect<I: Iterator, C: FromIterator<I::Item>>(
    input: I,
    predicate: impl FnMut(&I::Item) -> bool,
) -> C {
    input.filter(predicate).collect()
}

/// Concatenate each item's output into the caller's collection.
pub(crate) fn flat_map_collect<I: Iterator, U: IntoIterator, C: FromIterator<U::Item>>(
    input: I,
    transform: impl FnMut(I::Item) -> U,
) -> C {
    input.flat_map(transform).collect()
}

pub(crate) fn bytes_at<const N: usize>(data: &[u8], start: usize) -> [u8; N] {
    std::array::from_fn(|index| data[start + index])
}

macro_rules! le_accessors {
    ($($read:ident, $write:ident: $ty:ty);+ $(;)?) => {
        $(
            pub(crate) fn $read(data: &[u8], offset: usize) -> $ty {
                <$ty>::from_le_bytes(bytes_at(data, offset))
            }

            pub(crate) fn $write(data: &mut [u8], offset: usize, value: $ty) {
                put_bytes(data, offset, value.to_le_bytes());
            }
        )+
    };
}

pub(crate) fn put_bytes<const N: usize>(data: &mut [u8], offset: usize, bytes: [u8; N]) {
    data[offset..offset + N].copy_from_slice(&bytes);
}

le_accessors! {
    get_u16, put_u16: u16;
    get_u32, put_u32: u32;
    get_u64, put_u64: u64;
}

/// Decode complete fixed-width records from an unaligned byte slice.
pub(crate) fn decode_chunks<'a, T, const N: usize>(
    bytes: &'a [u8],
    mut decode: impl FnMut([u8; N]) -> T + 'a,
) -> impl ExactSizeIterator<Item = T> + 'a {
    bytes
        .chunks_exact(N)
        .map(move |chunk| decode(bytes_at(chunk, 0)))
}

struct TimedEntry<T> {
    value: T,
    byte_size: usize,
    last_used: Instant,
}

/// Byte-accounted LRU storage for independent point and mesh collections.
pub(crate) struct TimedCache<T> {
    entries: HashMap<String, TimedEntry<T>>,
    used_bytes: usize,
    budget_bytes: usize,
}

impl<T> TimedCache<T> {
    pub(crate) fn new(budget_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            used_bytes: 0,
            budget_bytes,
        }
    }

    field_getters! {
        pub(crate) fn used_bytes(&self) -> usize = used_bytes;
        pub(crate) fn budget_bytes(&self) -> usize = budget_bytes;
    }

    delegate_methods! {
        pub(crate) fn entry_count(&self) -> usize => entries.len;

        pub(crate) fn contains(&self, key: &str) -> bool => entries.contains_key;
    }

    pub(crate) fn get(&self, key: &str) -> Option<&T> {
        self.entries.get(key).map(|entry| &entry.value)
    }

    pub(crate) fn touch(&mut self, key: &str) -> Option<&T> {
        let entry = self.entries.get_mut(key)?;
        entry.last_used = Instant::now();
        Some(&entry.value)
    }

    pub(crate) fn evict_to_fit(&mut self, needed: usize) {
        while self.used_bytes + needed > self.budget_bytes && !self.entries.is_empty() {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, _)| key.clone());
            apply_if!(let Some(entry) = oldest.and_then(|key| self.entries.remove(&key)) =>
                self.used_bytes = self.used_bytes.saturating_sub(entry.byte_size));
        }
    }

    pub(crate) fn insert(&mut self, key: String, value: T, byte_size: usize) {
        self.entries.insert(
            key,
            TimedEntry {
                value,
                byte_size,
                last_used: Instant::now(),
            },
        );
        self.used_bytes += byte_size;
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }
}

// Interval endpoints use the adjacent representable number, including subnormals.
// A NaN keeps the original interval code's one-bit payload step.
macro_rules! outward_endpoints {
    ($ty:ty, $up:ident, $down:ident) => {
        pub(crate) fn $up(value: $ty) -> $ty {
            if value.is_nan() {
                <$ty>::from_bits(value.to_bits() - 1)
            } else {
                value.next_up()
            }
        }

        pub(crate) fn $down(value: $ty) -> $ty {
            if value.is_nan() {
                <$ty>::from_bits(value.to_bits() + 1)
            } else {
                value.next_down()
            }
        }
    };
}

outward_endpoints!(f32, outward_up_f32, outward_down_f32);
#[cfg(feature = "enable-inverse-pt")]
outward_endpoints!(f64, outward_up_f64, outward_down_f64);
