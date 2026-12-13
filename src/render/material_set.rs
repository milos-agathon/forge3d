// src/material_set.rs
//! Material set for terrain rendering with triplanar mapping support

mod core;
mod gpu;
mod gpu_helpers;
mod py_api;

pub use core::MaterialSet;
pub(crate) use gpu::GpuMaterialSet;
