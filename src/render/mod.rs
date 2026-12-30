//! Rendering utilities and CPU fallbacks.

pub mod colormap;
pub mod instancing;
#[cfg(feature = "extension-module")]
pub mod material_set;
pub mod mesh_camera;
#[cfg(feature = "enable-gpu-instancing")]
pub mod mesh_instanced;
pub mod params;
#[cfg(all(feature = "enable-pbr", feature = "enable-tbn"))]
pub mod pbr_pass;
