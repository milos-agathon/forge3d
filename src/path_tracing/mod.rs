// src/path_tracing/mod.rs
// Public GPU path tracing entry points and types for A1.
// This exists to expose a minimal compute-based tracer to Python via PyO3 and internal Rust use.
// RELEVANT FILES:src/path_tracing/compute.rs,src/shaders/pt_kernel.wgsl,python/forge3d/path_tracing.py,src/lib.rs

pub mod accel;
pub mod adjudication;
pub mod alias_table;
pub mod aov;
pub mod compute;
pub mod compute_types;
#[cfg(feature = "splat-fusion")]
pub mod fused_reference;
pub mod hybrid_compute;
#[cfg(feature = "enable-inverse-pt")]
pub mod inverse;
pub mod io;
pub mod lighting;
pub mod mesh;
pub mod reference_scene;
pub mod restir;
pub mod wavefront;

compute_types::path_uniforms! {
    /// Uniforms layout shared by every wavefront kernel (pt_raygen.wgsl et al.).
    /// 96-byte prefix; identical field placement to `compute_types::Uniforms`, but the
    /// 4th u32 is `spp` in the wavefront kernels (aov_flags in the megakernel).
    struct WavefrontUniforms { spp }; cfg(feature = "splat-fusion")
}

/// Mix wavefront frame seeds before upload.
fn splitmix32(mut x: u32) -> u32 {
    x = x.wrapping_add(0x9E37_79B9);
    let mut z = x;
    z = (z ^ (z >> 16)).wrapping_mul(0x21F0_AAAD);
    z = (z ^ (z >> 15)).wrapping_mul(0x735A_2D97);
    z ^ (z >> 15)
}

settings_with_defaults! {
    /// Parameters for path tracing configuration
    #[derive(Clone, Debug)]
    pub struct TracerParams {
        pub samples_per_pixel: u32 = 64,
        pub max_depth: u32 = 8,
        pub engine: TracerEngine = TracerEngine::Megakernel,
    }
}

/// Path tracing engine selection
#[derive(Clone, Debug, PartialEq)]
pub enum TracerEngine {
    Megakernel,
    Wavefront,
}
