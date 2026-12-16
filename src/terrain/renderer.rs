// src/terrain_renderer.rs
//! TerrainRenderer - GPU pipeline for PBR+POM terrain rendering
#![allow(deprecated)] // PyO3 GilRefs API deprecation - to be migrated to Bound API
//!
//! Implements a minimal-but-correct terrain rendering pipeline:
//! - Heightmap upload (numpy -> R32Float texture)
//! - Fullscreen triangle with triplanar PBR shading
//! - Parallax Occlusion Mapping (POM) support
//! - IBL (Image-Based Lighting) integration
//! - Colormap overlay
//!
//! Memory budget: <= 512 MiB host-visible allocations
//!
//! RELEVANT FILES: src/session.rs, src/material_set.rs, src/ibl_wrapper.rs,
//! src/terrain_render_params.rs, src/shaders/terrain_pbr_pom.wgsl

use anyhow::{anyhow, Result};
use bytemuck::{Pod, Zeroable};
use log::info;
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};
use wgpu::TextureFormatFeatureFlags;

use super::render_params::FilterModeNative;
use crate::lighting::{types::{Light, LightType}, LightBuffer};

// Preserve each shared resource's original error across draw, resize, and readback.
macro_rules! lock_scene_resource {
    ($scene:expr, $field:ident) => {
        $crate::terrain::renderer::lock_resource(&$scene.$field, lock_scene_resource!($field))
    };
    (pipeline) => {
        "TerrainRenderer pipeline mutex poisoned"
    };
    (aov_pipeline) => {
        "TerrainRenderer AOV pipeline mutex poisoned"
    };
    (orbis_coverage_pipeline) => {
        "ORBIS coverage pipeline mutex poisoned"
    };
    (cpu_visibility_oracle) => {
        "terrain CPU visibility oracle mutex poisoned"
    };
    (pending_cpu_visibility_oracle) => {
        "terrain pending CPU visibility oracle mutex poisoned"
    };
    (water_reflection_view) => {
        "water_reflection_view mutex poisoned"
    };
    (water_reflection_depth_view) => {
        "water_reflection_depth_view mutex poisoned"
    };
}

mod anamnesis;
mod aov;
pub(crate) mod atmosphere;
mod bind_groups;
mod constructor;
mod core;
mod draw;
mod geometry;
mod height_ao;
pub(crate) use super::realtime_media as media;
pub(crate) mod interactive;
mod msaa;
mod offline;
#[cfg(all(feature = "enable-globe", feature = "extension-module"))]
pub(crate) mod orbis_capture;
#[cfg(feature = "enable-globe")]
mod orbis_globe_background;
mod pipeline_cache;
mod shared_pipelines;
pub(crate) use pipeline_cache::certificate_shader_sources;
mod probes;
mod py_api;
pub(crate) mod render_graph;
mod resources;
mod runtime_contract;
#[cfg(feature = "enable-gpu-instancing")]
mod scatter;
mod shadows;
mod streaming;
mod uniforms;
mod upload;
mod viewer;
pub(crate) mod virtual_texture;
pub(crate) mod visibility_buffer;
mod water_reflection;

pub(crate) use self::core::is_yup_camera_mode;
pub(crate) use self::core::is_north_up_camera_mode;
pub use self::core::{TerrainRenderer, TerrainScene, ViewerTerrainData};
#[cfg(feature = "enable-globe")]
pub(crate) use self::orbis_globe_background::ORBIS_EARTH_TEXTURE_MAX_WIDTH;

use self::atmosphere::create_atmosphere_init_resources;
use self::bind_groups::create_base_bind_group_layouts;
use self::core::{
    clipmap_camera_config, is_clipmap_camera_mode, is_dem_mesh_camera_mode, is_mesh_camera_mode,
    is_zup_camera_mode, terrain_grid_size, terrain_grid_vertex_count, ts_begin, ts_end, IblUniforms,
    NoopShadow, OverlayBinding, PipelineCache, MATERIAL_LAYER_CAPACITY,
    TERRAIN_DEFAULT_CASCADE_SPLITS,
};
use self::geometry::TerrainGeometryProvider;
use self::height_ao::create_heightfield_init_resources;
use self::msaa::{assert_msaa_invariants, log_msaa_debug, select_effective_msaa, MsaaInvariants};
use self::resources::create_base_init_resources;
use self::uniforms::{
    FogUniforms, HeightAoUniforms, MaterialLayerUniforms, OverlayUniforms, ShadowPassUniforms,
    SunVisUniforms,
};
use self::water_reflection::create_water_reflection_init_resources;

/// Keep the resource's established diagnostic when a renderer mutex is poisoned.
fn lock_resource<'a, T>(
    resource: &'a Mutex<T>,
    poisoned: &'static str,
) -> Result<std::sync::MutexGuard<'a, T>> {
    resource.lock().map_err(|_| anyhow::Error::msg(poisoned))
}
