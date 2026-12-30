"""Fail-closed inventory for every Rust narrowing primitive.

The inventory is deliberately name-agnostic: every ``as f32``, ``.as_vec*()``,
and f64/DVec-to-f32/Vec helper is occurrence-locked across production Rust.
Separate positive contracts prove that each viewer world-position route calls
the active Anchor inside the producing function.
"""

import collections
import hashlib
import re
from functools import cache, lru_cache
from pathlib import Path

from tests._rust_blocks import (
    function_spans as _function_spans,
    production_text as _remove_cfg_test_modules,
)

ROOT = Path(__file__).resolve().parents[1]
SANCTIONED = "src/camera/anchor.rs"
SANCTIONED_DD_SPLITS = {
    (
        "src/core/dd.rs",
        "from_f64",
        "as_f32",
        1,
        "let hi = value as f32",
    ),
    (
        "src/core/dd.rs",
        "from_f64",
        "as_f32",
        2,
        "let lo = (value - hi as f64) as f32",
    ),
}

# The db06b15f freeze below is the reviewed baseline the TERMINUS reader,
# ANAMNESIS, and HELIOS records describe. LATER_REVIEWED_TRANSITIONS records
# subsequent source deltas; the release ledger bridges its historical entries
# to the common post-CHRONOS base of TESSELLA and SPLAT-FUSED.
REVIEWED_BASELINE_COUNT = 1545
# The previous 1438-site freeze already covered the reviewed ANAMNESIS,
# TESSELLA, and first SIDERA transitions described below. The d8313007 base
# source actually contained 1446 sites because SIDERA's later adversarial
# closure added twelve u32 viewport-dimension/reciprocal casts and one
# normalized celestial unit-direction conversion without refreshing this
# constant. SUBSTRATIA adds one u32 feedback-origin telemetry counter converted
# for Python float stats. It also moves four existing tile-index-to-normalized-
# UV casts from finish_frame to ingest_shader_feedback; that changes their
# occurrence ownership, but not the count. The physical TESSELLA picking audit
# also moved two existing screen-coordinate conversions from pixel corners to
# raster pixel centres; their count is unchanged. Its visibility CPU oracle
# adds seven raster-only conversions: pixel centres (2), normalized coarse
# texel steps (2), a bounded LUT index (1), and viewport projection (2). All
# reviewed primitives are render dimensions, normalized directions/UVs,
# bounded raster indices, or telemetry. None stores absolute world coordinates
# or bypasses the camera Anchor. The subsequent physical-terrain closure
# consolidated repeated clipmap ring coordinate construction, reducing the
# reviewed inventory without weakening the Anchor boundary. HELIOS (below)
# adds the curvature-aware GPU viewshed, terrain-to-sun shadow mask, and
# closed-form shadow-tip analysis plus earth-curvature traversal in the hybrid
# terrain reference; see REVIEWED_HELIOS_INVENTORY_TRANSITION for the exact
# reviewed additions. CARTOGRAPHER-PRIME then adds four f64-to-f32 conversions
# for a validated finite silhouette bounding box in labels/optimal.rs; these
# remain bounded screen-space coordinates and do not cross the Anchor boundary.
REVIEWED_BASELINE_SHA256 = "b60331341dbeeb3c24a16fe52b92f1c51f18d8dffcf51d7e4132ba79d35ee065"

# Current freeze: historical transitions plus the release_1_39 ledger entry.
# ORBIS (merged onto this tree) moves the two reviewed ring-index attribute
# casts from `new`/`skirt` into `with_position`/`skirt_from`, and adds reviewed
# conversions for its native globe scene, physical GPU probe boundary, and
# crack/jitter metric surfaces. Those inputs are bounded render dimensions,
# normalized overview UVs, telemetry, the validated 0..408 km camera altitude,
# normalized crack-sampling ratios, or the deliberately naive f32 precision
# control; ECEF world positions remain f64 until conversion through the active
# Anchor, and Anchor remains the sole production world-position narrowing
# owner. Release 1.39 adds six screen-label conversions and records the
# params6 initializer change without introducing world-position narrowing.
# NEPHELE and CHRONOS preserve independent reviewed transitions from 1.39.
# Release 1.40 CHRONOS rewrites the two R2 jitter casts one-for-one and adds
# the three unit-direction casts of SunPosition::to_scene_direction.
# SPLAT-FUSED adds seven non-world sites (raster/count helpers, 3DGS PLY
# attribute narrowing, sky-bake normalisation, variance telemetry, and the
# signature of the Anchor-routed PointCloudFrame::to_scene); see the
# `splat_fused` ledger record, which is pending owner review.
# Main-side freeze (reached through `nephele_main_sync.main_side`):
# Milos approved the combined freeze: the existing SPLAT-FUSED record plus
# exactly six TESSELLA test casts added and two oracle casts removed. Both
# historical records retain their own endpoints; the combined gate bridges
# their shared 1,821-site base to the 1,832-site SUTURA base.
# SUTURA adds four final screen depth/texture UV conversions and keeps
# world/camera projection in f64; see its exact ledger transition.
# Texture layout changes one existing integer-size statistics operand; the
# exact ledger transition restores the prior freeze without adding casts.
# W18 viewport replacement adds ten u32 dimension/reciprocal/projection-scale
# conversions. Its exact transition reverses to the prior texture-layout freeze;
# no world-coordinate narrowing or scanner exemption is added.
# Scanner unchanged.
MAIN_FREEZE_COUNT = 1846
MAIN_FREEZE_SHA256 = "f4fb63ad9529ceaaff94b99fe68f0c2454e706d019e93c669b77a82fdc52eace"
# NEPHELE-side freeze (reached through `nephele_main_sync.nephele_side`):
# The merged tree carries CHRONOS, NEPHELE, and SPLAT-FUSED; each ledger record
# below stays exact against its own base. `nephele_main_integration` (pending
# owner review) records the sites no earlier record covers, and this freeze is
# its result.
NEPHELE_FREEZE_COUNT = 1905
NEPHELE_FREEZE_SHA256 = "898594ce99e4cf6933435b6a63b64869417b199cf3c70bc1cb73cdbe1f76cd94"
# Merging main into PR #172 combines both freezes. `nephele_main_sync`
# (pending owner review) records, per changed file, the exact ordered sites
# on each side; undoing one side restores the other freeze exactly.
PREVIOUS_INTEGRATION_COUNT = 1931
PREVIOUS_INTEGRATION_SHA256 = "eb22339b6de627ada37d1f0068d7306bfa152ae339997d7c6ee106dee09951a8"
EXPECTED_CONVERSION_COUNT = 1936
EXPECTED_CONVERSION_SHA256 = "8f9f378ce8e27a98e9b99961073ae70128584485778adf1dc2c597c464c0cee7"
LEDGER_PATH = ROOT / "tests" / "data" / "world_coord_f32_ledger.json"
MENSURA_RECORDED_COUNT = 1403
MENSURA_RECORDED_SHA256 = "523abe73d2f80b9e007c1c0407063ff9eced19a819059f372d0eb982814de617"

# This historical integration includes prior main and MENSURA's typed anchor
# exit. Main's ORBIS merge was already six sites beyond its frozen count; the
# integration record in LEDGER_PATH captures the exact 1803 -> 1812 delta.
# Every production narrowing primitive remains locked by count and digest.
REVIEWED_CURRENT_TREE = {
    "count": 1812,
    "digest": "6b668d254136b037c7cbdc3c00b1afb8229468cc8ba91f058f672aa7ccf4b73f",
    "base_count": 1803,
    "base_digest": "66068ae811b2670291434b7d1fcb9c1cb173e2cfb8c580acd87cef03e67a41ae",
    "added_count": 16,
    "removed_count": 7,
    "scopes": (
        "full-frame camera uniforms and runtime-contract telemetry",
        "AETHER TerrainStatistics layout",
        "DIFFERENTIA certified inverse edge events",
        "ORBIS native globe scene and physical probe boundary",
        "MENSURA typed anchor exit and bounded render scalars",
    ),
}

# The reviewed TERMINUS reader transition remains locked below. COMPENDIUM adds
# four integer-to-f32 reconstruction conversions in predict.rs; those are
# included in the current count and digest above without weakening the reader
# transition assertion.
REVIEWED_INVENTORY_TRANSITION = {
    "current_count": REVIEWED_BASELINE_COUNT,
    "removed": (
        "src/terrain/cog/cog_reader.rs",
        "decode_heights",
        "as_f32",
        1,
        "heights.push(f64::from_le_bytes(bytes) as f32)",
    ),
    "added": (
        "src/terrain/cog/cog_reader.rs",
        "decode_heights",
        "as_f32",
        1,
        "heights.push(f64::from_le_bytes(read_le_bytes8(data, i * 8)) as f32)",
    ),
}

# ANAMNESIS retained the exact five adjudication conversions and moved them
# into the incremental implementation beneath the compatibility wrapper. This
# transition records that function-only ownership change without relaxing the
# occurrence count or any normalized conversion statement.
REVIEWED_ANAMNESIS_INVENTORY_TRANSITION = {
    # Re-based on main at the merge: the pre-transition tree is now main rather
    # than this branch's original base, so the count and digest are main's.
    "base_count": 1545,
    "base_digest": "9850587e94805c6d45e321cc54f5ea40dc54e6efa7facbcc45f17b00925283d4",
    "result_digest": REVIEWED_BASELINE_SHA256,
    "path": "src/offscreen/adjudication_raster.rs",
    "removed_function": "render_raster_reference",
    "added_function": "render_raster_reference_incremental",
    "statements": (
        "let aspect = width as f32 / height as f32",
        "let aspect = width as f32 / height as f32",
        "u.misc = [desc.plane_half_extent, i as f32, 1.0, 0.0]",
        "let o = (k as f32 + 0.5) / SSAA as f32 - 0.5",
        "let o = (k as f32 + 0.5) / SSAA as f32 - 0.5",
    ),
}

# HELIOS adds the curvature- and refraction-aware GPU viewshed, the direct
# terrain-to-sun shadow mask, and the closed-form curved-Earth shadow-tip
# analysis in src/terrain/analysis/viewshed.rs and src/py_functions/geodesy.rs,
# plus earth-curvature traversal uniforms in the hybrid terrain reference
# (src/path_tracing/hybrid_compute/terrain_heightfield.rs and render_terrain.rs).
# The 39 reviewed additions are render-space narrowing conversions: grid
# distances/azimuths, pixel-centre offsets, bounded observer coordinates,
# normalized latitude/longitude radians, curvature radius coefficients, and
# runtime-contract telemetry. The 3 removals are moved/consolidated module
# constants (origin_x/origin_z) and a duplicated check_range occurrence; none
# relaxes the Anchor world-coordinate boundary. None of the additions stores
# absolute world coordinates or bypasses the camera Anchor.
REVIEWED_HELIOS_INVENTORY_TRANSITION = {
    # Re-based on main at the merge: the pre-transition tree is now main rather
    # than this branch's original base, so the count and digest are main's.
    "base_count": 1545,
    "base_digest": "9850587e94805c6d45e321cc54f5ea40dc54e6efa7facbcc45f17b00925283d4",
    "result_digest": REVIEWED_BASELINE_SHA256,
    "added_sites": (
        (
            "src/py_functions/geodesy.rs",
            "terrain_grid_heights",
            "as_f32",
            1,
            "positions_m.push([ (distance_m * azimuth.sin()) as f32, (distance_m * azimuth.cos()) as f32, ])",
        ),
        (
            "src/py_functions/geodesy.rs",
            "terrain_shadow_mask",
            "as_f32",
            1,
            "geodetic_positions_and_sun.push([ latitude.to_radians() as f32, longitude.to_radians() as f32, solar.azimuth_deg.to_radians() as f32, launch_elevation_deg.to_radians() as f32, ])",
        ),
        (
            "src/terrain/analysis/viewshed.rs",
            "<module>",
            "as_f32",
            1,
            "Ok([ inv_meridional as f32, inv_prime_vertical as f32, one_minus_k as f32, f32::from(!matches!(options.earth_model, EarthModel::Flat)), ])",
        ),
        (
            "src/path_tracing/hybrid_compute/terrain_heightfield.rs",
            "<module>",
            "as_f32",
            1,
            "(0.5 / effective_radius) as f32",
        ),
        (
            "src/path_tracing/hybrid_compute/render_terrain.rs",
            "record_runtime_contract",
            "as_f32",
            12,
            "check( , &[earth_curvature.enabled as f32], 0.0, 1.0, )",
        ),
    ),
    "removed_sites": (
        (
            "src/path_tracing/hybrid_compute/render_terrain.rs",
            "record_runtime_contract",
            "as_f32",
            12,
            "observed.check_range( , , None, m_min as f32, m_max as f32, 0.0, 512.0, )",
        ),
        (
            "src/path_tracing/hybrid_compute/terrain_heightfield.rs",
            "<module>",
            "as_f32",
            1,
            "let origin_x = -0.5 * (self.width as f32 - 1.0) * spacing_x",
        ),
        (
            "src/path_tracing/hybrid_compute/terrain_heightfield.rs",
            "<module>",
            "as_f32",
            2,
            "let origin_z = -0.5 * (self.height as f32 - 1.0) * spacing_z",
        ),
    ),
}

# PROMETHEUS (cb161cc4 convergence estimator / traversal metrics / GPU SDF /
# real-DEM goldens) plus TERRA v2 (7adf5ce8) moved the reviewed tree from the
# db06b15f freeze (1545 sites) to ae20a1e3 (1608). Reviewed additions:
# adjudication plane-irradiance bake over the bounded fixture plane UV extent
# (texel centres, Fibonacci ray fractions, occlusion/bounce weights, bake
# texel indices), perspective aspect and SSAA tent weights in the unified
# adjudication `render`, Welford estimator variance, per-pixel frame means,
# and runtime-contract telemetry that the rename record_runtime_contract ->
# observe_runtime_contract re-owns and extends with exact-value checks. The
# removals are those re-owned rows, the ANAMNESIS adjudication conversions
# rewritten into `render`, base-uniform aspect rows, render_terrain_reference
# -> render_terrain_reference_inner re-ownership, and TERRA v2 dropping one
# IR-constant f64 narrowing in verify/ir/expr.rs. Every site is a render
# dimension, count, normalized/bounded fixture coordinate, estimator
# statistic, or telemetry value; none stores absolute world coordinates or
# bypasses the camera Anchor.
REVIEWED_PROMETHEUS_INVENTORY_TRANSITION = {
    "base_count": REVIEWED_BASELINE_COUNT,
    "base_digest": REVIEWED_BASELINE_SHA256,
    "result_count": 1608,
    "result_digest": "e571b46cc53851e4189b7b8fc406495224f58f4005e859f9bd3688dd13ca8bd8",
    "added_sites": (
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 1, 'let p = Vec3::new( PLANE_UV_MIN + (i as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, 0.0, PLANE_UV_MIN + (j as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, )'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 2, 'let p = Vec3::new( PLANE_UV_MIN + (i as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, 0.0, PLANE_UV_MIN + (j as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, )'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 3, 'let p = Vec3::new( PLANE_UV_MIN + (i as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, 0.0, PLANE_UV_MIN + (j as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, )'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 4, 'let p = Vec3::new( PLANE_UV_MIN + (i as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, 0.0, PLANE_UV_MIN + (j as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, )'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 5, 'let ct = 1.0 - (k as f32 + 0.5) / BAKE_RAYS as f32'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 6, 'let ct = 1.0 - (k as f32 + 0.5) / BAKE_RAYS as f32'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 7, 'let phi = k as f32 * 2.399_963_2'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 8, 'let occ = 2.0 * w_sky / BAKE_RAYS as f32'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 9, 'let v_sun = ray_hit_sphere(desc, p + Vec3::Y * 1e-3, light, None).is_none() as i32 as f32'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 10, 'let u = ((p.x - PLANE_UV_MIN) / PLANE_UV_EXTENT * BAKE_RES as f32) .clamp(0.0, BAKE_RES as f32 - 1.0) as usize'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 11, 'let u = ((p.x - PLANE_UV_MIN) / PLANE_UV_EXTENT * BAKE_RES as f32) .clamp(0.0, BAKE_RES as f32 - 1.0) as usize'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 12, 'let v = ((p.z - PLANE_UV_MIN) / PLANE_UV_EXTENT * BAKE_RES as f32) .clamp(0.0, BAKE_RES as f32 - 1.0) as usize'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 13, 'let v = ((p.z - PLANE_UV_MIN) / PLANE_UV_EXTENT * BAKE_RES as f32) .clamp(0.0, BAKE_RES as f32 - 1.0) as usize'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 14, 'let p = Vec3::new( PLANE_UV_MIN + (i as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, 0.0, PLANE_UV_MIN + (j as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, )'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 15, 'let p = Vec3::new( PLANE_UV_MIN + (i as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, 0.0, PLANE_UV_MIN + (j as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, )'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 16, 'let p = Vec3::new( PLANE_UV_MIN + (i as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, 0.0, PLANE_UV_MIN + (j as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, )'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 17, 'let p = Vec3::new( PLANE_UV_MIN + (i as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, 0.0, PLANE_UV_MIN + (j as f32 + 0.5) / BAKE_RES as f32 * PLANE_UV_EXTENT, )'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 18, 'let ct = 1.0 - (k as f32 + 0.5) / BAKE_RAYS as f32'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 19, 'let ct = 1.0 - (k as f32 + 0.5) / BAKE_RAYS as f32'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 20, 'let phi = k as f32 * 2.399_963_2'),
        ('src/offscreen/adjudication_raster.rs', 'bake_plane_indirect', 'as_f32', 21, '} } let em = a_plane * e_bounce * (2.0 / BAKE_RAYS as f32)'),
        ('src/offscreen/adjudication_raster.rs', 'render', 'as_f32', 1, 'let projection = Mat4::perspective_rh(desc.fov_y_rad(), width as f32 / height as f32, near, far)'),
        ('src/offscreen/adjudication_raster.rs', 'render', 'as_f32', 2, 'let projection = Mat4::perspective_rh(desc.fov_y_rad(), width as f32 / height as f32, near, far)'),
        ('src/offscreen/adjudication_raster.rs', 'render', 'as_f32', 3, 'let weights: Vec<f32> = (0..SSAA) .map(|k| 1.0 - (((k as f32 + 0.5) / SSAA as f32 - 0.5).abs() / 0.5)) .collect()'),
        ('src/offscreen/adjudication_raster.rs', 'render', 'as_f32', 4, 'let weights: Vec<f32> = (0..SSAA) .map(|k| 1.0 - (((k as f32 + 0.5) / SSAA as f32 - 0.5).abs() / 0.5)) .collect()'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'estimator_variance', 'as_f32', 1, '} Ok((m2 as f64 / (frames as f64 * (frames - 1) as f64)) as f32)'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 1, 'check( , &[base.width as f32], 8.0, 8.0)'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 2, 'check( , &[base.height as f32], 8.0, 8.0)'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 3, 'check( , &[0.0, frames.saturating_sub(1) as f32], 0.0, 3.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 4, 'check( , &[ 0.0, (desc.width.max(desc.height).div_ceil(8) * 8 - 1) as f32, ], 0.0, 7.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 5, 'check( , &[hybrid.traversal_mode as f32], 3.0, 3.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 6, 'check( , &[hybrid.mesh_vertex_count as f32], 0.0, 0.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 7, 'check( , &[hybrid.mesh_index_count as f32], 0.0, 0.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 8, 'check( , &[lighting.shadows_enabled as f32], 1.0, 1.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 9, 'check( , &terrain.dims.map(|value| value as f32), 3.0, 4.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 10, 'check( , &terrain.mips.map(|value| value as f32), 0.0, 3.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 11, 'check( , &terrain.extra.map(|value| value as f32), 0.0, 32.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 12, 'check( , &[earth_curvature.enabled as f32], 0.0, 1.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 13, 'exact( , &[base.width as f32], &[desc.width as f32])'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 14, 'exact( , &[base.width as f32], &[desc.width as f32])'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 15, 'exact( , &[base.height as f32], &[desc.height as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 16, 'exact( , &[base.height as f32], &[desc.height as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 17, 'exact( , &[base.cam_aspect], &[desc.width as f32 / desc.height as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 18, 'exact( , &[base.cam_aspect], &[desc.width as f32 / desc.height as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 19, 'exact( , &[base.frame_index as f32], &[frames.saturating_sub(1) as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 20, 'exact( , &[base.frame_index as f32], &[frames.saturating_sub(1) as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 21, 'exact( , &[hybrid.mesh_vertex_count as f32], &[vertices as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 22, 'exact( , &[hybrid.mesh_vertex_count as f32], &[vertices as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 23, 'exact( , &[hybrid.mesh_index_count as f32], &[indices as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 24, 'exact( , &[hybrid.mesh_index_count as f32], &[indices as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 25, 'exact( , &[hybrid.traversal_mode as f32], &[if desc.mesh.is_some() || desc.sdf_scene.is_some() { TraversalMode::Hybrid'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 26, 'TraversalMode::TerrainOnly } as u32 as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 27, 'exact( , &[sdf_prims as f32], &[sdf_prims as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 28, 'exact( , &[sdf_prims as f32], &[sdf_prims as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 29, 'exact( , &[sdf_nodes as f32], &[sdf_nodes as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 30, 'exact( , &[sdf_nodes as f32], &[sdf_nodes as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 31, 'exact( , &[lighting.shadows_enabled as f32], &[1.0], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 32, 'exact( , &terrain.origin_spacing, &[ -0.5 * (desc.dem_width as f32 - 1.0) * desc.spacing.0, -0.5 * (desc.dem_height as f32 - 1.0) * desc.spacing.1, desc.spacing.0, desc.spacing.1, ], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 33, 'exact( , &terrain.origin_spacing, &[ -0.5 * (desc.dem_width as f32 - 1.0) * desc.spacing.0, -0.5 * (desc.dem_height as f32 - 1.0) * desc.spacing.1, desc.spacing.0, desc.spacing.1, ], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 34, 'exact( , &terrain.dims.map(|v| v as f32), &[ desc.dem_width as f32, desc.dem_height as f32, cw as f32, ch as f32, ], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 35, 'exact( , &terrain.dims.map(|v| v as f32), &[ desc.dem_width as f32, desc.dem_height as f32, cw as f32, ch as f32, ], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 36, 'exact( , &terrain.dims.map(|v| v as f32), &[ desc.dem_width as f32, desc.dem_height as f32, cw as f32, ch as f32, ], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 37, 'exact( , &terrain.dims.map(|v| v as f32), &[ desc.dem_width as f32, desc.dem_height as f32, cw as f32, ch as f32, ], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 38, 'exact( , &terrain.dims.map(|v| v as f32), &[ desc.dem_width as f32, desc.dem_height as f32, cw as f32, ch as f32, ], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 39, 'exact( , &terrain.mips.map(|v| v as f32), &[mip_count as f32, 1.0, env_w as f32, env_h as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 40, 'exact( , &terrain.mips.map(|v| v as f32), &[mip_count as f32, 1.0, env_w as f32, env_h as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 41, 'exact( , &terrain.mips.map(|v| v as f32), &[mip_count as f32, 1.0, env_w as f32, env_h as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 42, 'exact( , &terrain.mips.map(|v| v as f32), &[mip_count as f32, 1.0, env_w as f32, env_h as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 43, 'exact( , &terrain.extra.map(|v| v as f32), &[desc.spp as f32, WELFORD_WINDOW as f32, 0.0, 0.0], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 44, 'exact( , &terrain.extra.map(|v| v as f32), &[desc.spp as f32, WELFORD_WINDOW as f32, 0.0, 0.0], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 45, 'exact( , &terrain.extra.map(|v| v as f32), &[desc.spp as f32, WELFORD_WINDOW as f32, 0.0, 0.0], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 46, 'check( , &accum_frames, frames as f32, frames as f32, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 47, 'check( , &accum_frames, frames as f32, frames as f32, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 48, '} observed.check_range( , , None, frames as f32, frames as f32, desc.min_frames.max(2) as f32, desc.max_frames as f32, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 49, '} observed.check_range( , , None, frames as f32, frames as f32, desc.min_frames.max(2) as f32, desc.max_frames as f32, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 50, '} observed.check_range( , , None, frames as f32, frames as f32, desc.min_frames.max(2) as f32, desc.max_frames as f32, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 51, '} observed.check_range( , , None, frames as f32, frames as f32, desc.min_frames.max(2) as f32, desc.max_frames as f32, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 52, 'observed.check_range( , , None, u32::from(convergence_valid) as f32, u32::from(convergence_valid) as f32, 1.0, 1.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 53, 'observed.check_range( , , None, u32::from(convergence_valid) as f32, u32::from(convergence_valid) as f32, 1.0, 1.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 54, 'observed.check_range( , , None, u32::from(finite_samples) as f32, u32::from(finite_samples) as f32, 1.0, 1.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 55, 'observed.check_range( , , None, u32::from(finite_samples) as f32, u32::from(finite_samples) as f32, 1.0, 1.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 56, 'for (name, values, lo, hi) in [ ( , valid .iter() .map(|r| r.sample.light_type as f32) .collect::<Vec<_>>(), 1.0, 1.0, ), ( , valid .iter() .map(|r| r.sample.light_index as f32) .collect::<Vec<_>>(), 0.0, 0.0, ), ( , valid.iter().map(|r| r.target_pdf).collect::<Vec<_>>(), 1.0, 1.0, ), ] { if !values.is_empty() { let (actual_lo, actual_hi) = finite_min_max(values.into_iter())'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 57, 'for (name, values, lo, hi) in [ ( , valid .iter() .map(|r| r.sample.light_type as f32) .collect::<Vec<_>>(), 1.0, 1.0, ), ( , valid .iter() .map(|r| r.sample.light_index as f32) .collect::<Vec<_>>(), 0.0, 0.0, ), ( , valid.iter().map(|r| r.target_pdf).collect::<Vec<_>>(), 1.0, 1.0, ), ] { if !values.is_empty() { let (actual_lo, actual_hi) = finite_min_max(values.into_iter())'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 58, 'observed.check_range( , , None, m_min as f32, m_max as f32, 0.0, 512.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 59, 'observed.check_range( , , None, m_min as f32, m_max as f32, 0.0, 512.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'render_terrain_reference_inner', 'as_f32', 1, 'width, height, frame_index: 0, aov_flags: 0xFF, cam_origin: desc.cam_origin, cam_fov_y: desc.fov_y_deg.to_radians(), cam_right: right.into(), cam_aspect: width as f32 / height as f32, cam_up: up.into(), cam_exposure: exposure, cam_forward: forward.into(), seed_hi: desc.seed, seed_lo: desc .seed .wrapping_mul(0x9E37_79B9) .wrapping_add(0x85EB_CA6B), _pad_end: [0'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'render_terrain_reference_inner', 'as_f32', 2, 'width, height, frame_index: 0, aov_flags: 0xFF, cam_origin: desc.cam_origin, cam_fov_y: desc.fov_y_deg.to_radians(), cam_right: right.into(), cam_aspect: width as f32 / height as f32, cam_up: up.into(), cam_exposure: exposure, cam_forward: forward.into(), seed_hi: desc.seed, seed_lo: desc .seed .wrapping_mul(0x9E37_79B9) .wrapping_add(0x85EB_CA6B), _pad_end: [0'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'render_terrain_reference_inner', 'as_f32', 3, 'let v = px[c] / frames as f32'),
    ),
    "removed_sites": (
        ('src/offscreen/adjudication_raster.rs', 'base_uniforms', 'as_f32', 1, 'cam_origin_fovy: [origin.x, origin.y, origin.z, desc.fov_y_rad()], cam_right_aspect: [right.x, right.y, right.z, aspect], cam_up_w: [up.x, up.y, up.z, rw as f32], cam_forward_h: [forward.x, forward.y, forward.z, rh as f32], sun_dir_intensity: [sun.x, sun.y, sun.z, desc.sun_intensity], sun_color_pad: [desc.sun_color[0], desc.sun_color[1], desc.sun_color[2], 0.0], environment: { let e = desc.environment_raw()'),
        ('src/offscreen/adjudication_raster.rs', 'base_uniforms', 'as_f32', 2, 'cam_origin_fovy: [origin.x, origin.y, origin.z, desc.fov_y_rad()], cam_right_aspect: [right.x, right.y, right.z, aspect], cam_up_w: [up.x, up.y, up.z, rw as f32], cam_forward_h: [forward.x, forward.y, forward.z, rh as f32], sun_dir_intensity: [sun.x, sun.y, sun.z, desc.sun_intensity], sun_color_pad: [desc.sun_color[0], desc.sun_color[1], desc.sun_color[2], 0.0], environment: { let e = desc.environment_raw()'),
        ('src/offscreen/adjudication_raster.rs', 'render_raster_reference_incremental', 'as_f32', 1, 'let aspect = width as f32 / height as f32'),
        ('src/offscreen/adjudication_raster.rs', 'render_raster_reference_incremental', 'as_f32', 2, 'let aspect = width as f32 / height as f32'),
        ('src/offscreen/adjudication_raster.rs', 'render_raster_reference_incremental', 'as_f32', 3, 'u.misc = [desc.plane_half_extent, i as f32, 1.0, 0.0]'),
        ('src/offscreen/adjudication_raster.rs', 'render_raster_reference_incremental', 'as_f32', 4, 'let o = (k as f32 + 0.5) / SSAA as f32 - 0.5'),
        ('src/offscreen/adjudication_raster.rs', 'render_raster_reference_incremental', 'as_f32', 5, 'let o = (k as f32 + 0.5) / SSAA as f32 - 0.5'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'record_runtime_contract', 'as_f32', 1, 'check( , &[base.width as f32], 8.0, 8.0)'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'record_runtime_contract', 'as_f32', 2, 'check( , &[base.height as f32], 8.0, 8.0)'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'record_runtime_contract', 'as_f32', 3, 'check( , &[0.0, frames.saturating_sub(1) as f32], 0.0, 3.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'record_runtime_contract', 'as_f32', 4, 'check( , &[ 0.0, (desc.width.max(desc.height).div_ceil(8) * 8 - 1) as f32, ], 0.0, 7.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'record_runtime_contract', 'as_f32', 5, 'check( , &[hybrid.traversal_mode as f32], 3.0, 3.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'record_runtime_contract', 'as_f32', 6, 'check( , &[hybrid.mesh_vertex_count as f32], 0.0, 0.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'record_runtime_contract', 'as_f32', 7, 'check( , &[hybrid.mesh_index_count as f32], 0.0, 0.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'record_runtime_contract', 'as_f32', 8, 'check( , &[lighting.shadows_enabled as f32], 1.0, 1.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'record_runtime_contract', 'as_f32', 9, 'check( , &terrain.dims.map(|value| value as f32), 3.0, 4.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'record_runtime_contract', 'as_f32', 10, 'check( , &terrain.mips.map(|value| value as f32), 0.0, 3.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'record_runtime_contract', 'as_f32', 11, 'check( , &terrain.extra.map(|value| value as f32), 0.0, 32.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'record_runtime_contract', 'as_f32', 12, 'check( , &[earth_curvature.enabled as f32], 0.0, 1.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'record_runtime_contract', 'as_f32', 13, 'observed.check_range( , , None, m_min as f32, m_max as f32, 0.0, 512.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'record_runtime_contract', 'as_f32', 14, 'observed.check_range( , , None, m_min as f32, m_max as f32, 0.0, 512.0, )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'render_terrain_reference', 'as_f32', 1, 'width, height, frame_index: 0, aov_flags: 0xFF, cam_origin: desc.cam_origin, cam_fov_y: desc.fov_y_deg.to_radians(), cam_right: right.into(), cam_aspect: width as f32 / height as f32, cam_up: up.into(), cam_exposure: exposure, cam_forward: forward.into(), seed_hi: desc.seed, seed_lo: desc.seed ^ 0x85EB_CA6B, _pad_end: [0'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'render_terrain_reference', 'as_f32', 2, 'width, height, frame_index: 0, aov_flags: 0xFF, cam_origin: desc.cam_origin, cam_fov_y: desc.fov_y_deg.to_radians(), cam_right: right.into(), cam_aspect: width as f32 / height as f32, cam_up: up.into(), cam_exposure: exposure, cam_forward: forward.into(), seed_hi: desc.seed, seed_lo: desc.seed ^ 0x85EB_CA6B, _pad_end: [0'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'render_terrain_reference', 'as_f32', 3, 'let n = n_window as f32'),
        ('src/verify/ir/expr.rs', 'eval_expr', 'as_f32', 1, 'Value::Float(Interval::constant(*value as f32))'),
    ),
}

# DIFFERENTIA (f06a026a) moves ae20a1e3 (1608) to da2fd15c (1643). Reviewed
# additions: inverse-solver loss and mean-radiance scalars, replicate ordinal/frame
# reciprocals, Adam cosine-decay and tail-average fractions, log-albedo
# means, pixel-centre bilinear resample/adjoint offsets over render and
# albedo-map texel grids, frame-uniform camera aspect, and albedo-map
# dimensions packed into the inverse parameter block. The six removals are
# runtime-contract rows rewritten to carry the terrain flag bits and the
# spectral reservoir channel. None stores absolute world coordinates or
# bypasses the camera Anchor.
REVIEWED_DIFFERENTIA_INVENTORY_TRANSITION = {
    "base_count": REVIEWED_PROMETHEUS_INVENTORY_TRANSITION["result_count"],
    "base_digest": REVIEWED_PROMETHEUS_INVENTORY_TRANSITION["result_digest"],
    "result_count": 1643,
    "result_digest": "6449dccf48eff56b5af8605d52f07a6469226eedbca796aea7887ddcca895d77",
    "added_sites": (
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 39, 'exact( , &terrain.mips.map(|v| v as f32), &[mip_count as f32, terrain_flags, env_w as f32, env_h as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 40, 'exact( , &terrain.mips.map(|v| v as f32), &[mip_count as f32, terrain_flags, env_w as f32, env_h as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 41, 'exact( , &terrain.mips.map(|v| v as f32), &[mip_count as f32, terrain_flags, env_w as f32, env_h as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 42, 'exact( , &terrain.mips.map(|v| v as f32), &[mip_count as f32, terrain_flags, env_w as f32, env_h as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 56, 'for (name, values, lo, hi) in [ ( , valid .iter() .map(|r| r.sample.light_type as f32) .collect::<Vec<_>>(), 1.0, 1.0, ), ( , valid .iter() .map(|r| r.sample.light_index as f32) .collect::<Vec<_>>(), 0.0, light_index_hi, ), ( , valid.iter().map(|r| r.target_pdf).collect::<Vec<_>>(), target_pdf_bounds.0, target_pdf_bounds.1, ), ] { if !values.is_empty() { let (actual_lo, actual_hi) = finite_min_max(values.into_iter())'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 57, 'for (name, values, lo, hi) in [ ( , valid .iter() .map(|r| r.sample.light_type as f32) .collect::<Vec<_>>(), 1.0, 1.0, ), ( , valid .iter() .map(|r| r.sample.light_index as f32) .collect::<Vec<_>>(), 0.0, light_index_hi, ), ( , valid.iter().map(|r| r.target_pdf).collect::<Vec<_>>(), target_pdf_bounds.0, target_pdf_bounds.1, ), ] { if !values.is_empty() { let (actual_lo, actual_hi) = finite_min_max(values.into_iter())'),
        ('src/path_tracing/inverse/mod.rs', '<module>', 'as_f32', 1, 'let inv_r = 1.0 / reps as f32'),
        ('src/path_tracing/inverse/mod.rs', '<module>', 'as_f32', 2, 'Ok((mean_loss as f32, d_albedo, scalars))'),
        ('src/path_tracing/inverse/mod.rs', '<module>', 'as_f32', 3, 'let frames = scene.frames.max(1) as f32'),
        ('src/path_tracing/inverse/mod.rs', '<module>', 'as_f32', 4, 'Ok(( rgba, [ (mean[0] / n) as f32, (mean[1] / n) as f32, (mean[2] / n) as f32, ], ))'),
        ('src/path_tracing/inverse/mod.rs', '<module>', 'as_f32', 5, 'Ok(( rgba, [ (mean[0] / n) as f32, (mean[1] / n) as f32, (mean[2] / n) as f32, ], ))'),
        ('src/path_tracing/inverse/mod.rs', '<module>', 'as_f32', 6, 'Ok(( rgba, [ (mean[0] / n) as f32, (mean[1] / n) as f32, (mean[2] / n) as f32, ], ))'),
        ('src/path_tracing/inverse/mod.rs', 'downsample3_adjoint', 'as_f32', 1, 'let tz = (iz as f32 + 0.5) * sh as f32 / dh as f32 - 0.5'),
        ('src/path_tracing/inverse/mod.rs', 'downsample3_adjoint', 'as_f32', 2, 'let tz = (iz as f32 + 0.5) * sh as f32 / dh as f32 - 0.5'),
        ('src/path_tracing/inverse/mod.rs', 'downsample3_adjoint', 'as_f32', 3, 'let tz = (iz as f32 + 0.5) * sh as f32 / dh as f32 - 0.5'),
        ('src/path_tracing/inverse/mod.rs', 'downsample3_adjoint', 'as_f32', 4, 'let fz = (tz - z0 as f32).clamp(0.0, 1.0)'),
        ('src/path_tracing/inverse/mod.rs', 'downsample3_adjoint', 'as_f32', 5, 'let tx = (ix as f32 + 0.5) * sw as f32 / dw as f32 - 0.5'),
        ('src/path_tracing/inverse/mod.rs', 'downsample3_adjoint', 'as_f32', 6, 'let tx = (ix as f32 + 0.5) * sw as f32 / dw as f32 - 0.5'),
        ('src/path_tracing/inverse/mod.rs', 'downsample3_adjoint', 'as_f32', 7, 'let tx = (ix as f32 + 0.5) * sw as f32 / dw as f32 - 0.5'),
        ('src/path_tracing/inverse/mod.rs', 'downsample3_adjoint', 'as_f32', 8, 'let fx = (tx - x0 as f32).clamp(0.0, 1.0)'),
        ('src/path_tracing/inverse/mod.rs', 'frame_uniforms', 'as_f32', 1, '0 }, cam_origin: desc.cam_origin, cam_fov_y: desc.fov_y_deg.to_radians(), cam_right: right.into(), cam_aspect: desc.width as f32 / desc.height as f32, cam_up: up.into(), cam_exposure: desc.exposure, cam_forward: forward.into(), seed_hi: seed, seed_lo: seed.wrapping_mul(0x9E37_79B9).wrapping_add(0x85EB_CA6B), _pad_end: [0'),
        ('src/path_tracing/inverse/mod.rs', 'frame_uniforms', 'as_f32', 2, '0 }, cam_origin: desc.cam_origin, cam_fov_y: desc.fov_y_deg.to_radians(), cam_right: right.into(), cam_aspect: desc.width as f32 / desc.height as f32, cam_up: up.into(), cam_exposure: desc.exposure, cam_forward: forward.into(), seed_hi: seed, seed_lo: seed.wrapping_mul(0x9E37_79B9).wrapping_add(0x85EB_CA6B), _pad_end: [0'),
        ('src/path_tracing/inverse/mod.rs', 'solve', 'as_f32', 1, 'let tail_from = ((desc.iters as f32) * 0.7) as u32'),
        ('src/path_tracing/inverse/mod.rs', 'solve', 'as_f32', 2, 'let m0 = log_alb.iter().copied().sum::<f32>() / log_alb.len() as f32'),
        ('src/path_tracing/inverse/mod.rs', 'solve', 'as_f32', 3, '} let cos_decay = 0.5 * (1.0 + (std::f32::consts::PI * it as f32 / desc.iters.max(1) as f32).cos())'),
        ('src/path_tracing/inverse/mod.rs', 'solve', 'as_f32', 4, '} let cos_decay = 0.5 * (1.0 + (std::f32::consts::PI * it as f32 / desc.iters.max(1) as f32).cos())'),
        ('src/path_tracing/inverse/mod.rs', 'solve', 'as_f32', 5, '*v = (m[i % 3] / nt) as f32'),
        ('src/path_tracing/inverse/mod.rs', 'solve', 'as_f32', 6, 'let inv_n = 1.0 / tail_n as f32'),
        ('src/path_tracing/inverse/mod.rs', 'upload_inv_params', 'as_f32', 1, 'gpu_params.rsv0[0] = 1.0 / reps.max(1) as f32'),
        ('src/path_tracing/inverse/mod.rs', 'upload_inv_params', 'as_f32', 2, 'gpu_params.rsv0[1] = rep_ord as f32'),
        ('src/path_tracing/inverse/mod.rs', 'upsample3', 'as_f32', 1, 'let tz = (iz as f32 + 0.5) * sh as f32 / dh as f32 - 0.5'),
        ('src/path_tracing/inverse/mod.rs', 'upsample3', 'as_f32', 2, 'let tz = (iz as f32 + 0.5) * sh as f32 / dh as f32 - 0.5'),
        ('src/path_tracing/inverse/mod.rs', 'upsample3', 'as_f32', 3, 'let tz = (iz as f32 + 0.5) * sh as f32 / dh as f32 - 0.5'),
        ('src/path_tracing/inverse/mod.rs', 'upsample3', 'as_f32', 4, 'let fz = (tz - z0 as f32).clamp(0.0, 1.0)'),
        ('src/path_tracing/inverse/mod.rs', 'upsample3', 'as_f32', 5, 'let tx = (ix as f32 + 0.5) * sw as f32 / dw as f32 - 0.5'),
        ('src/path_tracing/inverse/mod.rs', 'upsample3', 'as_f32', 6, 'let tx = (ix as f32 + 0.5) * sw as f32 / dw as f32 - 0.5'),
        ('src/path_tracing/inverse/mod.rs', 'upsample3', 'as_f32', 7, 'let tx = (ix as f32 + 0.5) * sw as f32 / dw as f32 - 0.5'),
        ('src/path_tracing/inverse/mod.rs', 'upsample3', 'as_f32', 8, 'let fx = (tx - x0 as f32).clamp(0.0, 1.0)'),
        ('src/path_tracing/inverse/params.rs', '<module>', 'as_f32', 1, 'dims: [ alb_dims.0, alb_dims.1, alb_dims.0 * alb_dims.1, frames.max(1), ], ctrl: [flags, frames.max(1).min(tile_size.max(1)), 0, 0], sunv: [sun_color[0], sun_color[1], sun_color[2], sun_intensity], fl: [ LOSS_STRUCT_W, SCORE_CLAMP, 1.0 / (pixel_count.max(1) as f32), 1.0 / ((frames.max(1) as f32) * (spp.max(1) as f32)), ], rsv0: [0.0'),
        ('src/path_tracing/inverse/params.rs', '<module>', 'as_f32', 2, 'dims: [ alb_dims.0, alb_dims.1, alb_dims.0 * alb_dims.1, frames.max(1), ], ctrl: [flags, frames.max(1).min(tile_size.max(1)), 0, 0], sunv: [sun_color[0], sun_color[1], sun_color[2], sun_intensity], fl: [ LOSS_STRUCT_W, SCORE_CLAMP, 1.0 / (pixel_count.max(1) as f32), 1.0 / ((frames.max(1) as f32) * (spp.max(1) as f32)), ], rsv0: [0.0'),
        ('src/path_tracing/inverse/params.rs', '<module>', 'as_f32', 3, 'dims: [ alb_dims.0, alb_dims.1, alb_dims.0 * alb_dims.1, frames.max(1), ], ctrl: [flags, frames.max(1).min(tile_size.max(1)), 0, 0], sunv: [sun_color[0], sun_color[1], sun_color[2], sun_intensity], fl: [ LOSS_STRUCT_W, SCORE_CLAMP, 1.0 / (pixel_count.max(1) as f32), 1.0 / ((frames.max(1) as f32) * (spp.max(1) as f32)), ], rsv0: [0.0'),
    ),
    "removed_sites": (
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 39, 'exact( , &terrain.mips.map(|v| v as f32), &[mip_count as f32, 1.0, env_w as f32, env_h as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 40, 'exact( , &terrain.mips.map(|v| v as f32), &[mip_count as f32, 1.0, env_w as f32, env_h as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 41, 'exact( , &terrain.mips.map(|v| v as f32), &[mip_count as f32, 1.0, env_w as f32, env_h as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 42, 'exact( , &terrain.mips.map(|v| v as f32), &[mip_count as f32, 1.0, env_w as f32, env_h as f32], )'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 56, 'for (name, values, lo, hi) in [ ( , valid .iter() .map(|r| r.sample.light_type as f32) .collect::<Vec<_>>(), 1.0, 1.0, ), ( , valid .iter() .map(|r| r.sample.light_index as f32) .collect::<Vec<_>>(), 0.0, 0.0, ), ( , valid.iter().map(|r| r.target_pdf).collect::<Vec<_>>(), 1.0, 1.0, ), ] { if !values.is_empty() { let (actual_lo, actual_hi) = finite_min_max(values.into_iter())'),
        ('src/path_tracing/hybrid_compute/render_terrain.rs', 'observe_runtime_contract', 'as_f32', 57, 'for (name, values, lo, hi) in [ ( , valid .iter() .map(|r| r.sample.light_type as f32) .collect::<Vec<_>>(), 1.0, 1.0, ), ( , valid .iter() .map(|r| r.sample.light_index as f32) .collect::<Vec<_>>(), 0.0, 0.0, ), ( , valid.iter().map(|r| r.target_pdf).collect::<Vec<_>>(), 1.0, 1.0, ), ] { if !values.is_empty() { let (actual_lo, actual_hi) = finite_min_max(values.into_iter())'),
    ),
}

REVIEWED_TESSELLA_INVENTORY_TRANSITION = {
    "base_count": 1821,
    "base_digest": "1b17f3f2ac765a98e747d2bc7ef067aa8fb746a5d2bcf693189586f9b5c1d0c8",
    "result_count": 1825,
    "result_digest": "0a99a0b7f915ca8c2650d33bf52f5ff7b6144748cb5ab778a54399b563077264",
    "added_sites": (
        ("src/terrain/clipmap/gpu_lod/tests.rs", "gpu_and_cpu_select_identical_tile_sets_for_1000_cameras", "as_f32", 1, "let min = Vec2::new(-1024.0 + x as f32 * 256.0, -1024.0 + y as f32 * 256.0)"),
        ("src/terrain/clipmap/gpu_lod/tests.rs", "gpu_and_cpu_select_identical_tile_sets_for_1000_cameras", "as_f32", 2, "let min = Vec2::new(-1024.0 + x as f32 * 256.0, -1024.0 + y as f32 * 256.0)"),
        ("src/terrain/clipmap/gpu_lod/tests.rs", "gpu_and_cpu_select_identical_tile_sets_for_1000_cameras", "as_f32", 3, "let angle = (state as f32 / u32::MAX as f32) * std::f32::consts::TAU"),
        ("src/terrain/clipmap/gpu_lod/tests.rs", "gpu_and_cpu_select_identical_tile_sets_for_1000_cameras", "as_f32", 4, "let angle = (state as f32 / u32::MAX as f32) * std::f32::consts::TAU"),
        ("src/terrain/clipmap/gpu_lod/tests.rs", "gpu_and_cpu_select_identical_tile_sets_for_1000_cameras", "as_f32", 5, "let radius = 900.0 + (state as f32 / u32::MAX as f32) * 900.0"),
        ("src/terrain/clipmap/gpu_lod/tests.rs", "gpu_and_cpu_select_identical_tile_sets_for_1000_cameras", "as_f32", 6, "let radius = 900.0 + (state as f32 / u32::MAX as f32) * 900.0"),
    ),
    "removed_sites": (
        ("src/terrain/renderer/visibility_buffer.rs", "<module>", "as_f32", 7, "} let point = glam::vec2(pixel.0 as f32 + 0.5, pixel.1 as f32 + 0.5)"),
        ("src/terrain/renderer/visibility_buffer.rs", "<module>", "as_f32", 8, "} let point = glam::vec2(pixel.0 as f32 + 0.5, pixel.1 as f32 + 0.5)"),
    ),
}

# Transitions reviewed after the db06b15f freeze, in merge order. Earlier
# records (TERMINUS reader, ANAMNESIS, HELIOS) describe that frozen tree; a
# site they recorded may only disappear or reappear through one of these or
# the intervening release ledger, which remains an immutable historical record.
LATER_REVIEWED_TRANSITIONS = (
    REVIEWED_PROMETHEUS_INVENTORY_TRANSITION,
    REVIEWED_DIFFERENTIA_INVENTORY_TRANSITION,
    REVIEWED_TESSELLA_INVENTORY_TRANSITION,
)


def _function_name(spans, position: int) -> str:
    return next(
        (name for start, end, name in spans if start <= position < end),
        "<module>",
    )


def _statement(text: str, position: int) -> str:
    start = max(text.rfind(";", 0, position), text.rfind("{", 0, position)) + 1
    end_candidates = [candidate for candidate in (text.find(";", position), text.find("}", position)) if candidate >= 0]
    end = min(end_candidates, default=min(len(text), position + 160))
    return re.sub(r"\s+", " ", text[start:end]).strip()


CONVERSION_PATTERNS = {
    "as_f32": re.compile(r"\bas\s+f32\b"),
    "as_vec": re.compile(r"\.\s*as_vec[234]\s*\(\s*\)"),
    "f64_helper": re.compile(
        r"\bfn\s+[A-Za-z_][A-Za-z0-9_]*\s*(?:<[^>{}]*>)?\s*\([^)]*(?:f64|DVec[234]|DMat[234])[^)]*\)\s*"
        r"(?:->\s*(?:f32|Vec[234]|\[\s*f32|Vec\s*<\s*f32))",
        re.S,
    ),
}


def _conversion_inventory_text(rel: str, raw: str, *, rust_lifetimes: bool = False):
    # Every conversion spells a float type, a vector return type or an as_vec call.
    if "f32" not in raw and "Vec" not in raw and "as_vec" not in raw:
        return []
    text = _remove_cfg_test_modules(raw, rust_lifetimes=rust_lifetimes)
    matches = []
    for operation, pattern in CONVERSION_PATTERNS.items():
        matches.extend((match.start(), operation) for match in pattern.finditer(text))
    if not matches:
        return []
    spans = _function_spans(text)
    counters = {}
    sites = []
    for position, operation in sorted(matches):
        function = _function_name(spans, position)
        key = (function, operation)
        counters[key] = counters.get(key, 0) + 1
        sites.append(
            (
                rel,
                function,
                operation,
                counters[key],
                _statement(text, position),
            )
        )
    return sites


@cache
def _complete_conversion_inventory():
    """Scan once per test module. Each transition still gets its own working list."""
    sites = []
    lifetime_aware = _ledger_data()["resurgam"]["lifetime_aware_files"]
    for path in sorted((ROOT / "src").rglob("*.rs")):
        rel = path.relative_to(ROOT).as_posix()
        sites.extend(_conversion_inventory_text(
            rel, path.read_text(encoding="utf-8"), rust_lifetimes=rel in lifetime_aware,
        ))
    return tuple(sites)


def teardown_module():
    # A later pytest run in this interpreter may inspect a different checkout.
    _complete_conversion_inventory.cache_clear()


def _current_production_inventory():
    """The scanned inventory, excluding the exact lossless DD split."""
    return [site for site in _complete_conversion_inventory() if site not in SANCTIONED_DD_SPLITS]


def _undo_alpha_inventory(sites):
    transition = _ledger_data()["alpha"]
    prior = _restore_file_inventories(sites, transition["files"], "ALPHA")
    assert (len(sites), _inventory_digest(sites)) == (
        transition["result_count"], transition["result_digest"],
    ), "ALPHA inventory drift"
    assert (len(prior), _inventory_digest(prior)) == (
        transition["base_count"], transition["base_digest"],
    ), "ALPHA base inventory drift"
    return prior


def _undo_vacuum_inventory(sites):
    transition = _ledger_data()["vacuum"]
    prior = _restore_file_inventories(sites, transition["files"], "VACUUM")
    assert (len(sites), _inventory_digest(sites)) == (
        transition["result_count"], transition["result_digest"],
    ), "VACUUM inventory drift"
    assert (len(prior), _inventory_digest(prior)) == (
        transition["base_count"], transition["base_digest"],
    ), "VACUUM base inventory drift"
    return prior


def _pre_resurgam_inventory(sites=None):
    sites = _main_production_inventory() if sites is None else sites
    transition = _ledger_data()["resurgam"]
    assert (len(sites), _inventory_digest(sites)) == (
        transition["result_count"], transition["result_digest"],
    ), "RESURGAM inventory drift"
    # Five existing sample and pixel conversions moved from the public wrapper
    # to the dispatch method. Preserve their order, statements and operations.
    return [
        (site[0], "render_aether_spectral_reference", *site[2:])
        if site[:2] == (
            "src/path_tracing/hybrid_compute/aether_reference.rs",
            "dispatch_aether_spectral_reference",
        ) else site
        for site in sites
    ]


def _pre_vacuum_inventory():
    return _undo_vacuum_inventory(
        _undo_alpha_inventory(_pre_resurgam_inventory(_main_production_inventory()))
    )


def _before_shared_terrain_lod(sites):
    change = _ledger_data()["terrain_shared_lod"]
    added = list(map(tuple, change["added"]))
    removed = list(map(tuple, change["removed_tail"]))
    camera, texture = added[0][0], removed[0][0]
    assert [s for s in sites if s[0] == camera] == added, "viewport casts changed"
    retained = [s for s in sites if s[0] == texture]
    assert _inventory_digest(retained) == change["retained_digest"], "texture casts changed"
    assert _inventory_digest(retained + removed) == change["prior_digest"]
    prior = [s for s in sites if s[0] != camera]
    end = prior.index(retained[-1]) + 1
    return prior[:end] + removed + prior[end:]


def _before_uniform_dimension_removal(sites):
    files = _ledger_data()["unused_terrain_uniform_dimensions"]["files"]
    return _restore_file_inventories(sites, files, "terrain uniform dimensions")


def _before_terrain_cleanup(sites):
    return _before_uniform_dimension_removal(_before_shared_terrain_lod(sites))


def _main_production_inventory():
    """Reconstruct the production inventory before the cleanup, raster and shadow changes."""
    sites = _before_terrain_cleanup(_current_production_inventory())
    sites = _pre_raster_inventory(sites)
    return _undo_studio_branch_transition(sites)


def _undo_littera_delivery(sites):
    transition = _ledger_data()["littera_delivery"]
    base = transition["base_rows_by_affected_path"]
    files = {
        path: {"base": base[path], "result": result}
        for path, result in transition["result_rows_by_affected_path"].items()
    }
    return _restore_file_inventories(sites, files, "LITTERA")


def _undo_registratio_transition(sites):
    transition = _ledger_data()["registratio"]
    return _restore_file_inventories(sites, transition["files"], "REGISTRATIO")


def _scanned_with_autochiron():
    sites = _undo_littera_delivery(_pre_vacuum_inventory())
    return _undo_registratio_transition(sites)


def _undo_autochiron_transition(sites):
    transition = _ledger_data()["autochiron"]
    added = set(map(tuple, transition["added"]))
    assert len(transition["added"]) == len(added) == 18
    assert transition["removed"] == []
    for site in added:
        assert sites.count(site) == 1, f"AUTOCHIRON conversion missing or duplicated: {site}"
    return [site for site in sites if site not in added]


def _scanned_conversion_inventory():
    """Restore the main inventory used by the historical freezes below."""
    return _undo_autochiron_transition(_scanned_with_autochiron())


def _undo_viewer_terrain_grid_axes_transition(sites):
    """Swap the per-axis grid mesh casts back to the square-grid trio.

    ``create_grid_mesh``'s sites are contiguous in scan order, so restoring
    the three removed sites in place reproduces the frozen whole-tree digest.
    """
    transition = _ledger_data()["viewer_terrain_grid_axes"]
    added = list(map(tuple, transition["added"]))
    removed = list(map(tuple, transition["removed"]))
    start = sites.index(added[0])
    assert sites[start:start + len(added)] == added, "grid mesh casts changed or moved"
    return sites[:start] + removed + sites[start + len(added):]


def _undo_viewer_terrain_clip_planes_transition(sites):
    """Drop the near-plane distance cast that ``clip_planes`` added."""
    transition = _ledger_data()["viewer_terrain_clip_planes"]
    added = list(map(tuple, transition["added"]))
    assert all(sites.count(site) == 1 for site in added), "clip_planes cast changed or moved"
    return [site for site in sites if site not in added]


def _grid_axes_conversion_inventory():
    """The scanned inventory as it stood after the grid-axes transition."""
    return _undo_viewer_terrain_clip_planes_transition(_scanned_conversion_inventory())


def _raw_conversion_inventory():
    """The production inventory every freeze below describes."""
    return _undo_viewer_terrain_grid_axes_transition(_grid_axes_conversion_inventory())


def _undo_splat_env_map_transition(sites):
    """Reverse the SPLAT-FUSED HDRI env-map additions.

    The four ``env_from_hdr_image`` sites are the newest transition in the
    ledger, stacked on top of every freeze the chain below reconstructs, so
    they come off before it runs.
    """
    transition = _ledger_data()["splat_fused_env_map"]
    added = set(map(tuple, transition["added"]))
    assert transition["removed"] == []
    assert len(added) == 4
    for site in added:
        assert sites.count(site) == 1, f"env-map conversion missing or duplicated: {site}"
    return [site for site in sites if site not in added]


def _raster_transitions():
    # These independent changes share the same parent and touch disjoint files.
    return {
        key: record for key, record in _ledger_data().items()
        if isinstance(record, dict) and record.get("raster_parent") == "terrain_shadow_relief_lut"
    }


def _pre_raster_inventory(sites):
    seen = set()
    for key, record in _raster_transitions().items():
        files = record["files"]
        assert files and record["review"]
        assert SANCTIONED not in files and seen.isdisjoint(files)
        seen.update(files)
        sites = _restore_file_inventories(sites, files, key)
    return sites


def _undo_studio_branch_transition(sites):
    """Restore the shadow caster's main-side inventory.

    The two grid dimension casts replace one fixed resolution cast in
    render.rs. The cascade split arithmetic is unchanged.
    """
    files = _ledger_data()["terrain_shadow_relief_lut"]["files"]
    by_file = {}
    for site in sites:
        by_file.setdefault(site[0], []).append(site)
    for rel, change in files.items():
        assert by_file.get(rel, []) == list(map(tuple, change["result"])), (
            f"studio branch inventory drift in {rel}")
        by_file[rel] = list(map(tuple, change["base"]))
    # Match the scanner's `sorted(Path)` file order, not plain string order.
    return [site for rel in sorted(by_file, key=Path) for site in by_file[rel]]


def conversion_inventory():
    """The chain's input: the inventory below the branch's own transition.

    Every `_undo_*` below reconstructs an earlier freeze, so the chain starts
    from the inventory those freezes describe — the additions this branch
    made on top of it are removed first, and are checked by
    ``test_terrain_shadow_relief_lut_is_reviewed_inventory_transition`` and
    ``test_splat_fused_env_map_inventory_transition_is_exact``.
    """
    return _undo_splat_env_map_transition(_raw_conversion_inventory())


def _inventory_digest(sites) -> str:
    payload = "\n".join("\t".join(map(str, site)) for site in sites)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _function_body(rel: str, function: str) -> str:
    text = _remove_cfg_test_modules(_read(rel))
    for start, end, name in _function_spans(text):
        if name == function:
            return text[start:end]
    raise AssertionError(f"missing function {rel}::{function}")



def _undo_viewport_resize_transition(sites):
    transition = _ledger_data()["viewer_viewport_resize"]
    added = set(map(tuple, transition["added"]))
    assert len(added) == 10
    assert transition["removed"] == []
    for site in added:
        assert sites.count(site) == 1, f"resize conversion missing or duplicated: {site}"
    restored = [site for site in sites if site not in added]
    assert (len(restored), _inventory_digest(restored)) == (
        transition["base_count"], transition["base_digest"],
    )
    return restored


def test_viewport_resize_inventory_transition_is_exact():
    transition = _ledger_data()["viewer_viewport_resize"]
    previous = _ledger_data()["texture_layout_stats"]
    assert transition["review"]
    assert (transition["base_count"], transition["base_digest"]) == (
        previous["result_count"], previous["result_digest"],
    )
    expected_added = [       (       'src/core/screen_space_effects/ssao/mod.rs',
                'install_resize',
                'as_f32',
                1,
                'self.settings.proj_scale *= prepared.height as f32 / self.height as '
                'f32'),
        (       'src/core/screen_space_effects/ssao/mod.rs',
                'install_resize',
                'as_f32',
                2,
                'self.settings.proj_scale *= prepared.height as f32 / self.height as '
                'f32'),
        (       'src/core/screen_space_effects/ssao/mod.rs',
                'install_resize',
                'as_f32',
                3,
                'self.settings.inv_resolution = [1.0 / self.width as f32, 1.0 / '
                'self.height as f32]'),
        (       'src/core/screen_space_effects/ssao/mod.rs',
                'install_resize',
                'as_f32',
                4,
                'self.settings.inv_resolution = [1.0 / self.width as f32, 1.0 / '
                'self.height as f32]'),
        (       'src/core/screen_space_effects/ssgi/resize.rs',
                'install_resize',
                'as_f32',
                1,
                'self.settings.inv_resolution = [1.0 / width as f32, 1.0 / height as '
                'f32]'),
        (       'src/core/screen_space_effects/ssgi/resize.rs',
                'install_resize',
                'as_f32',
                2,
                'self.settings.inv_resolution = [1.0 / width as f32, 1.0 / height as '
                'f32]'),
        (       'src/core/screen_space_effects/ssr/resize.rs',
                'install_resize',
                'as_f32',
                1,
                'self.settings.inv_resolution = [1.0 / self.width as f32, 1.0 / '
                'self.height as f32]'),
        (       'src/core/screen_space_effects/ssr/resize.rs',
                'install_resize',
                'as_f32',
                2,
                'self.settings.inv_resolution = [1.0 / self.width as f32, 1.0 / '
                'self.height as f32]'),
        (       'src/core/taa.rs',
                'install_resize',
                'as_f32',
                1,
                'self.settings.resolution = [self.width as f32, self.height as f32]'),
        (       'src/core/taa.rs',
                'install_resize',
                'as_f32',
                2,
                'self.settings.resolution = [self.width as f32, self.height as f32]')]
    assert list(map(tuple, transition["added"])) == expected_added
    sites = _undo_scene_pick_assembly_transition(_inventory_before_water_optics())
    assert (len(sites), _inventory_digest(sites)) == (
        transition["result_count"], transition["result_digest"],
    )
    assert (MAIN_FREEZE_COUNT, MAIN_FREEZE_SHA256) == (
        transition["result_count"], transition["result_digest"],
    )
    _undo_viewport_resize_transition(sites)
    # Every added operand comes from u32 viewport state, never a world pose.
    for rel in (
        "src/core/screen_space_effects/ssao/mod.rs",
        "src/core/screen_space_effects/ssgi/resize.rs",
        "src/core/screen_space_effects/ssr/resize.rs",
        "src/core/taa.rs",
    ):
        body = _function_body(rel, "install_resize")
        assert "width" in body and "height" in body
        assert not re.search(r"\b(?:f64|DVec[234]|DMat[234])\b", body)
def _undo_scene_pick_assembly_transition(sites):
    """Reverse only the two screen-coordinate casts moved with scene collection.

    Freeze hashes stay unchanged. Missing, duplicated or changed casts fail
    before any historical inventory is reconstructed.
    """
    old_context = (
        "} } if let Some(label_id) = self.label_manager.pick_at(x as f32, y as f32) { "
        "if let Some(label) = self.label_manager.get_label(label_id) { "
        "let mut attributes = std::collections::HashMap::new()"
    )
    new_context = (
        "let label_hit = self .label_manager "
        ".pick_at(screen_pos.0 as f32, screen_pos.1 as f32) "
        ".and_then(|id| self.label_manager.get_label(id))"
    )
    replacements = {
        ("src/viewer/input/scene_picking.rs", "collect_scene_picks", "as_f32", occurrence, new_context):
        ("src/viewer/input/viewer_input.rs", "pick_at_screen", "as_f32", occurrence, old_context)
        for occurrence in (1, 2)
    }
    for new, old in replacements.items():
        assert sites.count(new) == 1 and old not in sites
    # Retain the scanner's path-component order and source-occurrence order.
    # The moved casts preceded every other cast in viewer_input.rs.
    restored = [site for site in sites if site not in replacements]
    first_viewer_cast = next(
        index for index, site in enumerate(restored)
        if site[0] == "src/viewer/input/viewer_input.rs"
    )
    return (
        restored[:first_viewer_cast]
        + list(replacements.values())
        + restored[first_viewer_cast:]
    )


def _undo_texture_layout_stats_transition(sites):
    transition = _ledger_data()["texture_layout_stats"]
    old, = map(tuple, transition["removed"])
    new, = map(tuple, transition["added"])
    assert sites.count(new) == 1 and old not in sites
    return [old if site == new else site for site in sites]


def test_reviewed_texture_layout_stats_transition_is_exact():
    transition = _ledger_data()["texture_layout_stats"]
    previous = _ledger_data()["csm_layout_context"]
    assert (transition["base_count"], transition["base_digest"]) == (
        previous["result_count"], previous["result_digest"],
    )
    assert transition["review"]
    assert len(transition["removed"]) == len(transition["added"]) == 1
    old, = map(tuple, transition["removed"])
    new, = map(tuple, transition["added"])
    prefix = ("src/core/texture_format.rs", "calculate_compression_ratio", "as_f32", 1)
    assert old == (*prefix, "let rgba8_size = (w * h * 4) as f32")
    assert new == (*prefix,
        "let rgba8_size = crate::core::texture_layout::resident_2d_size(w, h, TextureFormat::Rgba8Unorm) as f32",
    )
    # The changed operand remains unsigned texture-size telemetry, not world data.
    assert re.search(
        r"^pub\(crate\) fn resident_2d_size\(width: u32, height: u32, "
        r"format: TextureFormat\) -> u64 \{",
        _read("src/core/texture_layout.rs"),
        re.M,
    )
    sites = _undo_viewport_resize_transition(
        _undo_scene_pick_assembly_transition(_inventory_before_water_optics())
    )
    assert (len(sites), _inventory_digest(sites)) == (
        transition["result_count"], transition["result_digest"],
    )
    viewport = _ledger_data()["viewer_viewport_resize"]
    assert (viewport["base_count"], viewport["base_digest"]) == (
        transition["result_count"], transition["result_digest"],
    )
    restored = _undo_texture_layout_stats_transition(sites)
    assert (len(restored), _inventory_digest(restored)) == (
        transition["base_count"], transition["base_digest"],
    )


def test_reviewed_csm_layout_context_transition_is_exact():
    transition = _ledger_data()["csm_layout_context"]
    sutura = _ledger_data()["sutura"]
    assert (transition["base_count"], transition["base_digest"]) == (
        sutura["result_count"], sutura["result_digest"],
    )
    assert transition["review"]
    assert len(transition["removed"]) == len(transition["added"]) == 1
    old, = map(tuple, transition["removed"])
    new, = map(tuple, transition["added"])
    assert old[:4] == new[:4] == (
        "src/core/shadow_mapping/system.rs", "update_uniforms", "as_f32", 1,
    )
    assert old[4].replace(
        "light_view: self.light_view_matrix.to_cols_array_2d()",
        "light_view: self.light_view_matrix.to_cols_array()",
    ) == new[4]
    sites = _undo_texture_layout_stats_transition(
        _undo_viewport_resize_transition(
            _undo_scene_pick_assembly_transition(_inventory_before_water_optics())
        )
    )
    assert sites.count(new) == 1 and old not in sites
    assert (len(sites), _inventory_digest(sites)) == (
        transition["result_count"], transition["result_digest"],
    )
    restored = [old if site == new else site for site in sites]
    assert (len(restored), _inventory_digest(restored)) == (
        transition["base_count"], transition["base_digest"],
    )

def test_exact_production_conversion_inventory_is_frozen():
    sites = conversion_inventory()
    digest = _inventory_digest(sites)
    assert (len(sites), digest) == (
        EXPECTED_CONVERSION_COUNT,
        EXPECTED_CONVERSION_SHA256,
    ), f"conversion inventory changed: count={len(sites)} sha256={digest}\n" + "\n".join(
        repr(site) for site in sites
    )


def test_all_required_rejecting_probes_change_the_inventory():
    probes = [
        "v as f32",
        "coords[0] as f32",
        "position.as_vec3()",
        "coords.map(|v| v as f32)",
        "point.to_array().map(|v| v as f32)",
        "fn narrow(v: f64) -> f32 { v as f32 }",
        "macro_rules! narrow { ($v:expr) => { $v as f32 } }",
        "fn bad(v: f64, origin: f64) -> f32 { v as f32 - origin as f32 }",
    ]
    for probe in probes:
        assert _conversion_inventory_text("probe.rs", probe), f"scanner missed {probe}"


def test_dd_encode_has_exactly_the_two_reviewed_split_casts():
    actual = {
        site
        for site in _complete_conversion_inventory()
        if site[0] == "src/core/dd.rs" and site[1] == "from_f64"
    }
    assert actual == SANCTIONED_DD_SPLITS


@lru_cache(maxsize=1)
def _parse_ledger(raw: bytes):
    import json

    return json.loads(raw.decode("utf-8"))


def _ledger_data():
    # Validate the current file, reusing only an identical parse within this test.
    ledger = _parse_ledger(LEDGER_PATH.read_bytes())
    assert ledger["schema"] == "forge3d.world_coord_f32_ledger/1"
    return ledger


def teardown_function():
    # The decoded ledger contains mutable lists and dicts. Never share them between tests.
    _parse_ledger.cache_clear()


def _ledger():
    return _ledger_data()["transitions"]


def test_reviewed_checked_reader_inventory_transition_is_exact():
    sites = conversion_inventory()
    assert REVIEWED_INVENTORY_TRANSITION["added"] in sites
    assert REVIEWED_INVENTORY_TRANSITION["removed"] not in sites


def test_reviewed_anamnesis_function_ownership_transition_is_exact():
    source = _read("src/offscreen/adjudication_raster.rs")
    assert "fn render_raster_reference_incremental" in source
    assert "render_raster_reference_incremental" in _function_body(
        "src/offscreen/adjudication_raster.rs", "render_raster_reference"
    )
    sites = conversion_inventory()
    transition = REVIEWED_ANAMNESIS_INVENTORY_TRANSITION
    for ordinal, statement in enumerate(transition["statements"], start=1):
        removed = (
            transition["path"],
            transition["removed_function"],
            "as_f32",
            ordinal,
            statement,
        )
        assert removed not in sites


def test_historical_transition_ledger_and_current_freeze_are_consistent():
    previous_count = REVIEWED_BASELINE_COUNT
    previous_digest = REVIEWED_BASELINE_SHA256
    assert LATER_REVIEWED_TRANSITIONS[-1] is REVIEWED_TESSELLA_INVENTORY_TRANSITION
    # The release ledger bridges the historical 1643-site endpoint to CHRONOS;
    # the final post-CHRONOS transition is checked separately below.
    for transition in LATER_REVIEWED_TRANSITIONS[:-1]:
        added = transition["added_sites"]
        removed = transition["removed_sites"]
        assert transition["base_count"] == previous_count
        assert transition["base_digest"] == previous_digest
        assert len(set(added)) == len(added) and len(set(removed)) == len(removed)
        assert not set(added) & set(removed)
        assert previous_count + len(added) - len(removed) == transition["result_count"]
        previous_count = transition["result_count"]
        previous_digest = transition["result_digest"]
    assert (previous_count, previous_digest) == (1643, "6449dccf48eff56b5af8605d52f07a6469226eedbca796aea7887ddcca895d77")
    current = REVIEWED_CURRENT_TREE
    release = _ledger_data()["release_1_39"]
    assert current["count"] == release["base_count"]
    assert current["digest"] == release["base_digest"]
    assert current["added_count"] - current["removed_count"] == current["count"] - current["base_count"]
    assert len(current["scopes"]) == 5


def test_mensura_historical_ledger_chain_is_exact():
    transitions = _ledger()
    assert (transitions[0]["base_count"], transitions[0]["base_digest"]) == (
        1327,
        "d6368abc90af4f03c5d1a9f573e4d9efebd38767d9927098cdcc418fb0e42817",
    )
    for previous, current in zip(transitions, transitions[1:]):
        assert (current["base_count"], current["base_digest"]) == (
            previous["result_count"],
            previous["result_digest"],
        ), current["name"]
    for transition in transitions:
        assert transition["review"], transition["name"]
        assert transition["result_count"] == (
            transition["base_count"] - len(transition["removed"]) + len(transition["added"])
        ), transition["name"]
    latest = transitions[-1]
    assert (latest["result_count"], latest["result_digest"]) == (
        MENSURA_RECORDED_COUNT,
        MENSURA_RECORDED_SHA256,
    )
    remaining = collections.Counter(conversion_inventory())
    for site in map(tuple, latest["added"]):
        assert remaining[site] > 0, f"recorded addition missing: {site}"
        remaining[site] -= 1
    current = set(conversion_inventory())
    for site in map(tuple, latest["removed"]):
        assert site not in current, f"recorded removal still present: {site}"


def test_mensura_main_integration_inventory_transition_is_exact():
    integration = _ledger_data()["main_integration"]
    current = REVIEWED_CURRENT_TREE
    assert (integration["base_count"], integration["base_digest"]) == (
        current["base_count"],
        current["base_digest"],
    )
    assert (integration["result_count"], integration["result_digest"]) == (
        current["count"],
        current["digest"],
    )
    assert integration["review"]
    added = list(map(tuple, integration["added"]))
    removed = list(map(tuple, integration["removed"]))
    assert len(added) == current["added_count"]
    assert len(removed) == current["removed_count"]
    assert len(set(added)) == len(added) and len(set(removed)) == len(removed)
    assert not set(added) & set(removed)
    assert integration["base_count"] + len(added) - len(removed) == current["count"]
    inventory = collections.Counter(conversion_inventory())
    for site in added:
        assert inventory[site] > 0, f"recorded addition missing: {site}"
        inventory[site] -= 1
    for site in removed:
        assert site not in inventory, f"recorded removal still present: {site}"


def test_release_1_39_inventory_transition_is_exact():
    release = _ledger_data()["release_1_39"]
    terrain = _ledger_data()["release_1_39_terrain"]
    assert (release["result_count"], release["result_digest"]) == (
        terrain["base_count"], terrain["base_digest"]
    )
    assert release["review"]
    added = list(map(tuple, release["added"]))
    removed = list(map(tuple, release["removed"]))
    assert len(set(added)) == len(added) and len(set(removed)) == len(removed)
    assert not set(added) & set(removed)
    assert release["base_count"] + len(added) - len(removed) == release["result_count"]
    current = collections.Counter(conversion_inventory())
    # Reconstruct the preceding #193 inventory while retaining #194's exact
    # replacement record and the independent final-tree freeze.
    for site in map(tuple, terrain["added"]):
        assert current[site] > 0
        current[site] -= 1
    for site in map(tuple, terrain["removed"]):
        assert current[site] == 0
        current[site] += 1
    for site in added:
        assert current[site] > 0, f"recorded addition missing: {site}"
        current[site] -= 1
    for site in removed:
        assert site not in current, f"recorded removal still present: {site}"


def test_release_1_39_terrain_inventory_transition_is_exact():
    transition = _ledger_data()["release_1_39_terrain"]
    chronos = _ledger_data()["release_1_40_chronos"]
    assert (transition["result_count"], transition["result_digest"]) == (
        chronos["base_count"], chronos["base_digest"]
    )
    assert transition["review"]
    added = list(map(tuple, transition["added"]))
    removed = list(map(tuple, transition["removed"]))
    assert len(set(added)) == len(added) and len(set(removed)) == len(removed)
    assert not set(added) & set(removed)
    assert transition["base_count"] + len(added) - len(removed) == transition["result_count"]
    # Reconstruct the #194 result inventory by undoing TESSELLA, SPLAT-FUSED
    # and 1.40 CHRONOS without changing any historical record.
    current = collections.Counter(conversion_inventory())
    tessella = REVIEWED_TESSELLA_INVENTORY_TRANSITION
    for site in tessella["added_sites"]:
        assert current[site] == 1
        current[site] -= 1
    for site in tessella["removed_sites"]:
        assert current[site] == 0
        current[site] += 1
    splat = _ledger_data()["splat_fused"]
    assert not splat["removed"]
    for site in map(tuple, splat["added"]):
        assert current[site] > 0
        current[site] -= 1
    for site in map(tuple, chronos["added"]):
        assert current[site] > 0
        current[site] -= 1
    for site in map(tuple, chronos["removed"]):
        assert current[site] == 0
        current[site] += 1
    for site in added:
        assert current[site] > 0, f"recorded addition missing: {site}"
    for site in removed:
        assert current[site] == 0, f"recorded removal still present: {site}"


def test_release_1_40_chronos_inventory_transition_is_exact():
    transition = _ledger_data()["release_1_40_chronos"]
    splat = _ledger_data()["splat_fused"]
    tessella = REVIEWED_TESSELLA_INVENTORY_TRANSITION
    assert (transition["result_count"], transition["result_digest"]) == (
        splat["base_count"], splat["base_digest"]
    ) == (tessella["base_count"], tessella["base_digest"])
    assert transition["review"]
    added = list(map(tuple, transition["added"]))
    removed = list(map(tuple, transition["removed"]))
    assert len(set(added)) == len(added) and len(set(removed)) == len(removed)
    assert not set(added) & set(removed)
    assert transition["base_count"] + len(added) - len(removed) == transition["result_count"]

    r2 = ("src/terrain/accumulation.rs", "generate_r2_sequence", "as_f32")
    assert removed == [
        (*r2, 1, "let x = ((n * alpha1) % 1.0) as f32"),
        (*r2, 2, "let y = ((n * alpha2) % 1.0) as f32"),
    ]
    sun = ("src/lighting/ephemeris.rs", "<module>", "as_f32")
    assert added == [
        (*sun, 4, "[x as f32, y as f32, z as f32]"),
        (*sun, 5, "[x as f32, y as f32, z as f32]"),
        (*sun, 6, "[x as f32, y as f32, z as f32]"),
        (*r2, 1, "let x = ((i as f64) * alpha1 + phase_x).fract() as f32"),
        (*r2, 2, "let y = ((i as f64) * alpha2 + phase_y).fract() as f32"),
    ]
    assert "fn to_scene_direction" in _read("src/lighting/ephemeris.rs")

    current = _undo_reviewed_transition(_reviewed_inventory(), _ledger_data()["nephele"])
    for site in added:
        assert current[site] > 0, f"recorded addition missing: {site}"
    for site in removed:
        assert current[site] == 0, f"recorded removal still present: {site}"


def test_tessella_inventory_transition_is_exact():
    transition = LATER_REVIEWED_TRANSITIONS[-1]
    assert transition is REVIEWED_TESSELLA_INVENTORY_TRANSITION
    chronos = _ledger_data()["release_1_40_chronos"]
    assert (transition["base_count"], transition["base_digest"]) == (
        chronos["result_count"], chronos["result_digest"]
    )
    assert (transition["result_count"], transition["result_digest"]) == (
        1825, "0a99a0b7f915ca8c2650d33bf52f5ff7b6144748cb5ab778a54399b563077264"
    )
    added = transition["added_sites"]
    removed = transition["removed_sites"]
    assert len(added) == len(set(added)) == 6
    assert len(removed) == len(set(removed)) == 2
    assert not set(added) & set(removed)
    assert transition["base_count"] + len(added) - len(removed) == transition["result_count"]
    assert {site[0] for site in added} == {"src/terrain/clipmap/gpu_lod/tests.rs"}
    assert {site[0] for site in removed} == {"src/terrain/renderer/visibility_buffer.rs"}
    current = collections.Counter(conversion_inventory())
    for site in added:
        assert current[site] == 1, f"recorded addition missing or duplicated: {site}"
    for site in removed:
        assert current[site] == 0, f"recorded removal still present: {site}"

def test_splat_fused_inventory_transition_is_exact():
    transition = _ledger_data()["splat_fused"]
    assert (transition["result_count"], transition["result_digest"]) == (
        1828, "ac609dda139040202a137f8cfb108e515247e9c8e5de2c92c921655208991adc"
    )
    assert transition["review"]
    added = list(map(tuple, transition["added"]))
    assert transition["removed"] == []
    assert len(set(added)) == len(added)
    assert transition["base_count"] + len(added) == transition["result_count"]

    assert [site[:4] for site in added] == [
        ("src/path_tracing/hybrid_compute/render_fused.rs", "<module>", "as_f32", 1),
        ("src/path_tracing/hybrid_compute/render_fused.rs", "render_fused_view", "as_f32", 1),
        ("src/splat/load.rs", "f32_from_f64_attribute", "as_f32", 1),
        ("src/splat/load.rs", "f32_from_f64_attribute", "f64_helper", 1),
        ("src/splat/mod.rs", "f32_from_u32", "as_f32", 1),
        ("src/splat/mod.rs", "f32_from_usize", "as_f32", 1),
        ("src/splat/stream.rs", "<module>", "f64_helper", 1),
    ]
    # Splat and LiDAR positions leave f64 through the typed Anchor exit only.
    assert "to_render_f32" in _read("src/splat/stream.rs")
    load = _read("src/splat/load.rs")
    assert "to_render_f32" in load
    for line in load.splitlines():
        if "f32_from_f64_attribute(" in line and "fn f32_from_f64_attribute" not in line:
            assert "position" not in line.lower(), line

    current = collections.Counter(conversion_inventory())
    for site in added:
        assert current[site] > 0, f"recorded addition missing: {site}"


def test_viewer_terrain_grid_axes_inventory_transition_is_exact():
    transition = _ledger_data()["viewer_terrain_grid_axes"]
    assert transition["review"]
    sites = _grid_axes_conversion_inventory()
    assert (len(sites), _inventory_digest(sites)) == (
        transition["result_count"], transition["result_digest"],
    )
    base = _undo_viewer_terrain_grid_axes_transition(sites)
    assert (len(base), _inventory_digest(base)) == (
        transition["base_count"], transition["base_digest"],
    )
    combined = _ledger_data()["nephele_splat_env_map_2026_10_30"]
    assert (transition["base_count"], transition["base_digest"]) == (
        combined["result_count"], combined["result_digest"],
    )
    added = list(map(tuple, transition["added"]))
    removed = list(map(tuple, transition["removed"]))
    assert (len(removed), len(added)) == (3, 4)
    assert transition["base_count"] - len(removed) + len(added) == transition["result_count"]
    # Mesh texture coordinates from integer vertex indices, never a world
    # position: positions still cross f64 -> f32 only through Anchor.
    for rel, fn, op, _occ, _stmt in removed + added:
        assert rel == "src/viewer/terrain/scene/terrain_load.rs"
        assert fn == "create_grid_mesh" and op == "as_f32"
    body = _function_body("src/viewer/terrain/scene/terrain_load.rs", "create_grid_mesh")
    assert "position" not in body.lower()
    assert "to_render_f32" not in body


def test_viewer_terrain_clip_planes_inventory_transition_is_exact():
    transition = _ledger_data()["viewer_terrain_clip_planes"]
    assert transition["review"]
    sites = _scanned_conversion_inventory()
    assert (len(sites), _inventory_digest(sites)) == (
        transition["result_count"], transition["result_digest"],
    )
    base = _undo_viewer_terrain_clip_planes_transition(sites)
    assert (len(base), _inventory_digest(base)) == (
        transition["base_count"], transition["base_digest"],
    )
    grid_axes = _ledger_data()["viewer_terrain_grid_axes"]
    assert (transition["base_count"], transition["base_digest"]) == (
        grid_axes["result_count"], grid_axes["result_digest"],
    )
    added = list(map(tuple, transition["added"]))
    assert (len(transition["removed"]), len(added)) == (0, 1)
    # One scalar: the eye-to-terrain distance narrowed to the f32 near plane.
    # No world position is narrowed here; positions still go through Anchor.
    [(rel, fn, op, _occ, stmt)] = added
    assert (rel, fn, op) == ("src/viewer/terrain/scene.rs", "clip_planes", "as_f32")
    assert "gap" in stmt
    body = _function_body("src/viewer/terrain/scene.rs", "clip_planes")
    assert "to_render_f32" not in body


def test_splat_fused_env_map_inventory_transition_is_exact():
    transition = _ledger_data()["splat_fused_env_map"]
    assert transition["review"]
    assert transition["removed"] == []
    # The base is the production inventory of the commit this branch was
    # rebased onto; the four HDRI env-map sites bridge it forward.
    # The merged tree carries these sites on top of the NEPHELE integration
    # freeze, so the whole-tree pair is locked by the combined record.
    combined = _ledger_data()["nephele_splat_env_map_2026_10_30"]
    assert combined["review"]
    # The studio branch's own relief-LUT increment sits on top of the combined
    # freeze; it comes off before the comparison (see `terrain_shadow_relief_lut`).
    sites = _raw_conversion_inventory()
    assert (len(sites), _inventory_digest(sites)) == (
        combined["result_count"], combined["result_digest"],
    )
    base = _undo_splat_env_map_transition(sites)
    assert (len(base), _inventory_digest(base)) == (
        combined["base_count"], combined["base_digest"],
    )
    assert (combined["base_count"], combined["base_digest"]) == (
        EXPECTED_CONVERSION_COUNT, EXPECTED_CONVERSION_SHA256,
    )
    # The pair above is measured in scan order, so its digests are not
    # numerically comparable with the chain's — and `base` holds the same 1861
    # sites as `concordia`'s result under a different digest. Normalised the
    # way the chain normalises, `base` must hash to that result exactly: this
    # is what makes "bridged onto main" a check rather than a claim.
    concordia = _ledger_data()["concordia"]
    normalised = _undo_p1_inventory_transitions(_integrated_main_inventory())
    assert len(normalised) == concordia["result_count"]
    assert _inventory_digest(normalised) == concordia["result_digest"]
    added = list(map(tuple, transition["added"]))
    assert len(added) == 4 and len(set(added)) == 4
    assert transition["base_count"] + len(added) == transition["result_count"]
    # Every site is an env_from_hdr_image radiance/texture narrowing, never a
    # world coordinate: positions still cross f64 -> f32 only through Anchor.
    for rel, fn, op, _occ, _stmt in added:
        assert rel == "src/path_tracing/hybrid_compute/render_fused.rs"
        assert fn == "env_from_hdr_image" and op == "as_f32"
    body = _function_body("src/path_tracing/hybrid_compute/render_fused.rs", "env_from_hdr_image")
    assert "position" not in body.lower()
    assert "anchor" not in body.lower()
    assert "to_render_f32" not in body

    current = collections.Counter(_raw_conversion_inventory())
    for site in added:
        assert current[site] > 0, f"recorded addition missing: {site}"


def test_shared_lod_casts_match_the_reviewed_transition():
    import pytest

    sites = _current_production_inventory()
    prior = _before_shared_terrain_lod(sites)
    assert len(prior) == len(sites) + 4
    for path in ("src/terrain/camera_mode.rs", "src/terrain/renderer/virtual_texture.rs"):
        cast = next(site for site in sites if site[0] == path)
        with pytest.raises(AssertionError, match="casts changed"):
            _before_shared_terrain_lod([*sites, cast])
        with pytest.raises(AssertionError, match="casts changed"):
            _before_shared_terrain_lod([site for site in sites if site != cast])


def test_unused_terrain_uniform_dimensions_are_absent():
    import pytest

    sites = _current_production_inventory()
    restored = _before_uniform_dimension_removal(sites)
    for path in ("src/terrain/renderer/aov.rs", "src/terrain/renderer/draw/mod.rs"):
        assert not any(site[0] == path for site in sites)
        casts = [site for site in restored if site[0] == path]
        assert len(casts) == 2
        with pytest.raises(AssertionError, match="terrain uniform dimensions drift"):
            _before_uniform_dimension_removal([*sites, casts[0]])


def _check_raster_digests(parent):
    import pytest

    records = _raster_transitions()
    assert records
    for key, record in records.items():
        # Replay just this change. Its full-tree digest stays fixed even if
        # another disjoint change lands against the same parent.
        forward = {}
        for path, change in record["files"].items():
            assert change["base"] != change["result"]
            for site in change["base"] + change["result"]:
                assert site[0] == path and site[2] == "as_f32"
            forward[path] = {"result": change["base"], "base": change["result"]}
        result = _restore_file_inventories(parent, forward, key)
        assert (len(result), _inventory_digest(result)) == (
            record["result_count"], record["result_digest"],
        )
        for change in record["files"].values():
            if not change["result"]:
                # When the last cast was removed, adding it back must still fail.
                with pytest.raises(AssertionError, match="drift"):
                    _restore_file_inventories(
                        [*result, tuple(change["base"][0])], record["files"], key,
                    )
                continue
            row = tuple(change["result"][0])
            i = result.index(row)
            for replacement in ([], [row, row], [(*row[:4], "unreviewed as f32")]):
                with pytest.raises(AssertionError, match="drift"):
                    _restore_file_inventories(
                        result[:i] + replacement + result[i + 1:], record["files"], key,
                    )


def test_terrain_shadow_relief_lut_is_reviewed_inventory_transition():
    """The studio branch's own increment, recorded and verified in both
    directions — nothing of it narrows a world position."""
    record = _ledger_data()["terrain_shadow_relief_lut"]
    assert record["review"]
    files = record["files"]
    # Only render.rs narrows anything: setup.rs keeps main's split arithmetic
    # (the scale-relative split experiment is out of this PR), so it is back to
    # its base inventory and is not part of this record.
    assert set(files) == {"src/terrain/renderer/shadows/render.rs"}
    sites = _pre_raster_inventory(_before_terrain_cleanup(_current_production_inventory()))
    _check_raster_digests(sites)
    assert (len(sites), _inventory_digest(sites)) == (
        record["result_count"], record["result_digest"],
    )
    # Undoing them restores the exact main-side inventory.
    base = _undo_studio_branch_transition(sites)
    assert (len(base), _inventory_digest(base)) == (
        record["base_count"], record["base_digest"],
    )
    # The restored base is the current main-side production inventory: the
    # RESURGAM record's result. The two records describe the same tree.
    resurgam = _ledger_data()["resurgam"]
    assert (record["base_count"], record["base_digest"]) == (
        resurgam["result_count"], resurgam["result_digest"],
    )
    # The lazy atlas binds the active renderer locally. Two existing
    # dimension casts change spelling only. Only grid dimensions add a cast.
    for rel, change in files.items():
        expected = [
            [*site[:4], site[4].replace("self.csm_renderer.", "csm.")]
            for site in change["base"][:-1]
        ]
        assert expected == change["result"][:-2]
        assert "SHADOW_GRID_RES as f32" in change["base"][-1][4]
        assert "grid_size.0 as f32" in change["result"][-2][4]
        assert "grid_size.1 as f32" in change["result"][-1][4]
        for site in change["result"]:
            assert site[0] == rel
            assert site[0] != SANCTIONED
    # A drifted site is rejected, not silently accepted.
    import pytest

    mutated = list(sites)
    recorded = {tuple(site) for change in files.values() for site in change["result"]}
    victim = next(i for i, site in enumerate(mutated) if tuple(site) in recorded)
    mutated[victim] = (*mutated[victim][:4], mutated[victim][4] + " unreviewed")
    with pytest.raises(AssertionError):
        _undo_studio_branch_transition(mutated)


def test_tessella_and_splat_combined_freeze_is_exact():
    tessella = REVIEWED_TESSELLA_INVENTORY_TRANSITION
    splat = _ledger_data()["splat_fused"]
    assert (tessella["base_count"], tessella["base_digest"]) == (
        splat["base_count"], splat["base_digest"]
    )
    tessella_added = set(tessella["added_sites"])
    tessella_removed = set(tessella["removed_sites"])
    splat_added = set(map(tuple, splat["added"]))
    assert len(splat_added) == 7 and not splat["removed"]
    assert not (tessella_added | tessella_removed) & splat_added
    assert _ledger_data()["sutura"]["base_count"] == (
        tessella["base_count"] + len(tessella_added) - len(tessella_removed)
        + len(splat_added)
    )
    current = collections.Counter(conversion_inventory())
    for site in tessella_added | splat_added:
        assert current[site] == 1, f"recorded addition missing or duplicated: {site}"
    for site in tessella_removed:
        assert current[site] == 0, f"recorded removal still present: {site}"


def test_mensura_transition_leaves_one_world_cast_in_the_typed_anchor_exit():
    latest = _ledger()[-1]
    assert latest["name"] == "MENSURA typed anchor exit"
    anchor_added = [site for site in latest["added"] if site[0] == SANCTIONED]
    assert anchor_added == [
        [
            SANCTIONED,
            "to_render_f32",
            "as_f32",
            1,
            "Vec3::from_array(rel.to_array().map(|component| component as f32))",
        ]
    ]
    removed_functions = {site[1] for site in latest["removed"] if site[0] == SANCTIONED}
    assert removed_functions == {
        "narrow",
        "to_render_vec3",
        "to_render_direction",
        "direction_to_render",
        "model_offset",
    }


def test_to_render_f32_is_the_only_world_conversion_implementation():
    anchor = _remove_cfg_test_modules(_read(SANCTIONED))
    assert len(re.findall(r"\bas\s+f32\b", anchor)) == 1
    crossing = re.sub(r"\s+", " ", _function_body(SANCTIONED, "to_render_f32"))
    assert "fn to_render_f32<C: CrsTag, E: EpochTag>(&self, p: Coord<C, E>) -> Vec3" in crossing
    assert "let rel = p.raw() - self.origin" in crossing
    assert len(re.findall(r"\bas\s+f32\b", crossing)) == 1

    assert not [site for site in _conversion_inventory_text(SANCTIONED, _read(SANCTIONED))
                if site[2] != "as_f32" or site[1] != "to_render_f32"]
    for removed in ("narrow", "to_render_vec3", "to_render_direction", "direction_to_render"):
        assert not re.search(rf"\bfn\s+{removed}\b", anchor), f"untyped route {removed} returned"

    for route in ("offset_to_render", "view_look_at", "model_offset"):
        body = _function_body(SANCTIONED, route)
        assert "self.to_render_f32(" in body or "Self::new().to_render_f32(" in body, route
        assert not re.search(r"\bas\s+f32\b", body), route
    offset = re.sub(r"\s+", " ", _function_body(SANCTIONED, "offset_to_render"))
    assert "offset: CoordOffset<C>" in offset


def test_anchor_dd_split_is_a_named_non_narrowing_crossing():
    body = re.sub(r"\s+", " ", _function_body(SANCTIONED, "to_dd"))
    assert "DDVec3::from_dvec3(p)" in body
    assert "Self::narrow(" not in body
    assert " as f32" not in body


def test_each_viewer_world_route_calls_its_active_anchor_in_the_same_function():
    routes = {
        ("src/viewer/viewer_types.rs", "view"): "self.anchor.view_look_at(",
        ("src/viewer/viewer_types.rs", "render_eye"): "self.anchor.to_render_f32(",
        ("src/viewer/render/main_loop/frame_anchor.rs", "anchored_object_model"): "frame.anchor.model_offset(",
        ("src/viewer/pointcloud/state.rs", "packed_point"): "anchor.to_render_f32(",
        ("src/viewer/terrain/vector_overlay.rs", "repack_source_vertices"): "anchor.to_render_f32(",
        ("src/labels/mod.rs", "update_with_camera_anchored"): "anchor.to_render_f32(",
        ("src/viewer/terrain/render/screen/setup.rs", "build_screen_render_state"): "frame.anchor.to_render_f32(",
        ("src/viewer/terrain/render/offscreen/setup.rs", "build_snapshot_render_state"): "frame.anchor.to_render_f32(",
        ("src/viewer/input/scene_picking.rs", "assemble_scene_picks"): ".to_world_from_render_f64(",
    }
    for (rel, function), required_call in routes.items():
        body = re.sub(r"\s+", "", _function_body(rel, function))
        normalized_call = re.sub(r"\s+", "", required_call)
        assert normalized_call in body, f"{rel}::{function} lacks {required_call}"


def test_cityjson_and_viewer_absolute_storage_types_are_explicitly_f64():
    assert "pub positions: Vec<f64>" in _read("src/import/cityjson/types.rs")
    assert "pub(crate) object_translation: glam::DVec3" in _read("src/viewer/viewer_struct.rs")
    assert "pub world_pos: DVec3" in _read("src/labels/types.rs")
    assert "pub position: DVec3" in _read("src/viewer/pointcloud/types.rs")


def test_public_camera_helper_preserves_earth_scale_offset():
    import numpy as np
    from forge3d import _forge3d

    local = np.asarray(
        _forge3d.camera_look_at((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    )
    earth = np.asarray(
        _forge3d.camera_look_at(
            (6_378_137.0, 2_000.0, -3_000.0),
            (6_378_147.0, 2_000.0, -3_000.0),
            (0.0, 1.0, 0.0),
        )
    )
    np.testing.assert_allclose(earth, local, rtol=0.0, atol=1e-6)


def _undo_reviewed_transition(current, transition):
    added = collections.Counter(map(tuple, transition["added"]))
    removed = collections.Counter(map(tuple, transition["removed"]))
    assert not (added & removed)
    for site, count in added.items():
        assert current[site] >= count, f"reviewed addition missing: {site}"
        current[site] -= count
    for site, count in removed.items():
        assert current[site] == 0, f"reviewed removal still present: {site}"
        current[site] += count
    return current


def _restore_file_inventories(sites, files, transition):
    """Restore a previous exact inventory from the scanned tree.

    Each changed file's ordered sites must match the result in the ledger. Keep
    the scanner's sorted-path order when replacing them with the base sites.
    """
    by_file = {}
    for site in sites:
        by_file.setdefault(site[0], []).append(site)
    for rel, change in files.items():
        assert by_file.get(rel, []) == list(map(tuple, change["result"])), f"{transition} drift in {rel}"
        by_file[rel] = list(map(tuple, change["base"]))
    # Match the scanner's `sorted(Path)` file order, not plain string order.
    return [site for rel in sorted(by_file, key=Path) for site in by_file[rel]]


def _undo_sync_side(sites, side):
    files = _ledger_data()["nephele_main_sync"][side]["files"]
    return _restore_file_inventories(sites, files, f"{side} sync")


def _main_side_inventory():
    return _undo_sync_side(_prior_release_inventory(), "main_side")


def _nephele_side_inventory():
    return _undo_sync_side(_prior_release_inventory(), "nephele_side")


def test_nephele_main_sync_restores_both_branch_inventories_exactly():
    record = _ledger_data()["nephele_main_sync"]
    assert record["review"].startswith("APPROVED by Milos")
    current = _prior_release_inventory()
    assert (len(current), _inventory_digest(current)) == (
        record["result_count"], record["result_digest"],
    ) == (PREVIOUS_INTEGRATION_COUNT, PREVIOUS_INTEGRATION_SHA256)
    for side in ("main_side", "nephele_side"):
        restored = _undo_sync_side(current, side)
        assert (len(restored), _inventory_digest(restored)) == (
            record[side]["base_count"], record[side]["base_digest"],
        )
        for change in record[side]["files"].values():
            added = collections.Counter(map(tuple, change["result"])) - collections.Counter(
                map(tuple, change["base"])
            )
            # No merged-in conversion narrows an absolute world coordinate.
            assert all(site[0] != SANCTIONED for site in added), added
    nephele = _ledger_data()["nephele_main_integration"]
    assert (record["nephele_side"]["base_count"], record["nephele_side"]["base_digest"]) == (
        nephele["result_count"], nephele["result_digest"],
    ) == (NEPHELE_FREEZE_COUNT, NEPHELE_FREEZE_SHA256)


def _reviewed_inventory():
    """Current inventory with the pending integration record undone."""
    return _undo_reviewed_transition(
        collections.Counter(_nephele_side_inventory()), _ledger_data()["nephele_main_integration"]
    )


def test_nephele_main_integration_record_reaches_the_current_freeze():
    transition = _ledger_data()["nephele_main_integration"]
    assert (transition["result_count"], transition["result_digest"]) == (
        NEPHELE_FREEZE_COUNT, NEPHELE_FREEZE_SHA256
    )
    assert transition["review"].startswith("APPROVED by Milos")
    added = collections.Counter(map(tuple, transition["added"]))
    removed = collections.Counter(map(tuple, transition["removed"]))
    assert sum(added.values()) - sum(removed.values()) == (
        transition["result_count"] - transition["base_count"]
    )
    # No recorded change narrows an absolute world coordinate.
    for site in added:
        assert site[0] != SANCTIONED, site
    reviewed = _reviewed_inventory()
    assert sum(reviewed.values()) == transition["base_count"]
    # The reviewed base is main 3a6ec9f8 plus the SPLAT-FUSED and NEPHELE records.
    splat = _ledger_data()["splat_fused"]
    nephele = _ledger_data()["nephele"]
    assert transition["base_count"] == (
        splat["result_count"] + nephele["result_count"] - nephele["base_count"]
    )


def test_nephele_reviewed_inventory_transition_is_exact():
    transition = _ledger_data()["nephele"]
    preceding = _ledger_data()["release_1_39_terrain"]
    assert (transition["base_count"], transition["base_digest"]) == (preceding["result_count"], preceding["result_digest"])
    assert (transition["result_count"], transition["result_digest"]) == (1878, "beeb7833b23e4ef857acdc0c56955c07ce8ba5e20a8f10b067bad23ad9ba5f1c")
    assert transition["review"]
    current = _undo_reviewed_transition(
        _undo_reviewed_transition(_reviewed_inventory(), _ledger_data()["splat_fused"]),
        _ledger_data()["release_1_40_chronos"],
    )
    added, removed = collections.Counter(map(tuple, transition["added"])), collections.Counter(map(tuple, transition["removed"]))
    assert not (added & removed)
    for site, count in added.items():
        assert current[site] >= count, f"NEPHELE addition missing: {site}"
        current[site] -= count
    for site, count in removed.items():
        assert current[site] == 0, f"NEPHELE removal still present: {site}"
        current[site] += count
    assert sum(current.values()) == transition["base_count"]


def test_sutura_screen_output_inventory_transition_is_exact():
    sutura = _ledger_data()["sutura"]
    assert (sutura["base_count"], sutura["base_digest"]) == (
        1832,
        "92a2b5e256294968b4a5340b1235973633e175d71c9de640b32421322f3f3245",
    )
    expected_added = [
        ("src/terrain/render_params/projection.rs", "<module>", "as_f32", 1,
         "*target = target.min(z as f32)"),
        ("src/terrain/render_params/py_api.rs", "<module>", "as_f32", 1,
         "projected[2] = f64::from(projected[2] as f32)"),
        ("src/terrain/render_params/py_api.rs", "unproject_terrain_depth", "as_f32", 1,
         "uv[[row, col, 0]] = (world.x / world.w / f64::from(self.terrain_span) + 0.5) as f32"),
        ("src/terrain/render_params/py_api.rs", "unproject_terrain_depth", "as_f32", 2,
         "uv[[row, col, 1]] = (world.y / world.w / f64::from(self.terrain_span) + 0.5) as f32"),
    ]
    assert list(map(tuple, sutura["added"])) == expected_added
    assert sutura["removed"] == []
    assert sutura["result_count"] == sutura["base_count"] + len(expected_added)
    csm = _ledger_data()["csm_layout_context"]
    assert (sutura["result_count"], sutura["result_digest"]) == (
        csm["base_count"], csm["base_digest"],
    )
    texture = _ledger_data()["texture_layout_stats"]
    assert (csm["result_count"], csm["result_digest"]) == (
        texture["base_count"], texture["base_digest"],
    )
    viewport = _ledger_data()["viewer_viewport_resize"]
    assert (texture["result_count"], texture["result_digest"]) == (
        viewport["base_count"], viewport["base_digest"],
    )
    assert (MAIN_FREEZE_COUNT, MAIN_FREEZE_SHA256) == (
        viewport["result_count"], viewport["result_digest"],
    )
    sites = _undo_texture_layout_stats_transition(
        _undo_viewport_resize_transition(
            _undo_scene_pick_assembly_transition(_inventory_before_water_optics())
        )
    )
    counts = collections.Counter(sites)
    for site in expected_added:
        assert counts[site] == 1, f"screen output addition missing or duplicated: {site}"
    # Reverse only the separately checked CSM context transition before
    # reconstructing the historical SUTURA input inventory.
    old_csm, = map(tuple, csm["removed"])
    new_csm, = map(tuple, csm["added"])
    sites = [old_csm if site == new_csm else site for site in sites]
    baseline = [site for site in sites if site not in expected_added]
    assert (len(baseline), _inventory_digest(baseline)) == (
        sutura["base_count"], sutura["base_digest"],
    )


def _sky_lighting_conversion_relocations():
    solar = (
        "let solar_direction = night::horizontal_direction( "
        "f64::from(sun.azimuth.value() as f32), "
        "f64::from(sun.altitude.value() as f32), ) .as_vec3() .to_array()"
    )
    moon = (
        "( night::horizontal_direction(moon.azimuth.value(), moon.altitude.value()) "
        ".as_vec3() .to_array(), night::normalized_moonlight( "
        "observation.moon_phase.phase_angle.value(), moon.altitude.value(), ), )"
    )
    owner = "src/viewer/sky_lighting.rs"
    previous = "src/viewer/state/viewer_helpers/core.rs"
    return {
        (owner, "observe", "as_f32", 1, solar): (
            previous,
            "sync_astro_observation",
            "as_f32",
            1,
            "let azimuth = sun.azimuth.value() as f32",
        ),
        (owner, "observe", "as_f32", 2, solar): (
            previous,
            "sync_astro_observation",
            "as_f32",
            2,
            "let elevation = sun.altitude.value() as f32",
        ),
        (owner, "observe", "as_vec", 1, solar): (
            previous,
            "sync_astro_observation",
            "as_vec",
            1,
            "self.sky_sun_direction_ws = crate::astro::night::horizontal_direction(f64::from(azimuth), f64::from(elevation)) .as_vec3() .to_array()",
        ),
        (owner, "observe", "as_vec", 2, moon): (
            previous,
            "sync_astro_observation",
            "as_vec",
            2,
            "self.lit_sun_direction_ws = crate::astro::night::horizontal_direction( moon.azimuth.value(), moon.altitude.value(), ) .as_vec3() .to_array()",
        ),
    }


def _undo_sky_lighting_transition(sites):
    """Re-own four existing angle/unit-direction sites, preserving every freeze.

    No conversion is excluded or added. The raw scanner is unchanged; missing,
    duplicated, altered or additional owner conversions fail before restoring
    the historical source order. Absolute world positions are not involved.
    """
    replacements = _sky_lighting_conversion_relocations()
    owner_sites = [site for site in sites if site[0] == "src/viewer/sky_lighting.rs"]
    assert owner_sites == list(replacements)
    for new, old in replacements.items():
        assert sites.count(new) == 1 and old not in sites
    restored = [site for site in sites if site not in replacements]
    # These four casts followed both existing lit-uniform enum casts in core.rs.
    anchor = [
        index
        for index, site in enumerate(restored)
        if site[:4]
        == (
            "src/viewer/state/viewer_helpers/core.rs",
            "update_lit_uniform",
            "as_f32",
            2,
        )
    ]
    assert len(anchor) == 1
    index = anchor[0] + 1
    return restored[:index] + list(replacements.values()) + restored[index:]


def test_sky_lighting_relocation_is_exact_and_preserves_inventory_size():
    import pytest

    sites = _main_side_inventory()
    restored = _undo_sky_lighting_transition(sites)
    assert len(restored) == len(sites)
    added = collections.Counter(sites) - collections.Counter(restored)
    removed = collections.Counter(restored) - collections.Counter(sites)
    replacements = _sky_lighting_conversion_relocations()
    assert added == collections.Counter(replacements.keys())
    assert removed == collections.Counter(replacements.values())

    # Mutate the same valid inventory so a missing anchor cannot satisfy
    # these negative controls before the changed conversion is examined.
    first = next(iter(replacements))
    index = sites.index(first)
    missing = sites[:index] + sites[index + 1:]
    changed = (*first[:4], "changed conversion")
    extra = (
        "src/viewer/sky_lighting.rs",
        "observe",
        "as_f32",
        3,
        "world_position.x as f32",
    )
    for mutated in (
        missing,
        sites + [first],
        sites[:index] + [changed] + sites[index + 1:],
        sites + [extra],
    ):
        with pytest.raises(AssertionError):
            _undo_sky_lighting_transition(mutated)


def _undo_p1_inventory_transitions(sites):
    """Reverse only the owner-reviewed, exact per-file P1 conversion records."""
    import json

    by_path = collections.defaultdict(list)
    for site in sites:
        by_path[site[0]].append(site)
    for path in sorted((ROOT / "tests/data/world_coord_f32_p1").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        for rel, transition in record["files"].items():
            expected = list(map(tuple, transition["after"]))
            assert by_path[rel] == expected, f"unreviewed P1 conversion change: {rel}"
            by_path[rel] = list(map(tuple, transition["before"]))
    return [site for file_sites in by_path.values() for site in file_sites]


def test_p1_inventory_rejects_missing_duplicate_changed_and_extra_sites():
    import json
    import pytest

    sites = _main_side_inventory()
    for path in sorted((ROOT / "tests/data/world_coord_f32_p1").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        for rel, transition in record["files"].items():
            first = tuple(transition["after"][0])
            index = sites.index(first)
            changed = (*first[:4], "unreviewed world-position cast")
            for mutated in (sites[:index] + sites[index + 1:],
                            sites[:index] + [first] + sites[index:],
                            sites[:index] + [changed] + sites[index + 1:],
                            sites + [changed]):
                with pytest.raises(AssertionError):
                    _undo_p1_inventory_transitions(mutated)


def _inventory_before_water_optics():
    """Check both approved branch inventories without replacing either freeze.

    The chain starts from `conversion_inventory()`, which already has the
    SPLAT-FUSED HDRI env-map additions removed, so this helper sees exactly
    the production inventory main's freezes describe. The four env-map sites
    are locked separately by
    ``test_splat_fused_env_map_inventory_transition_is_exact``.
    """
    water = _ledger_data()["water_optics"]
    viewport = _ledger_data()["viewer_viewport_resize"]
    sites = _undo_sky_lighting_transition(_undo_p1_inventory_transitions(_main_side_inventory()))
    normalized = _undo_scene_pick_assembly_transition(sites)
    water_added = set(map(tuple, water["added"]))
    viewport_added = set(map(tuple, viewport["added"]))
    assert len(water_added) == 10 and water["removed"] == []
    assert len(viewport_added) == 10 and viewport["removed"] == []
    assert water_added.isdisjoint(viewport_added)
    for site in water_added | viewport_added:
        assert normalized.count(site) == 1, f"reviewed conversion missing or duplicated: {site}"
    historical_water = [site for site in normalized if site not in viewport_added]
    assert (len(historical_water), _inventory_digest(historical_water)) == (
        water["result_count"], water["result_digest"],
    )
    baseline = [site for site in sites if site not in water_added]
    normalized_main = _undo_scene_pick_assembly_transition(baseline)
    assert (len(normalized_main), _inventory_digest(normalized_main)) == (
        MAIN_FREEZE_COUNT, MAIN_FREEZE_SHA256,
    )
    return baseline


def test_water_optics_inventory_transition_is_exact():
    transition = _ledger_data()["water_optics"]
    texture = _ledger_data()["texture_layout_stats"]
    assert transition["review"]
    assert (transition["base_count"], transition["base_digest"]) == (
        texture["result_count"], texture["result_digest"],
    )
    assert (transition["result_count"], transition["result_digest"]) == (
        1846, 'f833522fa331012743ce728548a7f63fb114335de11c2aab7985c90ab9192a62',
    )
    expected_added = [
        [
            'src/terrain/renderer/water_reflection/surface.rs',
            'upload_water_surface',
            'as_f32',
            1,
            'n.map(|v| (f64::from(v) / length) as f32)',
        ],
        [
            'src/terrain/renderer/water_reflection/surface.rs',
            'upload_water_surface',
            'as_f32',
            2,
            '[n.x as f32, n.y as f32, n.z as f32]',
        ],
        [
            'src/terrain/renderer/water_reflection/surface.rs',
            'upload_water_surface',
            'as_f32',
            3,
            '[n.x as f32, n.y as f32, n.z as f32]',
        ],
        [
            'src/terrain/renderer/water_reflection/surface.rs',
            'upload_water_surface',
            'as_f32',
            4,
            '[n.x as f32, n.y as f32, n.z as f32]',
        ],
        [
            'src/terrain/renderer/water_reflection/surface.rs',
            'upload_water_surface',
            'as_f32',
            5,
            'let encoded = [ (f64::from(n[0]) / divisor) as f32, (f64::from(n[1]) / divisor) as f32, ]',
        ],
        [
            'src/terrain/renderer/water_reflection/surface.rs',
            'upload_water_surface',
            'as_f32',
            6,
            'let encoded = [ (f64::from(n[0]) / divisor) as f32, (f64::from(n[1]) / divisor) as f32, ]',
        ],
        [
            'src/terrain/renderer/water_reflection/uniforms.rs',
            'with_optics',
            'as_f32',
            1,
            'self.optics = [ u8::from(optics.physical) as f32, u8::from(optics.surface_height.is_some()) as f32, u8::from(optics.color.is_some()) as f32, optics.roughness, ]',
        ],
        [
            'src/terrain/renderer/water_reflection/uniforms.rs',
            'with_optics',
            'as_f32',
            2,
            'self.optics = [ u8::from(optics.physical) as f32, u8::from(optics.surface_height.is_some()) as f32, u8::from(optics.color.is_some()) as f32, optics.roughness, ]',
        ],
        [
            'src/terrain/renderer/water_reflection/uniforms.rs',
            'with_optics',
            'as_f32',
            3,
            'self.optics = [ u8::from(optics.physical) as f32, u8::from(optics.surface_height.is_some()) as f32, u8::from(optics.color.is_some()) as f32, optics.roughness, ]',
        ],
        [
            'src/terrain/renderer/water_reflection/uniforms.rs',
            'with_optics',
            'as_f32',
            4,
            'self.water_color = [ color[0], color[1], color[2], u8::from(optics.surface_height.is_some() || optics.surface_normals.is_some()) as f32, ]',
        ],
    ]
    assert transition["added"] == expected_added
    assert transition["removed"] == []
    assert transition["result_count"] == transition["base_count"] + len(expected_added)
    _inventory_before_water_optics()

def _undo_concordia_transition(sites):
    """Restore the approved parent inventory without changing historical freezes."""
    transition = _ledger_data()["concordia"]
    added = list(map(tuple, transition["added"]))
    removed = list(map(tuple, transition["removed"]))
    assert (len(sites), _inventory_digest(sites)) == (
        transition["result_count"], transition["result_digest"],
    )
    assert len(set(added)) == len(added) == 19
    assert len(set(removed)) == len(removed) == 14
    for site in added:
        assert sites.count(site) == 1, f"CONCORDIA conversion missing or duplicated: {site}"
    assert not set(removed).intersection(sites)
    new_viewport = {site for site in added if site[0] == "src/terrain/renderer/interactive.rs"}
    assert len(new_viewport) == 5
    relocated = [site for site in added if site not in new_viewport]
    replacements = dict(zip(relocated, removed))
    restored = [replacements.get(site, site) for site in sites if site not in new_viewport]
    assert (len(restored), _inventory_digest(restored)) == (
        transition["base_count"], transition["base_digest"],
    )
    return restored


def test_concordia_inventory_transition_is_exact():
    transition = _ledger_data()["concordia"]
    assert transition["review"]
    assert transition["source_commit"] == "3c6b5665ae827f25698fe350929444461d4164ae"
    assert (transition["base_count"], transition["base_digest"]) == (
        1856, "bd31cb70466826afdfb900d4fb492895aa68d297727f0084a95ab1722c52d9de",
    )
    assert (transition["result_count"], transition["result_digest"]) == (
        1861, "2adcb38b0fc9c8883ae174c2f4cd17e6f00aa08fc8614cfd21d743feeb012e89",
    )
    sites = _undo_p1_inventory_transitions(_integrated_main_inventory())
    restored = _undo_concordia_transition(sites)
    assert collections.Counter(sites) - collections.Counter(restored) == collections.Counter(
        map(tuple, transition["added"])
    )
    assert collections.Counter(restored) - collections.Counter(sites) == collections.Counter(
        map(tuple, transition["removed"])
    )
    body = _function_body("src/terrain/renderer/interactive.rs", "new")
    assert "let (width, height) = params.size_px;" in body
    assert "pub size_px: (u32, u32)" in _read("src/terrain/render_params/core.rs")
    assert not re.search(r"\b(?:f64|DVec[234]|DMat[234])\b", body)
    _inventory_before_water_optics()


def test_concordia_transition_rejects_missing_duplicate_changed_and_extra_sites():
    import pytest

    sites = _undo_p1_inventory_transitions(_integrated_main_inventory())
    transition = _ledger_data()["concordia"]
    for site in map(tuple, transition["added"]):
        index = sites.index(site)
        missing = sites[:index] + sites[index + 1:]
        changed = sites[:index] + [(*site[:4], "world_position.x as f32")] + sites[index + 1:]
        for mutated in (missing, sites + [site], changed):
            with pytest.raises(AssertionError):
                _undo_concordia_transition(mutated)
    with pytest.raises(AssertionError):
        _undo_concordia_transition(sites + [(
            "src/terrain/renderer/interactive.rs", "new", "as_f32", 4,
            "world_position.x as f32",
        )])





def _undo_latest_main_integration(sites, side):
    record = _ledger_data()["nephele_main_2026_10_23"]
    assert (len(sites), _inventory_digest(sites)) == (
        record["result_count"], record["result_digest"],
    )
    by_file = {}
    for site in sites:
        by_file.setdefault(site[0], []).append(site)
    for path, change in record[side]["files"].items():
        assert by_file.get(path, []) == list(map(tuple, change["result"])), path
        by_file[path] = list(map(tuple, change["base"]))
    restored = [s for p in sorted(by_file, key=Path) for s in by_file[p]]
    assert (len(restored), _inventory_digest(restored)) == (
        record[side]["base_count"], record[side]["base_digest"],
    )
    return restored


def _prior_release_inventory():
    return _undo_latest_main_integration(conversion_inventory(), "release_side")


def _integrated_main_inventory():
    return _undo_latest_main_integration(conversion_inventory(), "main_side")


def test_latest_main_integration_restores_both_exact_parent_inventories():
    record = _ledger_data()["nephele_main_2026_10_23"]
    assert record["review"]
    sites = conversion_inventory()
    for side in ("release_side", "main_side"):
        restored = _undo_latest_main_integration(sites, side)
        added = collections.Counter(sites) - collections.Counter(restored)
        assert all(site[0] != SANCTIONED for site in added), added
    assert (len(sites), _inventory_digest(sites)) == (
        EXPECTED_CONVERSION_COUNT, EXPECTED_CONVERSION_SHA256,
    )


def test_latest_main_integration_rejects_missing_duplicate_changed_and_extra_sites():
    import pytest
    sites = conversion_inventory()
    record = _ledger_data()["nephele_main_2026_10_23"]
    for side in ("release_side", "main_side"):
        for path, change in record[side]["files"].items():
            if not change["result"]:
                continue
            first = tuple(change["result"][0])
            i = sites.index(first)
            changed = (*first[:4], "unreviewed world-position cast")
            for mutated in (sites[:i] + sites[i+1:], sites + [first],
                            sites[:i] + [changed] + sites[i+1:], sites + [changed]):
                with pytest.raises(AssertionError):
                    _undo_latest_main_integration(mutated, side)


def test_autochiron_inventory_transition_is_exact():
    ledger = _ledger_data()
    approved = ledger["autochiron"]
    assert approved["review"]
    assert (approved["base_count"], approved["base_digest"]) == (
        1832, "757d9c40e9f4dde8935f45dd6bab69b81c6d82f8d51dfc327c06fd7e21de01f9",
    )
    assert (approved["result_count"], approved["result_digest"]) == (
        1850, "9e7a23747ae95ed6d259bf6d387a3bfb7e7eefdbb38671fe1ad7f87d9e587087",
    )

    transition = ledger["autochiron_main_integration"]
    main = ledger["viewer_terrain_clip_planes"]
    assert (transition["base_count"], transition["base_digest"]) == (
        main["result_count"], main["result_digest"],
    )
    sites = _scanned_with_autochiron()
    assert (len(sites), _inventory_digest(sites)) == (
        transition["result_count"], transition["result_digest"],
    )
    base = _undo_autochiron_transition(sites)
    assert (len(base), _inventory_digest(base)) == (
        transition["base_count"], transition["base_digest"],
    )


def test_registratio_inventory_transition_is_exact():
    ledger = _ledger_data()
    transition = ledger["registratio"]
    previous = ledger["autochiron_main_integration"]
    assert transition["review"].startswith("APPROVED by Milos")
    assert (transition["base_count"], transition["base_digest"]) == (
        previous["result_count"], previous["result_digest"],
    )
    sites = _undo_littera_delivery(_pre_vacuum_inventory())
    assert (len(sites), _inventory_digest(sites)) == (
        transition["result_count"], transition["result_digest"],
    )
    restored = _undo_registratio_transition(sites)
    assert (len(restored), _inventory_digest(restored)) == (
        transition["base_count"], transition["base_digest"],
    )


def test_littera_delivery_transition_is_exact():
    transition = _ledger_data()["littera_delivery"]
    sites = _undo_registratio_transition(_pre_vacuum_inventory())
    sites = _undo_autochiron_transition(sites)
    assert (len(sites), _inventory_digest(sites)) == (
        transition["raw_candidate_count"], transition["raw_candidate_digest"],
    )
    restored = _undo_littera_delivery(sites)
    assert (len(restored), _inventory_digest(restored)) == (
        transition["raw_base_count"], transition["raw_base_digest"],
    )


def test_nested_and_incomplete_blocks_preserve_offsets():
    tests = "#[cfg(test)] mod tests { fn ignored() { if true {} } }"
    first = "fn one() { if true { loop { break; } } }"
    last = "fn two() { let x = 1u32 as f32;"
    raw = first + tests + last
    text = _remove_cfg_test_modules(raw)
    assert text == first + " " * len(tests) + last
    assert _function_spans(text) == [
        (0, len(first), "one"),
        (len(first + tests), len(raw), "two"),
    ]
    assert _remove_cfg_test_modules(first + tests[:-1] + last) == first + " " * len(tests[:-1] + last)


def test_each_conversion_can_be_the_only_match_in_a_file():
    for raw, operation in [
        ("fn f() { let x = 1u32 as f32; }", "as_f32"),
        ("fn f() { let x = position.as_vec3(); }", "as_vec"),
        ("fn f(x: f64) -> Vec3 { todo!() }", "f64_helper"),
    ]:
        [site] = _conversion_inventory_text("probe.rs", raw)
        assert site[:4] == ("probe.rs", "f", operation, 1)


def test_rust_lifetimes_do_not_hide_conversions_between_signatures():
    source = r"""
        fn sample(value: Sample<'_>) -> f32 {
            let delimiter = '}';
            let escaped = '\u{27}';
            value.count as f32
        }
        fn next<'a>(value: &'a f32) -> f32 { *value }
    """
    sites = _conversion_inventory_text("source.rs", source, rust_lifetimes=True)
    assert sites == [("source.rs", "sample", "as_f32", 1, "value.count as f32")]


def test_msdf_lifetimes_do_not_hide_new_narrowing_casts():
    lifetime_aware = _ledger_data()["resurgam"]["lifetime_aware_files"]
    cases = (
        ("distance", "sample_clashes"),
        ("bounds", "edge_blocks"),
        ("atlas", "field"),
    )
    for module, function in cases:
        path = f"src/labels/msdf/{module}.rs"
        source = _read(path)
        # Inject within the body after the signature's anonymous lifetime.
        signature = source.index(f"fn {function}(")
        start = source.index("{", signature) + 1
        assert "'_" in source[signature:start]
        mutated = source[:start] + "\n    let _probe = narrowing_probe as f32;" + source[start:]
        settings = {"rust_lifetimes": path in lifetime_aware}
        before = _conversion_inventory_text(path, source, **settings)
        after = _conversion_inventory_text(path, mutated, **settings)
        assert not any("narrowing_probe" in site[4] for site in before)
        detected = [site for site in after if site[2] == "as_f32" and "narrowing_probe" in site[4]]
        assert len(detected) == 1, path


def test_vacuum_inventory_transition_rejects_unreviewed_sites():
    import pytest

    sites = _undo_alpha_inventory(_pre_resurgam_inventory(_main_production_inventory()))
    _undo_vacuum_inventory(sites)
    changed = "src/terrain/masked_height.rs"
    index = next(i for i, site in enumerate(sites) if site[0] == changed)
    row = sites[index]
    extra = ("src/unused.rs", "unexpected", "as_f32", 1, "value as f32")
    probes = (
        sites[:index] + sites[index + 1:],
        sites[:index] + [row] + sites[index:],
        sites[:index] + [(*row[:-1], "unexpected as f32")] + sites[index + 1:],
        sites + [extra],
    )
    for probe in probes:
        with pytest.raises(AssertionError, match="VACUUM.*drift"):
            _undo_vacuum_inventory(probe)


def test_alpha_inventory_transition_rejects_unreviewed_sites():
    import pytest

    sites = _pre_resurgam_inventory(_main_production_inventory())
    _undo_vacuum_inventory(_undo_alpha_inventory(sites))
    changed = "src/viewer/terrain/overlay/stack/composite.rs"
    index = next(i for i, site in enumerate(sites) if site[0] == changed)
    row = sites[index]
    extra = ("src/unused.rs", "unexpected", "as_f32", 1, "value as f32")
    probes = (
        sites[:index] + sites[index + 1:],
        sites[:index] + [row] + sites[index:],
        sites[:index] + [(*row[:-1], "unexpected as f32")] + sites[index + 1:],
        sites + [extra],
    )
    for probe in probes:
        with pytest.raises(AssertionError, match="ALPHA.*drift"):
            _undo_alpha_inventory(probe)
