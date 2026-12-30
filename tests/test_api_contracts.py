"""P0.1 API Contract Tests -- Baseline snapshot of the public native API surface.

These tests lock the **current** (pre-consolidation) contract so that
refactoring in P0.2-P0.5 cannot silently remove or rename symbols that
downstream code depends on.

Tested contracts:
  - _forge3d native module loads and exposes expected classes/functions
  - Scene class has render_rgba and set_msaa_samples instance methods
  - Scene class exposes key feature-enable/disable methods
  - Key native classes are registered and accessible
  - TBN mesh functions are exported and return correct dict structure (P0.4)
  - Previously-orphaned pyclass types (Frame, SdfPrimitive, etc.) are now registered (P0.3)

Each test is minimal and non-trivial: it asserts something specific about
the current API surface, not just that imports succeed.
"""

from __future__ import annotations

import pytest

import forge3d as f3d
from forge3d._native import NATIVE_AVAILABLE, get_native_module
from _toml_compat import load_toml


def test_dem_audit_python_surface():
    assert "dem_audit" in f3d.__all__
    assert callable(f3d.dem_audit.audit)


def test_c06_publication_python_surface():
    from forge3d import publication
    for name in publication.__all__:
        assert name in f3d.__all__
        assert getattr(f3d, name) is getattr(publication, name)


def test_d04_python_composition_public_surface():
    from forge3d.map_scene import RenderPassInput, RenderPassSpec

    for name, value in (("RenderPassInput", RenderPassInput), ("RenderPassSpec", RenderPassSpec)):
        assert name in f3d.__all__ and getattr(f3d, name) is value
    assert callable(f3d.MapScene.render_passes)


def test_argus_python_surface():
    from inspect import signature
    from pathlib import Path

    assert "film_audit" in f3d.__all__
    module = f3d.film_audit
    assert {"audit", "AuditSettings"} <= set(module.__all__)
    parameters = signature(module.audit).parameters
    assert tuple(parameters) == (
        "frames", "out_dir", "frames_dir", "cuts", "holds", "settings",
    )
    assert isinstance(parameters["settings"].default, module.AuditSettings)
    stub = Path(f3d.__file__).with_name("__init__.pyi").read_text(encoding="utf-8")
    assert "from . import film_audit as film_audit" in stub


def test_coordinate_batch_is_a_checked_private_transform_method():
    import numpy as np

    transform = _native.CrsTransform.from_crs("EPSG:4326", "EPSG:3857")
    assert not hasattr(_native, "_transform_xy_inplace")
    assert not hasattr(f3d, "_transform_xy_inplace")
    batch = transform._transform_xy_inplace
    valid = np.array([[10., 20.], [30., 40.]])
    expected = [transform.transform_point(*xy) for xy in valid]
    assert batch(valid) is None
    np.testing.assert_array_equal(valid, expected)
    batch(np.empty((0, 2)))
    readonly = np.ones((2, 2))
    readonly.flags.writeable = False
    unaligned = np.ndarray((2, 2), dtype=np.float64, buffer=bytearray(33), offset=1)
    for bad in [np.ones((2, 3)), np.ones((8, 2))[::2], readonly, unaligned]:
        with pytest.raises(ValueError):
            batch(bad)
    with pytest.raises(TypeError):
        batch(np.ones((2, 2), dtype=np.float32))


def test_d02_native_raster_overlay_constructor_registered():
    native = get_native_module()
    assert callable(native.OverlayLayer.from_raster_rgba)
    for name in ("RasterHeightSurfaceStyle", "CategoricalRasterStyle", "BivariateRasterStyle", "RasterStyleResult"):
        assert name in f3d.__all__ and hasattr(f3d, name)


def test_categoria_native_bridge_registered():
    from inspect import signature

    native = get_native_module()
    assert signature(native.OverlayLayer._from_categorical_ids).parameters["mip_levels"].default is None
    assert signature(native.OverlayLayer._from_categorical_ids).parameters["streamed"].default is False
    assert signature(native.OverlayLayer._from_categorical_ids).parameters["temporal"].default is False
    assert signature(native.OverlayLayer._from_categorical_ids).parameters["previous"].default is None
    assert callable(native.AovFrame._class_indices)
    assert callable(native.AovFrame._class_history_sha256)
    assert signature(native.hybrid_render_terrain_reference).parameters["_categorical_albedo"].default is None


def test_rgba_text_label_boundary_is_registered_and_stubbed():
    from pathlib import Path

    assert callable(get_native_module().Scene.begin_native_text_label)
    stub = Path(f3d.__file__).with_name("__init__.pyi").read_text(encoding="utf-8")
    assert "def begin_native_text_label(self) -> None:" in stub
    assert "px_range: float = 8.0" in stub


# ---------------------------------------------------------------------------
# Skip entire module when native extension is absent (e.g., pure-Python CI)
# ---------------------------------------------------------------------------
if not NATIVE_AVAILABLE:
    pytest.skip(
        "Contract tests require the compiled _forge3d extension",
        allow_module_level=True,
    )

_native = get_native_module()

_PICKING_CLASSES = (
    "PickResult",
    "TerrainQueryResult",
    "SelectionStyle",
    "RichPickResult",
    "HighlightStyle",
    "LassoState",
    "HeightfieldHit",
)


def _assert_expected_symbols(namespace, expected_names, *, label, value_kind=None):
    """Report all missing and incorrectly typed expected symbols together."""
    expected = set(expected_names)
    available = {name for name in expected if hasattr(namespace, name)}
    missing = sorted(expected - available)

    wrong_type = []
    if value_kind is not None:
        for name in sorted(available):
            value = getattr(namespace, name)
            if value_kind == "class" and not isinstance(value, type):
                wrong_type.append(name)
            elif value_kind == "callable" and not callable(value):
                wrong_type.append(name)

    failures = []
    if missing:
        failures.append(f"missing: {missing}")
    if wrong_type:
        failures.append(f"wrong type (expected {value_kind}): {wrong_type}")
    assert not failures, f"{label} contract failures; " + "; ".join(failures)


def test_png_row_predictor_is_private_and_checks_its_inputs():
    reconstruct = _native._png_unfilter_row
    assert "_png_unfilter_row" not in f3d.__all__
    assert not hasattr(f3d, "_png_unfilter_row")
    assert reconstruct(b"\xff\x01", b"\x02\xff", 1, 3) == b"\x00\x80"
    assert reconstruct(b"\xff\x01", b"\x02\xff", 1, 4) == b"\x01\x00"
    for args in ((b"x", b"", 1, 3), (b"x", b"y", 0, 4), (b"x", b"y", 1, 5)):
        with pytest.raises(ValueError, match="PNG predictor"):
            reconstruct(*args)


def test_png_decoder_dispatches_dependent_predictors_only(monkeypatch):
    from forge3d import _png

    reconstruct = _native._png_unfilter_row
    calls = []

    def observe(filtered, above, stride, kind):
        calls.append((kind, above))
        return reconstruct(filtered, above, stride, kind)

    monkeypatch.setattr(_native, "_png_unfilter_row", observe)
    raw = memoryview(b"\x04\xff\x01\x03\x01\xff\x02\x01\x01")
    assert list(_png._unfilter_rows(raw, 2, 3, 8, 0)) == [b"\xff\x00", b"\x80\x3f", b"\x81\x40"]
    assert calls == [(4, b"\x00\x00"), (3, b"\xff\x00")]


def _try_create_terrain_spike():
    try:
        return _native.TerrainSpike(64, 64)
    except Exception:
        return None


_TERRAIN_SPIKE_AVAILABLE = (
    f3d.has_gpu()
    and hasattr(_native, "TerrainSpike")
    and _try_create_terrain_spike() is not None
)


# ===========================================================================
# Section 1: Core native module symbols
# ===========================================================================
class TestNativeModuleSymbols:
    """Verify that the native module exports the expected top-level symbols."""

    # ---- Registered classes (m.add_class in lib.rs) ----

    EXPECTED_CLASSES = [
        "Scene",
        *_PICKING_CLASSES,
        "_LabelCompositor",
        "Session",
        "Colormap1D",
        "MaterialSet",
        "IBL",
        "OverlayLayer",
        "_ResidentRasterRecipe",
        "TerrainRenderParams",
        "TerrainRenderer",
        "Medium",
        "AovFrame",
        "HdrFrame",
        "OfflineBatchResult",
        "OfflineMetrics",
        "CameraKeyframe",
        "CameraAnimation",
        "CameraState",
        "ClipmapConfig",
        "ClipmapMesh",
        "CogDataset",
        "GlobeScene",
        "GlobeMetrics",
        "SunPosition",
        "AtmosphereLutHandle",
        # P0.3: Previously-orphaned classes now registered
        "Frame",
        "SdfPrimitive",
        "SdfScene",
        "SdfSceneBuilder",
        "SmokeDomain",
        "SmokeEmitter",
        "SmokeStepSettings",
        "SmokeRenderSettings",
        "RasterInfo",
        "VectorInfo",
        "AffineTransform",
        "CrsTransform",
        # CARTOGRAPHER-PRIME: grounded optimal-declutter rationale
        "LabelRationale",
        # CENSOR: typed GPU-error exceptions
        "MemoryBudgetExceeded",
        "DegradedCapability",
        # MENSURA M-05: structured raster-reprojection failure exception
        "TransformFailed",
        # LITTERA: immutable native shaping result
        "ShapedText",
        # SPLAT-FUSED: structure-of-arrays Gaussian splat cloud
        "GaussianSplatCloud",
        "CompiledFrame",
        # forge3d.mesh: real CPU BVH build + tracked GPU mesh upload handle
        "GpuMeshHandle",
    ]

    def test_registered_classes_exist(self):
        """All registered pyclasses must be accessible on the native module."""
        _assert_expected_symbols(
            _native,
            self.EXPECTED_CLASSES,
            label="_forge3d registered classes",
            value_kind="class",
        )

    # ---- Registered free functions (wrap_pyfunction in lib.rs) ----

    EXPECTED_FUNCTIONS = [
        "_render_volumetric_reference",
        "_nephele_physical_samples",
        "cinema_solve",
        "cinema_validate",
        "open_viewer",
        "open_terrain_viewer",
        "enumerate_adapters",
        "device_probe",
        "determinism_probe",
        "sun_position",
        "sun_position_utc",
        "solar_position",
        "terrain_viewshed",
        "terrain_shadow_mask",
        "terrain_shadow_tip",
        "astro_body_position",
        "astro_moon_phase",
        "astro_delta_t_seconds",
        "astro_sidereal_time",
        "astro_refraction_arcminutes",
        "sky_set_observation",
        "astro_validation_metrics",
        "clipmap_generate_py",
        "engine_info",
        "hybrid_render",
        "configure_csm",
        "global_memory_metrics",
        "set_memory_budget_policy",
        "get_memory_budget_policy",
        "io_import_gltf_with_materials_py",
        "decode_b3dm_py",
        "tiles3d_traverse_py",
        "decode_pnts_py",
        "vector_render_oit_edl_py",
        "vector_render_analytic_py",
        "vector_coverage_primitives_py",
        "read_laz_point_attributes",
        "copc_read_node_points",
        # DUPLA: verified GPU double-float proof surface
        "dd_selftest",
        "dd_harness",
        "dd_jitter_demo",
        # AEQUITAS: PT-vs-raster adjudication pair
        "render_adjudication_pair",
        # PROMETHEUS: GPU terrain path-traced reference
        "hybrid_render_terrain_reference",
        "hybrid_render_aether_spectral_reference",
        # AETHER: spectral atmosphere public surface
        "atmosphere_bake_luts",
        "atmosphere_spectral_to_linear_rgb",
        "atmosphere_generate_environment",
        "atmosphere_reference_aerial",
        # DIFFERENTIA: differentiable inverse solver + primal
        "inverse_solve",
        "inverse_render_primal",
        # SPLAT-FUSED: Gaussian splats + fused splat/LiDAR/terrain ReSTIR render
        "load_gaussian_splats",
        "render_fused",
        "render_fused_reference",
        "render_fused_sequence",
        "build_splat_page_store",
        "write_synthetic_point_field",
        "splat_ray_gaussian",
        # VERITAS: per-pixel cryptographic provenance
        "seal_provenance",
        "verify_provenance",
        "verify_license_signature",
        "license_public_key_hex",
        # P0.4: TBN mesh generation
        "mesh_generate_cube_tbn",
        "mesh_generate_plane_tbn",
        # CPU BVH construction and tracked GPU mesh upload for forge3d.mesh
        "mesh_build_bvh_cpu",
        "mesh_upload_gpu",
        # CARTOGRAPHER-PRIME: bounded-optimal label declutter
        "_reserve_label_depth_host_allocation",
        "declutter",
        "declutter_optimal",
        "layout_label_candidates",
        "anamnesis_leaf_key",
        "anamnesis_pass_key",
        "anamnesis_engine_fingerprint",
        "anamnesis_store_verify",
        "anamnesis_store_gc",
        "anamnesis_store_put_leaf",
        "anamnesis_store_get",
        "anamnesis_restore_rgba8",
        # G-002a1: Rust-backed GIS raster metadata/write foundation
        "read_raster_info",
        "read_raster",
        "write_raster",
        "read_vector",
        "reproject_vector",
        "geometry_type",
        "vector_schema",
        "feature_count",
        "vector_crs",
        "vector_bounds",
        "validate_geometry",
        "is_valid",
        "repair_geometry",
        "geometry_measure",
        "measure_geometries",
        # MENSURA geodesy surface (src/py_functions/geodesy.rs)
        "body_info",
        "areoid_undulation",
        "geoid_undulation",
        "orthometric_to_ellipsoidal",
        "ellipsoidal_to_orthometric",
        "geodesic_inverse",
        "geodesic_direct",
        "wgs84_to_ecef",
        "ecef_to_wgs84",
        "dem_orthometric_to_ellipsoidal",
        "geometry_centroid",
        "representative_point",
        "interpolate_line",
        "union_geometries",
        "union",
        "intersection",
        "difference",
        "symmetric_difference",
        "dissolve_vector",
        "buffer_geometry",
        "clip_vector",
        "intersect_vectors",
        "simplify_geometry",
        "load_boundary",
        "rasterize_vectors",
        "geometry_mask",
        "mask_raster",
        "normalize_raster",
        "classify_raster",
        # G-002b: Rust-backed GIS CRS/affine/warp operations
        "parse_crs",
        "_crs_metadata",
        "inspect_crs",
        "raster_crs",
        "assign_crs",
        "create_crs_transformer",
        "transform_bounds",
        "web_mercator_bounds",
        "raster_transform",
        "transform_from_origin",
        "transform_from_bounds",
        "array_bounds",
        "raster_bounds",
        "raster_resolution",
        "validate_transform",
        "pixel_convention",
        "rowcol",
        "xy",
        "index",
        "apply_nodata",
        "read_raster_mask",
        "resample_raster",
        "assert_grid_compatible",
        "align_raster_grid",
        "align_raster_to",
        "reproject_raster",
        "calculate_default_transform",
        "warped_vrt_info",
        "window_from_bounds",
        "read_raster_window",
        "window_transform",
        "bounds",
        # G-002 Later: domain and remote helpers
        "fetch_remote_geodata",
        "cache_geodata",
        "fetch_vector",
        "read_cog",
        "slippy_tile_index",
        "query_osm_features",
        "parse_osm_features",
        "load_context_vectors",
        "prepare_osm_scene",
        "prepare_dem",
        "prepare_terrain_derivatives",
        "read_gridded_dataset",
        "subset_grid",
        "decode_terrarium_dem",
        "build_terrarium_dem",
        "prepare_landcover_raster",
        "prepare_population_raster",
        "load_building_footprints",
        "extract_building_heights",
        "estimate_local_utm",
        # LITTERA: native text pipeline registration seam
        "text_shape",
        "rasterize_shaped_run",
        "rasterize_svg_path",
        "_compiled_label_svg_path",
        "bake_msdf_atlas",
        "bake_msdf_atlas_shaped",
        # CENSOR: global degradation sink
        "native_degradations",
        "clear_native_degradations",
        "terrain_culling_stats",
        "terrain_visibility_stats",
        "terrain_vt_stats",
        "terrain_seam_stats",
        "encode_bc7_rgba8",
        "decode_bc7_rgba8",
        "encode_bc5_rg8",
        "decode_bc5_rg8",
        # CENSOR: negotiated GPU capability report
        "capabilities",
        # CENSOR: last-render execution certificate JSON
        "render_execution_report",
        "begin_render_execution_capture",
        "finish_render_execution_capture",
        "abort_render_execution_capture",
        # CENSOR: Ed25519 certificate signing through the Rust implementation
        "sign_render_certificate_digest",
        # CENSOR: budget-enforce test helper
        "request_host_visible_allocation_for_test",
        # CENSOR: certified BRDF pixel renders
        "render_brdf_tile",
        "render_brdf_tile_overrides",
        # PROBATUM: WGSL proof report
        "shader_report",
        # COMPENDIUM: certified DEM codec
        "compress_dem",
        "decompress_dem",
        "verify_dem",
        "frame_seed",
        "compile_frame",
        "render_compiled_frame",
    ]

    def test_registered_functions_exist(self):
        """All registered pyfunctions must be callable on the native module."""
        _assert_expected_symbols(
            _native,
            self.EXPECTED_FUNCTIONS,
            label="_forge3d registered functions",
            value_kind="callable",
        )


# ===========================================================================
# Section 2: Scene class method contracts
# ===========================================================================
class TestSceneMethodContracts:
    """Verify Scene class exposes the methods that wrappers depend on."""

    # ---- Primary render methods ----

    def test_render_rgba_is_instance_method(self):
        _assert_expected_symbols(
            f3d.Scene,
            ["render_rgba", "render_png"],
            label="Scene render methods",
            value_kind="callable",
        )

    # ---- Configuration methods ----

    def test_set_msaa_samples_is_instance_method(self):
        """Scene.set_msaa_samples must exist as an instance method."""
        assert hasattr(f3d.Scene, "set_msaa_samples"), (
            "Scene.set_msaa_samples not found"
        )
        attr = getattr(f3d.Scene, "set_msaa_samples")
        assert callable(attr), "Scene.set_msaa_samples must be callable"

    def test_set_camera_look_at_exists(self):
        _assert_expected_symbols(
            f3d.Scene,
            ["set_camera_look_at", "set_height_from_r32f", "enable_text_meshes", "get_stats"],
            label="Scene configuration and diagnostics methods",
            value_kind="callable",
        )

    # ---- AETHER spectral atmosphere ----

    @pytest.mark.parametrize(
        "method_name",
        ("set_atmosphere", "clear_atmosphere", "get_atmosphere_settings"),
    )
    def test_aether_scene_method_exists(self, method_name: str):
        assert hasattr(f3d.Scene, method_name), f"Scene.{method_name} not found"
        assert callable(getattr(f3d.Scene, method_name))

    # ---- OIT methods ----

    def test_enable_oit_exists(self):
        _assert_expected_symbols(
            f3d.Scene,
            ["enable_oit", "disable_oit", "is_oit_enabled", "get_oit_mode"],
            label="Scene OIT methods",
            value_kind="callable",
        )

    # ---- SSAO methods ----

    def test_ssao_enabled_exists(self):
        _assert_expected_symbols(
            f3d.Scene,
            ["ssao_enabled", "set_ssao_enabled", "set_ssao_parameters"],
            label="Scene SSAO methods",
            value_kind="callable",
        )

    # ---- IBL methods ----

    def test_enable_ibl_exists(self):
        _assert_expected_symbols(
            f3d.Scene,
            [
                "enable_ibl", "disable_ibl",
                "enable_reflections", "disable_reflections",
                "enable_dof", "disable_dof",
                "enable_water_surface", "enable_ground_plane", "enable_cloud_shadows",
            ],
            label="Scene effects methods",
            value_kind="callable",
        )

    # ---- Point/spot lights ----

    def test_add_point_light_exists(self):
        _assert_expected_symbols(
            f3d.Scene,
            ["enable_point_spot_lights", "add_point_light"],
            label="Scene light methods",
            value_kind="callable",
        )


# ===========================================================================
# Section 3: Camera animation target contract (TV17)
# ===========================================================================
class TestCameraAnimationTargetContract:
    """Verify the target-aware camera animation API exposed by TV17."""

    def test_camera_keyframe_constructible(self):
        """CameraKeyframe is constructible and preserves its target tuple."""
        keyframe = _native.CameraKeyframe(
            1.25,
            30.0,
            40.0,
            500.0,
            55.0,
            (10.0, 20.0, 30.0),
        )
        assert keyframe.time == pytest.approx(1.25)
        assert keyframe.phi_deg == pytest.approx(30.0)
        assert keyframe.theta_deg == pytest.approx(40.0)
        assert keyframe.radius == pytest.approx(500.0)
        assert keyframe.fov_deg == pytest.approx(55.0)
        assert keyframe.target == pytest.approx((10.0, 20.0, 30.0))

    def test_camera_animation_target_round_trip(self):
        """Target-bearing keyframes survive add/get/evaluate round-trips."""
        animation = _native.CameraAnimation()
        animation.add_keyframe(0.0, 0.0, 45.0, 1000.0, 55.0, (0.0, 10.0, 0.0))
        animation.add_keyframe(1.0, 90.0, 45.0, 1200.0, 60.0, (100.0, 20.0, 50.0))

        keyframes = animation.get_keyframes()
        assert len(keyframes) == 2
        assert keyframes[0].target == pytest.approx((0.0, 10.0, 0.0))
        assert keyframes[1].target == pytest.approx((100.0, 20.0, 50.0))

        state = animation.evaluate(0.5)
        assert state.target == pytest.approx((50.0, 15.0, 25.0))


# ===========================================================================
# Section 5: Previously-orphaned pyclass types now registered (P0.3)
# ===========================================================================
class TestOrphanedClassesRegistered:
    """Verify that previously-orphaned pyclass types are now registered.

    Frame, SdfPrimitive, SdfScene, and SdfSceneBuilder must be registered
    in the native module and constructible from Python (except Frame, which
    is constructed internally only).
    """

    @pytest.mark.parametrize("name", ["Frame", "HdrFrame"])
    def test_frame_registered(self, name):
        frame_class = getattr(_native, name)
        assert isinstance(frame_class, type)
        with pytest.raises(RuntimeError, match="constructed internally"):
            frame_class()

    def test_sdf_scene_constructible(self):
        """SdfScene() must be constructible with no arguments."""
        scene = _native.SdfScene()
        assert scene.primitive_count() == 0
        assert scene.node_count() == 0

    def test_sdf_primitive_sphere_constructible(self):
        """SdfPrimitive.sphere() classmethod must work."""
        prim = _native.SdfPrimitive.sphere((0.0, 0.0, 0.0), 1.0, 0)
        assert prim.material_id == 0

    def test_sdf_scene_builder_round_trip(self):
        """SdfSceneBuilder can add a sphere and build a scene."""
        builder = _native.SdfSceneBuilder()
        node_id = builder.add_sphere((0.0, 0.0, 0.0), 1.0, 0)
        assert isinstance(node_id, int)
        scene = builder.build()
        assert scene.primitive_count() >= 1


# ===========================================================================
# Section 6: TBN mesh functions exported (P0.4)
# ===========================================================================
class TestTbnFunctionsExported:
    """Verify that P0.4 TBN mesh functions are exported and return correct data.

    These tests validate:
    - Functions are registered on the native module
    - Return dicts have correct keys (vertices, indices, tbn_data)
    - Vertex/index counts match expected geometry
    - The Python wrapper (forge3d.mesh) uses the native path
    """

    def test_cube_tbn_dict_keys(self):
        """The native cube exposes positions, UVs and tangent-space lanes."""
        result = _native.mesh_generate_cube_tbn()
        assert isinstance(result, dict)
        assert {"vertices", "indices", "tbn_data"} <= result.keys()
        vertex = result["vertices"][0]
        assert len(vertex["position"]) == 3
        assert len(vertex["normal"]) == 3
        assert len(vertex["uv"]) == 2

        basis = result["tbn_data"][0]
        assert len(basis["tangent"]) == 3
        assert len(basis["bitangent"]) == 3
        assert len(basis["normal"]) == 3
        assert basis["handedness"] in (1.0, -1.0)

    def test_plane_tbn_rejects_small_dimensions(self):
        """mesh_generate_plane_tbn rejects width or height < 2."""
        with pytest.raises((ValueError, Exception)):
            _native.mesh_generate_plane_tbn(1, 4)
        with pytest.raises((ValueError, Exception)):
            _native.mesh_generate_plane_tbn(4, 1)

    def test_python_wrapper_uses_native_path(self):
        """forge3d.mesh._HAS_TBN is True and generate_cube_tbn uses native."""
        from forge3d.mesh import _HAS_TBN, generate_cube_tbn
        assert _HAS_TBN is True, (
            "_HAS_TBN should be True when native TBN functions are exported"
        )
        verts, indices, tbn = generate_cube_tbn()
        assert len(verts) == 24
        assert len(indices) == 36
        assert len(tbn) == 24

    @pytest.mark.parametrize(("size", "vertex_count", "index_count"), [(3, 9, 24), (4, 16, 54)])
    def test_python_wrapper_plane_native_path(self, size, vertex_count, index_count):
        """forge3d.mesh.generate_plane_tbn uses the native path."""
        from forge3d.mesh import generate_plane_tbn, _HAS_TBN

        assert _HAS_TBN is True, "native TBN path should be active"
        verts, indices, tbn = generate_plane_tbn(size, size)
        assert len(verts) == vertex_count
        assert len(indices) == index_count
        assert len(tbn) == vertex_count


# ===========================================================================
# Section 6: Python package-level API contracts
# ===========================================================================
class TestPackageLevelApiContracts:
    """Verify that forge3d package-level re-exports are intact."""

    EXPECTED_PACKAGE_ATTRS = [
        "Scene",
        *_PICKING_CLASSES,
        "Session",
        "TerrainRenderer",
        "TerrainRenderParams",
        "WaterOpticsSettings",
        "Colormap1D",
        "MaterialSet",
        "IBL",
        "OverlayLayer",
        "HdrFrame",
        "__version__",
        "has_gpu",
        "device_probe",
        "native_import_error",
        "open_viewer",
        "open_viewer_async",
        "VectorLineLayer",
        "VectorLineStyleError",
        "render_offscreen_rgba",
        "numpy_to_png",
        "png_to_numpy",
        "MapPlate",
        "Legend",
        "ScaleBar",
        "NorthArrow",
        "save_bundle",
        "load_bundle",
        "set_license_key",
        "LicenseError",
        "render_offline",
        "oidn_available",
        # OBLIQUA: tiled converged terrain poster driver
        "render_terrain_poster",
        # AEQUITAS: PT-vs-raster adjudication pair
        "render_adjudication_pair",
        # DIFFERENTIA: scene-parameter recovery surface
        "recover_scene",
        "RecoveredScene",
        "InverseSolveUnavailable",
        # VERITAS: per-pixel cryptographic provenance
        "seal_provenance",
        "verify_provenance",
        # SUTURA: zero-placeholder MapScene contract
        "MapSceneNativeUnavailable",
        "CompiledScenePlan",
        # CARTOGRAPHER-PRIME: bounded-optimal label solve + rationale
        "declutter",
        "declutter_optimal",
        "layout_label_candidates",
        "LabelRationale",
        # CENSOR: native Ed25519 certificate signer
        "sign_render_certificate_digest",
        "begin_render_execution_capture",
        "finish_render_execution_capture",
        "abort_render_execution_capture",
        # CENSOR: certified BRDF pixel renders
        "render_brdf_tile",
        "render_brdf_tile_overrides",
        # DUPLA: verified precision module and package-level convenience calls
        "precision",
        "dd_selftest",
        "dd_harness",
        "dd_jitter_demo",
        "CompiledFrame",
        "frame_seed",
        "compile_frame",
        "render_compiled_frame",
        "FlythroughManifest",
        "render_flythrough",
        "geo",
        "terrain",
    ]

    def test_package_exports_symbols(self):
        """forge3d package must re-export all key symbols."""
        _assert_expected_symbols(
            f3d,
            self.EXPECTED_PACKAGE_ATTRS,
            label="forge3d package exports",
        )
        wrong_aliases = [
            name
            for name in _PICKING_CLASSES
            if getattr(f3d, name) is not getattr(_native, name)
        ]
        assert not wrong_aliases, f"forge3d picking aliases differ from _forge3d for {wrong_aliases}"

    def test_version_is_string(self):
        """forge3d.__version__ must be a non-empty string."""
        assert isinstance(f3d.__version__, str)
        assert len(f3d.__version__) > 0
        # Semver-ish: at least "X.Y.Z"
        parts = f3d.__version__.split(".")
        assert len(parts) >= 3, (
            f"Version '{f3d.__version__}' does not look like semver"
        )

    def test_has_gpu_returns_bool(self):
        """forge3d.has_gpu() must return a boolean."""
        result = f3d.has_gpu()
        assert isinstance(result, bool)

    def test_precision_module_exports_native_proof_calls(self):
        """DUPLA's wrapper module stays thin and points at registered natives."""
        assert f3d.precision.dd_selftest is f3d.dd_selftest
        assert f3d.precision.dd_harness is f3d.dd_harness
        assert f3d.precision.dd_jitter_demo is f3d.dd_jitter_demo
        for name in ("dd_selftest", "dd_harness", "dd_jitter_demo"):
            assert callable(getattr(_native, name))

class TestCartographerPrimeNativeContract:
    """Generic/compatibility declutter surfaces share strict typed inputs."""

    CANDIDATES = [
        (1, 0, (0.0, 0.0, 10.0, 10.0), 6.0, True),
        (2, 0, (5.0, 0.0, 15.0, 10.0), 10.0, True),
        (3, 0, (12.0, 0.0, 22.0, 10.0), 6.0, True),
    ]

    def test_generic_optimal_dispatch_matches_compatibility_alias(self):
        generic = _native.declutter(
            self.CANDIDATES, algorithm="optimal", gap_tolerance=0.0, margin=0.0
        )
        compatibility = _native.declutter_optimal(
            self.CANDIDATES, gap_tolerance=0.0, margin=0.0
        )
        assert generic[0] == compatibility[0] == [(1, 0), (3, 0)]
        assert generic[1] == compatibility[1] == 0.0
        assert generic[2].records() == compatibility[2].records()
        assert isinstance(generic[2], _native.LabelRationale)

    @pytest.mark.parametrize(
        "candidate",
        [
            (1, 0, (0.0, float("nan"), 1.0, 1.0), 1.0, True),
            (1, 0, (0.0, 0.0, 1.0, 1.0), float("inf"), True),
            (1, 0, (0.0, 0.0, 1.0, 1.0), -1.0, True),
        ],
    )
    def test_invalid_candidate_is_rejected(self, candidate):
        with pytest.raises(ValueError, match=r"candidate \(1, 0\)"):
            _native.declutter([candidate])

    def test_duplicate_candidate_identity_is_rejected(self):
        duplicate = (7, 3, (0.0, 0.0, 1.0, 1.0), 1.0, True)
        with pytest.raises(ValueError, match="identity is duplicated"):
            _native.declutter([duplicate, duplicate])

    @pytest.mark.parametrize(
        "bounds",
        [
            (0.0, 0.0, 0.0, 1.0),
            (0.0, 0.0, 0.01, 1.0),
        ],
    )
    def test_degenerate_or_quantization_collapsed_bounds_are_rejected(self, bounds):
        with pytest.raises(ValueError, match="non-degenerate after quantization"):
            _native.declutter([(1, 0, bounds, 1.0, True)])

    def test_large_weight_aggregate_does_not_overflow(self):
        candidates = [
            (1, 0, (0.0, 0.0, 1.0, 1.0), 5.0e15, True),
            (2, 0, (2.0, 0.0, 3.0, 1.0), 5.0e15, True),
            (3, 0, (4.0, 0.0, 5.0, 1.0), 5.0e15, True),
        ]
        placements, gap, rationale = _native.declutter(
            candidates, gap_tolerance=0.0, margin=0.0
        )
        assert placements == [(1, 0), (2, 0), (3, 0)]
        assert gap == 0.0
        solver = next(record for record in rationale.records() if record["kind"] == "solver")
        assert solver["objective"] == pytest.approx(1.5e16)
        assert solver["objective"] == solver["upper_bound"]

    def test_raw_priority_is_primary_over_cardinality(self):
        unit = 1.0 / 1024.0
        placements, gap, rationale = _native.declutter(
            [
                (1, 0, (0.0, 0.0, 30.0, 10.0), 10.0 * unit, True),
                (2, 0, (0.0, 0.0, 9.0, 10.0), 3.0 * unit, True),
                (3, 0, (10.5, 0.0, 19.5, 10.0), 3.0 * unit, True),
                (4, 0, (21.0, 0.0, 30.0, 10.0), 3.0 * unit, True),
            ],
            gap_tolerance=0.0,
            margin=0.0,
        )
        assert placements == [(1, 0)]
        assert gap == 0.0
        solver = next(record for record in rationale.records() if record["kind"] == "solver")
        assert solver["objective"] == pytest.approx(10.0 * unit)
        assert solver["objective"] == solver["upper_bound"]

    def test_large_box_overlap_area_does_not_overflow(self):
        placements, _, rationale = _native.declutter(
            [
                (1, 0, (0.0, 0.0, 1.0e9, 1.0e9), 2.0, True),
                (2, 0, (0.0, 0.0, 1.0e9, 1.0e9), 1.0, True),
            ],
            gap_tolerance=0.0,
            margin=0.0,
        )
        assert placements == [(1, 0)]
        placed = next(record for record in rationale.records() if record["kind"] == "placed")
        assert placed["displaced"][0]["overlap_area_px"] == pytest.approx(1.0e18)

    def test_visibility_gate_is_solver_only_evidence(self):
        _, _, rationale = _native.declutter(
            [(1, 0, (0.0, 0.0, 1.0, 1.0), 1.0, False)], margin=0.0
        )
        assert rationale.records()[0] == {
            "kind": "visibility_filtered_candidate",
            "label_id": 1,
            "candidate_index": 0,
        }
        rendered = " ".join(rationale.render()).lower()
        for unsupported_claim in ("depth", "silhouette", "occluded"):
            assert unsupported_claim not in rendered

    def test_unsupported_generic_algorithm_is_explicit(self):
        with pytest.raises(ValueError, match="expected 'optimal'"):
            _native.declutter(self.CANDIDATES, algorithm="greedy")

    def test_internal_depth_host_reservation_lifetime_and_double_close(self):
        before = _native.global_memory_metrics()["host_visible_bytes"]
        reservation = _native._reserve_label_depth_host_allocation(
            4096, "labels.depth.api-contract"
        )
        assert type(reservation).__name__ == "_LabelDepthHostAllocation"
        assert reservation.bytes == 4096
        assert reservation.active is True
        assert _native.global_memory_metrics()["host_visible_bytes"] == before + 4096
        assert reservation.close() is True
        assert reservation.close() is False
        assert reservation.active is False
        assert _native.global_memory_metrics()["host_visible_bytes"] == before

    def test_clippy_aliases_check_all_targets_and_deny_warnings(self):
        from pathlib import Path

        config_path = Path(__file__).resolve().parents[1] / ".cargo" / "config.toml"
        aliases = load_toml(config_path)["alias"]
        for name in ("forge3d-clippy", "forge3d-clippy-acceptance"):
            alias = aliases[name]
            args = alias.split() if isinstance(alias, str) else alias
            assert len(args) == 8 and args[4], name
            assert args[:4] == ["clippy", "--workspace", "--all-targets", "--features"], name
            assert args[-3:] == ["--", "-D", "warnings"], name


# ===========================================================================
# Section 7: Geometry free-function contracts
# ===========================================================================
class TestGeometryFunctionContracts:
    """Verify geometry-related native functions are registered."""

    def test_instanced_pbr_keyword_is_exposed(self):
        function = _native.geometry_instance_mesh_gpu_render_py
        assert "pbr=None" in function.__text_signature__

    GEOMETRY_FUNCTIONS = [
        "geometry_generate_primitive_py",
        "geometry_generate_tangents_py",
        "geometry_weld_mesh_py",
        "geometry_subdivide_py",
        "geometry_validate_mesh_py",
        "geometry_displace_heightmap_py",
        "geometry_generate_tube_py",
        "geometry_generate_ribbon_py",
        "geometry_generate_thick_polyline_py",
        "geometry_extrude_polygon_py",
        "geometry_simplify_mesh_py",
    ]

    def test_geometry_functions_exist(self):
        """All geometry functions must be accessible and callable."""
        _assert_expected_symbols(
            _native,
            self.GEOMETRY_FUNCTIONS,
            label="_forge3d geometry functions",
            value_kind="callable",
        )


# ===========================================================================
# Section 8: Camera function contracts
# ===========================================================================
class TestCameraFunctionContracts:
    """Verify camera-related native functions are registered."""

    CAMERA_FUNCTIONS = [
        "camera_look_at",
        "camera_perspective",
        "camera_orthographic",
        "camera_view_proj",
        "camera_dof_params",
    ]

    def test_camera_functions_exist(self):
        """All camera functions must be accessible and callable."""
        _assert_expected_symbols(
            _native,
            self.CAMERA_FUNCTIONS,
            label="_forge3d camera functions",
            value_kind="callable",
        )


# ===========================================================================
# Section 9: IO function contracts
# ===========================================================================
class TestIoFunctionContracts:
    """Verify IO-related native functions are registered."""

    IO_FUNCTIONS = [
        "io_import_obj_py",
        "io_export_obj_py",
        "io_export_stl_py",
        "io_import_gltf_py",
        "io_import_gltf_with_materials_py",
    ]

    def test_io_functions_exist(self):
        """All IO functions must be accessible and callable."""
        _assert_expected_symbols(
            _native,
            self.IO_FUNCTIONS,
            label="_forge3d IO functions",
            value_kind="callable",
        )


# ===========================================================================
# Section 10: Transform function contracts
# ===========================================================================
class TestTransformFunctionContracts:
    """Verify transform-related native functions are registered."""

    TRANSFORM_FUNCTIONS = [
        "translate",
        "rotate_x",
        "rotate_y",
        "rotate_z",
        "scale",
    ]

    def test_transform_functions_exist(self):
        """All transform functions must be accessible and callable."""
        _assert_expected_symbols(
            _native,
            self.TRANSFORM_FUNCTIONS,
            label="_forge3d transform functions",
            value_kind="callable",
        )


# ===========================================================================
# Section 12: P0.2 Offscreen render routing contracts
# ===========================================================================
class TestOffscreenRenderRouting:
    """Verify that render_offscreen_rgba routes correctly based on scene type.

    P0.2 fix: The old code probed for a nonexistent module-level
    ``_forge3d.render_rgba`` function, so the native path was never
    reachable.  The corrected code checks whether ``scene`` is a native
    ``Scene`` instance and calls ``scene.render_rgba()`` directly.
    """

    @pytest.mark.parametrize("scene", [None, "not a scene", 42, {"fake": "scene"}])
    def test_fallback_used_when_no_scene(self, scene, monkeypatch):
        from forge3d.helpers import offscreen
        import numpy as np

        fallback = offscreen._fallback_render_rgba
        received = []

        def observed_fallback(width, height, **kwargs):
            received.append(kwargs["scene"])
            return fallback(width, height, **kwargs)

        monkeypatch.setattr(offscreen, "_fallback_render_rgba", observed_fallback)
        result = offscreen.render_offscreen_rgba(16, 12, scene=scene)
        assert received == [scene]
        assert result.shape == (12, 16, 4)
        assert result.dtype == np.uint8

    def test_render_rgba_is_instance_method_not_module_function(self, monkeypatch):
        """render_rgba must be on Scene instances, NOT on the native module.

        This is the root cause of the P0.2 bug: the old offscreen code
        checked ``hasattr(_native, 'render_rgba')`` which was always
        False because render_rgba is a Scene method, not a module-level
        function.
        """
        # Module-level render_rgba must NOT exist
        assert not hasattr(_native, "render_rgba"), (
            "_forge3d.render_rgba should not exist at module level; "
            "it is an instance method on Scene"
        )
        # Instance-level render_rgba MUST exist
        assert hasattr(_native.Scene, "render_rgba"), (
            "Scene.render_rgba must exist as an instance method"
        )

        from forge3d.helpers import offscreen

        result = object()

        class NativeScene:
            def render_rgba(self, **kwargs):
                assert kwargs == {"certificate": False, "cache": None}
                return result

        monkeypatch.setattr(offscreen, "get_native_symbol", lambda name: NativeScene)
        assert offscreen.render_offscreen_rgba(4, 4, scene=NativeScene()) is result


# ===========================================================================
# Section 13: P0.2 MSAA setter routing contracts
# ===========================================================================
class TestMsaaSetterRouting:
    """Verify that set_msaa_samples is NOT a module-level function.

    P0.2 fix: viewer.py previously probed for ``_forge3d.set_msaa_samples``
    at module level, which never existed.  ``set_msaa_samples`` is an
    instance method on ``Scene``.  The dead probe has been removed.
    """

    def test_set_msaa_samples_not_on_module(self):
        """_forge3d must NOT have a module-level set_msaa_samples."""
        assert not hasattr(_native, "set_msaa_samples"), (
            "_forge3d.set_msaa_samples should not exist at module level; "
            "it is an instance method on Scene"
        )

    def test_viewer_set_msaa_validates_samples(self):
        """viewer.set_msaa rejects invalid sample counts."""
        from forge3d.viewer import set_msaa
        import pytest as _pt
        with _pt.raises(ValueError, match="Unsupported MSAA"):
            set_msaa(3)
        with _pt.raises(ValueError, match="Unsupported MSAA"):
            set_msaa(16)

    def test_viewer_set_msaa_accepts_valid_samples(self):
        """viewer.set_msaa accepts standard MSAA sample counts."""
        from forge3d.viewer import set_msaa
        for n in (1, 2, 4, 8):
            result = set_msaa(n)
            assert result == n


# ===========================================================================
# Section 13b: BOP-P2-02 TerrainRenderer height streaming API contract
# ===========================================================================
class TestTerrainRendererHeightStreamingContract:
    """Class-level contract for the clipmap height-streaming runtime API.

    BOP-P2-02: ClipmapStreamer + AsyncTileLoader + HeightMosaic are wired to
    TerrainRenderer height-texture updates through these methods. Behavior
    coverage (fly-through, bounded memory, convergence) lives in
    tests/test_terrain_clipmap_streaming.py.
    """

    def test_terrain_renderer_streaming_methods_exist(self):
        """All height-streaming methods must exist on TerrainRenderer."""
        _assert_expected_symbols(
            _native.TerrainRenderer,
            [
                "enable_height_streaming",
                "disable_height_streaming",
                "stream_height_tiles",
                "height_streaming_stats",
            ],
            label="TerrainRenderer height-streaming methods",
        )

    def test_terrain_renderer_exports_anamnesis_cache_report(self):
        _assert_expected_symbols(
            _native.TerrainRenderer, ["last_anamnesis_cache_report"],
            label="ANAMNESIS cache report",
        )

    def test_anamnesis_private_snapshot_helper_is_registered(self):
        _assert_expected_symbols(
            _native, ["_anamnesis_snapshot_recipes", "_anamnesis_prepare_context", "_anamnesis_prepare_label_scene", "_anamnesis_packed_snapshot"],
            label="ANAMNESIS private recipe snapshot", value_kind="callable",
        )
        assert "_anamnesis_snapshot_recipes" not in f3d.__all__
        assert not hasattr(f3d, "_anamnesis_snapshot_recipes")
        assert "_anamnesis_prepare_context" not in f3d.__all__
        assert not hasattr(f3d, "_anamnesis_prepare_context")
        for name in ("_anamnesis_prepare_label_scene", "_anamnesis_packed_snapshot", "_AnamnesisPackedSnapshot", "_LabelCompositor"):
            assert name not in f3d.__all__
            assert not hasattr(f3d, name)
        assert "*, linear_light=False" in _native._anamnesis_prepare_label_scene.__text_signature__
        assert callable(_native._LabelCompositor._render_rgba_linear)

    def test_anamnesis_private_signature_helper_is_registered(self):
        assert callable(_native._anamnesis_plain_key)
        assert "_anamnesis_plain_key" not in f3d.__all__
        assert not hasattr(f3d, "_anamnesis_plain_key")

    def test_linear_vector_modes_extend_existing_native_signatures(self):
        for name in ("vector_render_polygons_fill_py", "vector_render_oit_py", "vector_render_oit_edl_py"):
            assert getattr(f3d, name) is getattr(_native, name)
            assert "*, linear_light=False" in getattr(_native, name).__text_signature__

    def test_anamnesis_resource_probe_is_registered(self):
        _assert_expected_symbols(
            _native.TerrainRenderer,
            ["_anamnesis_resource_fingerprint", "_anamnesis_default_resource_fingerprint"],
            label="ANAMNESIS native scene resource identity",
        )


class TestTerrainRendererInteractiveContract:
    def test_fixed_frame_entry_and_diagnostics_exist(self):
        _assert_expected_symbols(_native.TerrainRenderer,
            ["render_interactive", "interactive_pipeline_info"],
            label="TerrainRenderer native interactive frame methods")


# ===========================================================================
# Section 14: P1.1 SSGI/SSR settings wiring behavior tests
# ===========================================================================
class TestSsgiSsrSettingsWiring:
    """Verify SSGI and SSR settings affect runtime state.

    P1.1: These are behavior tests, not just symbol-existence checks.
    They prove that constructing SSGISettings/SSRSettings with different
    parameters produces observably different state, and that Scene exposes
    the methods needed to apply them.
    """

    # ---- SSGI settings behavior ----

    def test_ssgi_settings_defaults(self):
        """SSGISettings() has documented default values."""
        s = _native.SSGISettings()
        assert s.ray_steps == 24
        assert s.intensity == pytest.approx(1.0)
        assert s.ray_radius == pytest.approx(5.0)

    def test_ssgi_settings_all_fields_accessible(self):
        """All SSGISettings fields are readable after construction."""
        s = _native.SSGISettings(
            ray_steps=32,
            ray_radius=4.0,
            ray_thickness=0.5,
            intensity=2.0,
            temporal_alpha=0.8,
            use_half_res=True,
            ibl_fallback=0.3,
        )
        assert s.ray_steps == 32
        assert s.ray_radius == pytest.approx(4.0)
        assert s.ray_thickness == pytest.approx(0.5)
        assert s.intensity == pytest.approx(2.0)
        assert s.temporal_alpha == pytest.approx(0.8)
        assert s.use_half_res is True
        assert s.ibl_fallback == pytest.approx(0.3)

    # ---- SSR settings behavior ----

    def test_ssr_settings_defaults(self):
        """SSRSettings() has documented default values."""
        s = _native.SSRSettings()
        assert s.max_steps == 48
        assert s.intensity == pytest.approx(1.0)

    def test_ssr_settings_all_fields_accessible(self):
        """All SSRSettings fields are readable after construction."""
        s = _native.SSRSettings(
            max_steps=96,
            max_distance=200.0,
            thickness=0.3,
            stride=2.0,
            intensity=0.8,
            roughness_fade=0.5,
            edge_fade=0.1,
            temporal_alpha=0.85,
        )
        assert s.max_steps == 96
        assert s.max_distance == pytest.approx(200.0)
        assert s.thickness == pytest.approx(0.3)
        assert s.stride == pytest.approx(2.0)
        assert s.intensity == pytest.approx(0.8)
        assert s.roughness_fade == pytest.approx(0.5)
        assert s.edge_fade == pytest.approx(0.1)
        assert s.temporal_alpha == pytest.approx(0.85)

    # ---- Scene integration methods ----

    @pytest.mark.parametrize("effect", ["ssgi", "ssr", "bloom"])
    def test_scene_has_ssgi_methods(self, effect):
        _assert_expected_symbols(
            _native.Scene,
            [
                f"enable_{effect}",
                f"disable_{effect}",
                f"is_{effect}_enabled",
                f"set_{effect}_settings",
                f"get_{effect}_settings",
            ],
            label=f"Scene {effect} methods",
            value_kind="callable",
        )

    def test_scene_has_native_text_halo_method(self):
        """Scene must expose native SDF text quads with halo fields."""
        assert hasattr(_native.Scene, "add_native_text_rect_uv_halo")
        assert callable(getattr(_native.Scene, "add_native_text_rect_uv_halo"))

    def test_terrain_params_exposes_screen_space_settings(self):
        """TerrainRenderParams must expose decoded SSAO/SSGI/SSR/TAA settings."""
        assert hasattr(_native.TerrainRenderParams, "screen_space_settings")
        assert callable(getattr(_native.TerrainRenderParams, "screen_space_settings"))

    def test_terrain_params_exposes_terrain_shading_model(self):
        assert hasattr(_native.TerrainRenderParams, "terrain_shading_model")

    def test_terrain_params_reports_decoded_albedo_compositing(self):
        from forge3d.terrain_params import MaterialLayerSettings, make_terrain_params_config

        config = make_terrain_params_config(
            size_px=(64, 64), render_scale=1.0, terrain_span=32.0,
            msaa_samples=1, z_scale=1.0, exposure=1.0, domain=(0.0, 1.0),
            materials=MaterialLayerSettings(albedo_path="drape.png"),
        )
        assert _native.TerrainRenderParams(config)._albedo_linear_light is False
        config.materials.albedo_linear_light = True
        params = _native.TerrainRenderParams(config)
        assert params._albedo_linear_light is True
        assert params.material_map_paths["albedo"] == "drape.png"

    def test_terrain_camera_projection_registered_and_stubbed(self):
        import ast
        from pathlib import Path
        import forge3d

        assert forge3d.TerrainRenderParams is _native.TerrainRenderParams
        assert callable(_native.TerrainRenderParams.project_terrain_points)
        assert callable(_native.TerrainRenderParams._project_terrain_point_array)
        assert callable(_native.TerrainRenderParams.project_terrain_depth)
        assert callable(_native.TerrainRenderParams.unproject_terrain_depth)
        stub = Path(forge3d.__file__).with_name("__init__.pyi")
        module = ast.parse(stub.read_text(encoding="utf-8"))
        params = next(node for node in module.body
                      if isinstance(node, ast.ClassDef) and node.name == "TerrainRenderParams")
        methods={node.name for node in params.body if isinstance(node,ast.FunctionDef)}
        assert {"project_terrain_points","project_terrain_depth","unproject_terrain_depth"}<=methods
        assert "_project_terrain_point_array" in methods



# ===========================================================================
# Section 16: P1.3 Terrain Analysis API (Option A: TerrainSpike methods)
# ===========================================================================
class TestTerrainAnalysisApi:
    """Verify terrain analysis via TerrainSpike methods (Option A).

    Decision: expose analysis through TerrainSpike instance methods rather
    than module-level functions to avoid duplicate implementations.
    The private ``_compute_slope_deg()`` in render.py stays private.
    """

    def test_terrain_spike_analysis_methods_exist_on_class(self):
        """TerrainSpike exposes analysis methods even when runtime GPU is absent."""
        assert hasattr(_native, "TerrainSpike")
        assert callable(getattr(_native.TerrainSpike, "slope_aspect_compute", None))
        assert callable(getattr(_native.TerrainSpike, "contour_extract", None))

    def _make_spike(self):
        if not _TERRAIN_SPIKE_AVAILABLE:
            pytest.skip("TerrainSpike behavior tests require a GPU-backed device")
        return _native.TerrainSpike(64, 64)

    # ---- slope_aspect_compute ----

    def test_slope_flat_surface(self):
        """Flat surface produces zero slope everywhere."""
        import numpy as np
        ts = self._make_spike()
        heights = np.zeros(64 * 64, dtype=np.float32)
        slopes, _ = ts.slope_aspect_compute(heights, 64, 64)
        assert slopes.shape == (64 * 64,)
        assert slopes.max() == pytest.approx(0.0, abs=1e-5)

    def test_slope_east_ramp(self):
        """East-facing ramp at 45 degrees produces slope ~45."""
        import numpy as np
        ts = self._make_spike()
        heights = np.zeros(64 * 64, dtype=np.float32)
        for y in range(64):
            for x in range(64):
                heights[y * 64 + x] = float(x)
        slopes, _ = ts.slope_aspect_compute(heights, 64, 64)
        assert slopes.min() == pytest.approx(45.0, abs=0.1)

    @pytest.mark.parametrize(
        ("count", "size", "message"),
        [(100, 64, "does not match dimensions"), (4, 2, "must be at least 3")],
        ids=["wrong-array-size", "grid-too-small"],
    )
    def test_slope_rejects_wrong_size(self, count, size, message):
        import numpy as np

        spike = self._make_spike()
        with pytest.raises(RuntimeError, match=message):
            spike.slope_aspect_compute(np.zeros(count, dtype=np.float32), size, size)

    # ---- contour_extract ----

    def test_contour_gaussian(self):
        """Gaussian hill produces contours at requested levels."""
        import numpy as np
        import math
        ts = self._make_spike()
        heights = np.zeros(64 * 64, dtype=np.float32)
        cx, cy = 32.0, 32.0
        for y in range(64):
            for x in range(64):
                dx, dy = x - cx, y - cy
                heights[y * 64 + x] = 100.0 * math.exp(-(dx * dx + dy * dy) / 200.0)
        result = ts.contour_extract(heights, 64, 64, levels=[10.0, 50.0, 90.0])
        assert isinstance(result, dict)
        assert result["polyline_count"] > 0
        assert result["total_points"] > 0
        assert len(result["polylines"]) == result["polyline_count"]

    def test_contour_rejects_empty_levels(self):
        """contour_extract rejects empty levels list."""
        import numpy as np
        ts = self._make_spike()
        heights = np.zeros(64 * 64, dtype=np.float32)
        with pytest.raises(Exception):
            ts.contour_extract(heights, 64, 64, levels=[])

    def test_contour_no_crossing(self):
        """Flat surface at 0 with level=50 produces no contours."""
        import numpy as np
        ts = self._make_spike()
        heights = np.zeros(64 * 64, dtype=np.float32)
        result = ts.contour_extract(heights, 64, 64, levels=[50.0])
        assert result["polyline_count"] == 0
        assert result["total_points"] == 0

# ===========================================================================
# Section 17: Point Cloud Buffer (P2.1)
# ===========================================================================
class TestPointCloudBuffer:
    """P2.1: PointBuffer CPU-to-GPU data interleaving."""

    # ---- Compact interleaving (6 floats/point) ----

    def test_create_gpu_buffer_empty(self):
        """Empty PointBuffer produces an empty buffer."""
        import numpy as np
        pb = _native.PointBuffer([], None)
        gpu = pb.create_gpu_buffer()
        assert isinstance(gpu, np.ndarray)
        assert gpu.dtype == np.float32
        assert gpu.shape == (0,)

    def test_create_gpu_buffer_positions_only(self):
        """Positions without colors default to white (1.0, 1.0, 1.0)."""
        positions = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        pb = _native.PointBuffer(positions, None)
        gpu = pb.create_gpu_buffer()
        assert pb.point_count == 2
        assert pb.gpu_byte_size() == gpu.nbytes == 48
        assert gpu.shape == (12,)  # 2 points * 6 floats
        assert gpu[0] == pytest.approx(1.0)
        assert gpu[3] == pytest.approx(1.0)  # r = white
        assert gpu[6] == pytest.approx(4.0)

    def test_create_gpu_buffer_anchored_preserves_earth_scale_offset(self):
        pb = _native.PointBuffer(
            [6378137.00025, 0.0, 0.0, 6378137.00050, 0.0, 0.0],
            None,
        )
        gpu = pb.create_gpu_buffer_anchored((6378137.0, 0.0, 0.0))
        assert gpu[0] == pytest.approx(0.00025, abs=1e-6)
        assert gpu[6] == pytest.approx(0.00050, abs=1e-6)

    def test_create_gpu_buffer_with_colors(self):
        """Positions + colors properly interleaved, colors normalised."""
        positions = [10.0, 20.0, 30.0]
        colors = [255, 0, 128]
        pb = _native.PointBuffer(positions, colors)
        gpu = pb.create_gpu_buffer()
        assert gpu.shape == (6,)
        assert gpu[3] == pytest.approx(1.0)          # r
        assert gpu[4] == pytest.approx(0.0)           # g
        assert gpu[5] == pytest.approx(128 / 255.0, rel=1e-3)  # b

    # ---- Viewer-compatible interleaving (12 floats/point = 48 bytes) ----

    def test_create_viewer_gpu_buffer_empty(self):
        """Empty buffer returns empty viewer buffer."""
        pb = _native.PointBuffer([], None)
        vgpu = pb.create_viewer_gpu_buffer([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        assert vgpu.shape == (0,)

    def test_create_viewer_gpu_buffer_layout(self):
        """Each viewer point occupies twelve lanes in PointInstance3D order."""
        pb = _native.PointBuffer([5.0, 100.0, 10.0, 6.0, 20.0, 9.0, 3.0, 40.0, 7.0], None)
        vgpu = pb.create_viewer_gpu_buffer([0.0, 0.0, 0.0], [10.0, 200.0, 20.0])

        assert vgpu.shape == (36,)
        assert vgpu.nbytes == 3 * 48
        assert vgpu.reshape(3, 12).tolist() == [
            pytest.approx([5, 100, 10, 0.5, 1, 1, 1, 0.5, 1, 0, 0, 0]),
            pytest.approx([6, 20, 9, 0.1, 1, 1, 1, 0.5, 1, 0, 0, 0]),
            pytest.approx([3, 40, 7, 0.2, 1, 1, 1, 0.5, 1, 0, 0, 0]),
        ]

    def test_create_viewer_gpu_buffer_with_colors(self):
        """Viewer buffer includes normalised colors."""
        pb = _native.PointBuffer([0.0, 50.0, 0.0], [128, 64, 255])
        vgpu = pb.create_viewer_gpu_buffer([0.0, 0.0, 0.0], [0.0, 100.0, 0.0])
        assert vgpu[4] == pytest.approx(128 / 255.0, rel=1e-3)
        assert vgpu[5] == pytest.approx(64 / 255.0, rel=1e-3)
        assert vgpu[6] == pytest.approx(1.0)

    # ---- Validation ----

    def test_validation_bad_positions(self):
        """Positions length not divisible by 3 raises ValueError."""
        with pytest.raises(ValueError, match="multiple of 3"):
            _native.PointBuffer([1.0, 2.0], None)

    def test_validation_bad_colors(self):
        """Colors length mismatch raises ValueError."""
        with pytest.raises(ValueError, match="does not match"):
            _native.PointBuffer([1.0, 2.0, 3.0], [255, 0])

    # ---- CPU fallback intact ----

    def test_cpu_fallback_intact(self):
        """Pure-Python PointCloudRenderer still importable and usable."""
        from forge3d.pointcloud import PointCloudRenderer
        renderer = PointCloudRenderer()
        assert renderer.point_budget == 5_000_000


# ===========================================================================
# Section 18: COPC LAZ Decompression (P2.2)
# ===========================================================================
class TestCopcLazDecompression:
    """P2.2: LAZ decompression feature gate and fixture-based validation."""

    # ---- Feature gate checks ----

    def test_copc_laz_enabled_function_exists(self):
        """copc_laz_enabled() is callable from the native module."""
        assert hasattr(_native, "copc_laz_enabled")
        result = _native.copc_laz_enabled()
        assert isinstance(result, bool)

    # ---- Fixture-based LAZ decompression validation ----

    def _fixture_path(self):
        import os
        return os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "assets", "lidar", "MtStHelens.laz",
        )

    def test_read_laz_returns_tuple(self):
        """Native LAZ metadata includes a positive point count and three valid samples."""
        import math

        result = _native.read_laz_points_info(self._fixture_path())
        assert isinstance(result, tuple)
        point_count, coords, _ = result
        assert isinstance(point_count, int)
        assert point_count > 0
        assert len(coords) == 9
        assert all(math.isfinite(coord) for coord in coords)

        # The fixture uses NAD83 State Plane Washington South (US feet).
        x, y, z = coords[:3]
        assert 1_100_000 < x < 1_400_000, f"Unexpected X: {x}"
        assert 200_000 < y < 500_000, f"Unexpected Y: {y}"
        assert 0 < z < 15_000, f"Unexpected Z: {z}"

    def test_laz_attributes_include_classification_and_intensity(self):
        """Native LAZ samples expose per-point classification and intensity attributes."""
        result = _native.read_laz_point_attributes(self._fixture_path(), 3)
        assert result["point_count"] > 0
        assert len(result["coords"]) == 9
        assert len(result["intensities"]) == 3
        assert len(result["classifications"]) == 3
        assert all(isinstance(v, int) for v in result["classifications"])

    def test_read_laz_nonexistent_file_raises(self):
        """Reading a nonexistent file raises IOError."""
        with pytest.raises(IOError):
            _native.read_laz_points_info("/nonexistent/path.laz")

    def test_read_laz_invalid_file_raises(self):
        """Reading a non-LAZ file raises an error."""
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".laz", delete=False) as f:
            f.write(b"not a laz file at all")
            tmp = f.name
        try:
            with pytest.raises(Exception):
                _native.read_laz_points_info(tmp)
        finally:
            os.unlink(tmp)


# ===========================================================================
# Section 19: Label Bindings (P2.3)
# ===========================================================================
class TestLabelBindings:
    """P2.3: LabelStyle and LabelFlags PyO3 bindings."""

    def test_label_style_defaults(self):
        """Default LabelStyle matches Rust LabelStyle::default() values."""
        s = _native.LabelStyle()
        assert s.size == pytest.approx(14.0)
        assert isinstance(s.color, tuple)
        assert s.color == pytest.approx((0.1, 0.1, 0.1, 1.0))
        assert s.halo_color == pytest.approx((1.0, 1.0, 1.0, 0.8))
        assert s.halo_width == pytest.approx(1.5)
        assert s.priority == 0
        assert s.min_depth == pytest.approx(0.0)
        assert s.max_depth == pytest.approx(1.0)
        assert s.depth_fade == pytest.approx(0.0)
        assert s.min_zoom == pytest.approx(0.0)
        assert s.max_zoom == pytest.approx(3.4028235e38)
        assert s.rotation == pytest.approx(0.0)
        assert s.offset == pytest.approx((0.0, 0.0))
        assert s.horizon_fade_angle == pytest.approx(5.0)

    def test_label_flags_defaults(self):
        """Each native flag starts disabled and can be enabled independently."""
        flags = _native.LabelFlags()
        assert flags.underline is flags.small_caps is flags.leader is False
        flags.underline = True
        assert flags.underline is True and flags.small_caps is flags.leader is False
        flags.small_caps = True
        assert flags.small_caps is True and flags.leader is False
        flags.leader = True
        assert flags.underline is flags.small_caps is flags.leader is True

    def test_label_style_set_fields(self):
        """Write and read back each LabelStyle field."""
        s = _native.LabelStyle()
        s.size = 24.0
        assert s.size == pytest.approx(24.0)

        s.color = (1.0, 0.0, 0.0, 0.5)
        assert s.color == pytest.approx((1.0, 0.0, 0.0, 0.5))

        s.halo_color = (0.0, 0.0, 0.0, 1.0)
        assert s.halo_color == pytest.approx((0.0, 0.0, 0.0, 1.0))

        s.halo_width = 3.0
        assert s.halo_width == pytest.approx(3.0)

        s.priority = 10
        assert s.priority == 10

        s.min_depth = 0.1
        assert s.min_depth == pytest.approx(0.1)

        s.max_depth = 0.9
        assert s.max_depth == pytest.approx(0.9)

        s.depth_fade = 0.5
        assert s.depth_fade == pytest.approx(0.5)

        s.min_zoom = 2.0
        assert s.min_zoom == pytest.approx(2.0)

        s.max_zoom = 100.0
        assert s.max_zoom == pytest.approx(100.0)

        s.rotation = 1.57
        assert s.rotation == pytest.approx(1.57)

        s.offset = (10.0, -5.0)
        assert s.offset == pytest.approx((10.0, -5.0))

        s.horizon_fade_angle = 15.0
        assert s.horizon_fade_angle == pytest.approx(15.0)

    def test_label_style_from_kwargs(self):
        """Construct LabelStyle with keyword arguments."""
        flags = _native.LabelFlags(underline=True, leader=True)
        s = _native.LabelStyle(
            size=20.0,
            color=(1.0, 0.5, 0.0, 1.0),
            halo_width=2.0,
            priority=5,
            rotation=0.5,
            offset=(8.0, 4.0),
            flags=flags,
            horizon_fade_angle=10.0,
        )
        assert s.size == pytest.approx(20.0)
        assert s.color == pytest.approx((1.0, 0.5, 0.0, 1.0))
        assert s.halo_width == pytest.approx(2.0)
        assert s.priority == 5
        assert s.rotation == pytest.approx(0.5)
        assert s.offset == pytest.approx((8.0, 4.0))
        assert s.flags.underline is True
        assert s.flags.small_caps is False
        assert s.flags.leader is True
        assert s.horizon_fade_angle == pytest.approx(10.0)


def test_scene_stub_matches_runtime():
    """P0.5: Verify that __init__.pyi Scene stubs match runtime Scene methods.

    Every ``def <name>`` declared in the Scene class inside __init__.pyi
    must be present as a callable attribute on the native Scene class.
    """
    import pathlib, re

    stub_path = (
        pathlib.Path(__file__).resolve().parent.parent
        / "python" / "forge3d" / "__init__.pyi"
    )
    assert stub_path.exists(), f"Stub file not found: {stub_path}"

    text = stub_path.read_text(encoding="utf-8")

    # Extract method names from the Scene class block in the stub.
    # The Scene class starts with "class Scene:" and ends at the next
    # top-level class/def/variable.
    scene_match = re.search(r"^class Scene.*?:", text, re.MULTILINE)
    assert scene_match, "Could not find 'class Scene' in __init__.pyi"

    scene_start = scene_match.end()
    # Find the end of the Scene class: next top-level class or end of file
    next_class = re.search(r"^class \w", text[scene_start:], re.MULTILINE)
    scene_block = text[scene_start: scene_start + next_class.start()] if next_class else text[scene_start:]

    stub_methods = set(re.findall(r"^\s+def (\w+)\(", scene_block, re.MULTILINE))
    # Exclude dunder methods
    stub_methods = {m for m in stub_methods if not m.startswith("_")}

    assert len(stub_methods) >= 10, (
        f"Only found {len(stub_methods)} stub methods -- parsing may be wrong"
    )

    missing = []
    for method_name in sorted(stub_methods):
        if not hasattr(_native.Scene, method_name):
            missing.append(method_name)

    assert not missing, (
        f"Stub declares methods not found on native Scene: {missing}"
    )


def test_sequence_result_has_additive_bypass_reason():
    from pathlib import Path
    from forge3d.anamnesis import SequenceResult
    assert SequenceResult.__dataclass_fields__["bypass_reason"].default is None
    stub = Path(__file__).resolve().parents[1] / "python/forge3d/anamnesis.pyi"
    assert "bypass_reason: str | None" in stub.read_text(encoding="utf-8")
