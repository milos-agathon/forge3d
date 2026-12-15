"""P0.2/M3 Shadow Technique Selection Tests.

Tests that shadow technique CLI validation works correctly and that
different techniques (including VSM/EVSM/MSM) produce visually different outputs.
"""

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from _terrain_runtime import (
    HARDWARE_DEVICE_TYPES,
    SOFTWARE_ADAPTER_TOKENS,
    terrain_rendering_available,
)
from forge3d.terrain_params import ShadowSettings
from forge3d.config import ShadowParams, _SHADOW_TECHNIQUES, validate_shadow_technique, load_renderer_config


def test_shadow_depth_height_curve_uses_receiver_primitives():
    source = (
        Path(__file__).parent.parent / "src" / "shaders" / "terrain_shadow_depth.wgsl"
    ).read_text(encoding="utf-8")

    assert "curved = det_pow(t, power);" in source
    assert "curved = pow(t, power);" not in source
    assert "curved = height_curve_lut_sample(t);" in source
    assert "return det_mix(t, curved, strength);" in source


def test_shadow_slab_matches_between_depth_caster_and_fragment_lookup():
    """Both shadow sides must describe the same vertical slab.

    The bug this locks: the depth caster compressed elevation into a
    one-metre ``z_scale`` slab, so a sun ray exited it after a few metres of
    horizontal travel and nothing could occlude anything. Metre relief is
    centred on zero on both sides now, and the y-up branch keeps absolute
    elevation on both sides.
    """
    root = Path(__file__).parent.parent
    depth = (root / "src" / "shaders" / "terrain_shadow_depth.wgsl").read_text(
        encoding="utf-8"
    )
    pbr = (root / "src" / "shaders" / "terrain_pbr_pom.wgsl").read_text(
        encoding="utf-8"
    )

    assert "let world_z = det_barrier((height_curved - 0.5) * height_range) * z_scale;" in depth
    assert "let shadow_z = det_barrier((h_curved - 0.5) * h_range) * h_exag;" in pbr
    assert "let world_z = height_curved * z_scale;" not in depth
    assert "let shadow_z = h_curved * h_exag;" not in pbr

    assert "let world_height = det_mix(height_min, height_max, height_curved) * z_scale;" in depth
    assert (
        "vec3<f32>(world_xy.x, world_height, world_xy.y), u_shadow.grid_params.y != 0.0,"
        in " ".join(depth.split())
    )
    # The mesh branch returns before the screen-space height reconstruction.
    # Y-up must select the interpolated world position with absolute elevation.
    receiver = pbr.split("fn normalize_for_shadow(", 1)[1].split("\n}", 1)[0]
    mesh = receiver.split("if (camera_mode == 1u || camera_mode == 2u) {", 1)[1].split("}", 1)[0]
    assert (
        "return select( vec3<f32>(world_pos.x, world_pos.y, world_pos.z - "
        "det_barrier(h_center * h_exag)), world_pos, camera_mode == 2u, );"
        in " ".join(mesh.split())
    )


def test_stylized_direct_diffuse_reads_raw_csm_visibility():
    """The [0.30, 1.0] direct clamp must consume CSM visibility, not the
    IBL-softened factor (which is capped at 0.8-1 and hid cast shadows)."""
    pbr = (
        Path(__file__).parent.parent / "src" / "shaders" / "terrain_pbr_pom.wgsl"
    ).read_text(encoding="utf-8")

    assert "let shadow_clamped = direct_shadow_factor(shadow_visibility);" in pbr
    assert "let shadow_clamped = max(shadow_factor, 0.30);" not in pbr


@pytest.mark.skipif(
    not terrain_rendering_available(),
    reason="no terrain-safe GPU for the engine's render path",
)
def test_mapscene_shadows_darken_terrain_behind_a_cliff(tmp_path):
    """The production MapScene path must actually cast a terrain shadow.

    A step DEM puts an 800 m cliff beside flat ground. With CSM enabled the
    flat low side must darken substantially while the high side stays put; a
    shader that silently loses the shadow slab produces identical frames.
    """
    import forge3d as f3d

    dem = np.zeros((128, 128), dtype=np.float32)
    dem[:, 64:] = 800.0
    source = tmp_path / "step.npy"
    np.save(source, dem)
    # Compass azimuth 135 (south-east, the high side is sunward), elevation 30.
    azimuth, elevation = math.radians(135.0), math.radians(30.0)
    sun_direction = (
        math.cos(elevation) * math.sin(azimuth),
        math.sin(elevation),
        math.cos(elevation) * math.cos(azimuth),
    )

    def render(enabled: bool) -> np.ndarray:
        scene = f3d.MapScene(
            terrain=f3d.TerrainSource(
                path=source,
                crs="EPSG:32632",
                metadata={"bounds": [0.0, 0.0, 2000.0, 2000.0]},
            ),
            lighting=f3d.LightingPreset(
                # MapScene takes the sun from sun_direction; a settings["sun"]
                # mapping only contributes its colour.
                sun_direction=sun_direction,
                settings={
                    "renderer_config": {
                        "shadows": {
                            "enabled": enabled,
                            "technique": "hard",
                            "map_size": 1024,
                            "cascades": 3,
                        }
                    },
                    "exaggeration": 1.0,
                },
            ),
            output=f3d.OutputSpec(256, 256),
        )
        assert not scene.compile_plan().validation_report.render_blocked()
        path = tmp_path / f"shadow-{enabled}.png"
        scene.render(str(path))
        return f3d.png_to_numpy(str(path))[..., :3].astype(np.float64)

    without = render(False)
    with_shadow = render(True)
    low_off = float(without[:, :128].mean())
    low_on = float(with_shadow[:, :128].mean())
    high_off = float(without[:, 128:].mean())
    high_on = float(with_shadow[:, 128:].mean())

    assert low_on < low_off * 0.90, (
        f"the cliff must shadow the low ground: {low_off:.2f} -> {low_on:.2f}"
    )
    assert abs(high_on - high_off) <= high_off * 0.02 + 1.0, (
        f"the unshadowed high ground must stay put: {high_off:.2f} -> {high_on:.2f}"
    )
    changed = np.abs(without - with_shadow).sum(axis=2) > 8
    assert changed.mean() > 0.20, f"shadows changed only {changed.mean():.1%} of the frame"


def test_viewer_csm_allocation_and_rebuild_are_technique_aware():
    root = Path(__file__).parent.parent
    init = (root / "src" / "viewer" / "terrain" / "scene" / "pipeline_init.rs").read_text(
        encoding="utf-8"
    )
    update = (root / "src" / "viewer" / "terrain" / "scene" / "core.rs").read_text(
        encoding="utf-8"
    )
    bindings = (
        root / "src" / "viewer" / "terrain" / "render" / "helpers.rs"
    ).read_text(encoding="utf-8")

    assert "enable_evsm: requires_moments" in init
    assert "existing.config.enable_evsm == requires_moments" in init
    assert "if requires_moments" in init
    assert init.index("self.pbr_bind_group = None") < init.index(
        "self.csm_renderer = Some(replacement.csm_renderer)"
    )
    assert "validate_shadow_allocation_budget(" in update
    assert "requires_moments," in update
    assert "csm.moment_binding_view()" in bindings
    parser = (
        root / "src" / "viewer" / "terrain" / "pbr_renderer" / "mod.rs"
    ).read_text(encoding="utf-8")
    assert 'name.eq_ignore_ascii_case("none")' in parser
    assert "ShadowTechnique::from_name(name)" in parser
    assert "technique.requires_moments()" in parser


def test_shadow_replacements_release_dependents_before_tracked_owners():
    root = Path(__file__).parent.parent
    blur = (root / "src" / "shadows" / "blur_pass.rs").read_text(encoding="utf-8")
    resize = blur.split("fn ensure_intermediate_texture", 1)[1].split(
        "/// Execute two-pass", 1
    )[0]
    owner = resize.index("self.intermediate_texture = Some(texture)")
    for dependent in (
        "self.bind_groups = None",
        "self.intermediate_view = None",
        "self.moment_view = None",
        "self.current_atlas_id = None",
    ):
        assert resize.index(dependent) < owner, dependent

    setup = (
        root / "src" / "terrain" / "renderer" / "shadows" / "setup.rs"
    ).read_text(encoding="utf-8")
    replace = setup.split("fn ensure_shadow_atlas", 1)[1].split(
        "pub(in crate::terrain::renderer) fn prepare_shadow_setup", 1
    )[0]
    staged = replace.index("let replacement =")
    owner = replace.index("self.csm_renderer = replacement")
    assert staged < replace.index("media.invalidate_shadow_inputs()") < owner
    assert staged < replace.index("self.moment_pass = None") < owner
    assert staged < replace.index("self.moment_blur_pass = None") < owner

    viewer = (
        root / "src" / "viewer" / "terrain" / "scene" / "pipeline_init.rs"
    ).read_text(encoding="utf-8")
    replace = viewer.split("let replacement = ShadowResources", 1)[1].split(
        'println!("[terrain_scene] Shadows initialized',
        1,
    )[0]
    owner = replace.index("self.csm_renderer = Some(replacement.csm_renderer)")
    assert replace.index("self.pbr_bind_group = None") < owner
    assert replace.index("self.moment_pass = None") < owner
    assert replace.index("self.moment_blur_pass = None") < owner
    assert owner < replace.index("self.moment_pass = replacement.moment_pass")
    assert owner < replace.index(
        "self.moment_blur_pass = replacement.moment_blur_pass"
    )


class TestShadowTechniqueValidation:
    """Test shadow technique validation in terrain_params.py."""

    # P0.2/M3: All shadow techniques are now supported (including VSM/EVSM/MSM)
    SUPPORTED_TECHNIQUES = ["hard", "pcf", "pcss", "vsm", "evsm", "msm", "none"]
    # CSM is the pipeline, not a technique - should raise clear error
    UNSUPPORTED_TECHNIQUES = ["csm"]

    def _make_shadow_settings(self, technique: str) -> ShadowSettings:
        """Helper to create ShadowSettings with given technique."""
        return ShadowSettings(
            enabled=True,
            technique=technique,
            resolution=2048,
            cascades=3,
            max_distance=4000.0,
            softness=1.5,
            intensity=0.8,
            slope_scale_bias=0.001,
            depth_bias=0.0005,
            normal_bias=0.0002,
            min_variance=1e-4,
            light_bleed_reduction=0.5,
            evsm_exponent=40.0,
            fade_start=1.0,
        )

    @pytest.mark.parametrize("technique", SUPPORTED_TECHNIQUES)
    def test_technique_validation_accepts_supported(self, technique: str):
        """All supported techniques should validate without error."""
        settings = self._make_shadow_settings(technique)
        # Technique should be normalized to uppercase
        assert settings.technique == technique.upper()

    @pytest.mark.parametrize("technique", SUPPORTED_TECHNIQUES)
    def test_technique_validation_case_insensitive(self, technique: str):
        """Technique validation should be case-insensitive."""
        for variant in [technique.lower(), technique.upper(), technique.capitalize()]:
            settings = self._make_shadow_settings(variant)
            assert settings.technique == technique.upper()

    def test_unsupported_technique_raises_error(self):
        """Unsupported techniques should raise ValueError with helpful message."""
        with pytest.raises(ValueError) as exc_info:
            self._make_shadow_settings("invalid_technique")
        
        error_msg = str(exc_info.value)
        assert "Unsupported shadow technique" in error_msg
        assert "INVALID_TECHNIQUE" in error_msg

    def test_none_technique_disables_shadows(self):
        """Technique='NONE' should disable shadows automatically."""
        settings = self._make_shadow_settings("none")
        assert settings.technique == "NONE"
        assert settings.enabled is False


class TestShadowConfigValidation:
    """Test shadow technique validation in config.py ShadowParams."""

    @pytest.mark.parametrize("technique", ["hard", "pcf", "pcss", "vsm", "evsm", "msm"])
    def test_shadow_params_from_mapping_supported(self, technique: str):
        """P0.2/M3: ShadowParams.from_mapping should accept all techniques including VSM/EVSM/MSM."""
        params = ShadowParams.from_mapping({"technique": technique})
        assert params.technique == technique  # config.py uses lowercase

    @pytest.mark.parametrize("technique", ["vsm", "evsm", "msm"])
    def test_shadow_params_requires_moments(self, technique: str):
        """P0.2/M3: VSM/EVSM/MSM techniques should require moment maps."""
        params = ShadowParams.from_mapping({"technique": technique})
        assert params.requires_moments() is True

    def test_shadow_params_from_mapping_rejects_csm(self):
        """ShadowParams.from_mapping should reject 'csm' with explanation."""
        with pytest.raises(ValueError) as exc_info:
            ShadowParams.from_mapping({"technique": "csm"})
        
        error_msg = str(exc_info.value)
        assert "csm" in error_msg.lower()
        assert "pipeline" in error_msg.lower() or "not a valid filter" in error_msg.lower()

    def test_shadow_techniques_dict_complete(self):
        """P0.2/M3: _SHADOW_TECHNIQUES dict should include all techniques including VSM/EVSM/MSM."""
        expected = {"none", "hard", "pcf", "pcss", "vsm", "evsm", "msm"}
        actual = set(_SHADOW_TECHNIQUES.keys())
        assert expected == actual, f"Expected {expected}, got {actual}"

    def test_renderer_config_shadow_technique(self):
        """load_renderer_config should propagate shadow technique correctly."""
        config = load_renderer_config(None, {"shadows": "pcss"})
        assert config.shadows.technique == "pcss"

    @pytest.mark.parametrize(
        "factory_path",
        (
            "forge3d.map_scene._mapscene_shadow_settings",
            "forge3d.terrain_demo._make_terrain_shadow_settings",
        ),
    )
    def test_active_terrain_translation_preserves_explicit_pcss_parameters(
        self, factory_path: str
    ):
        """The two active Python entry points must not reinterpret PCSS controls."""
        from importlib import import_module

        module_name, factory_name = factory_path.rsplit(".", 1)
        factory = getattr(import_module(module_name), factory_name)
        public = ShadowParams(
            technique="pcss",
            pcss_blocker_radius=7.25,
            pcss_filter_radius=3.5,
            light_size=2.75,
        )

        native_input = factory(public)

        assert native_input.pcss_blocker_radius == pytest.approx(7.25)
        assert native_input.pcss_filter_radius == pytest.approx(3.5)
        assert native_input.light_size == pytest.approx(2.75)
        assert native_input.softness != pytest.approx(public.light_size)

    def test_terrain_shadow_defaults_match_public_pcss_defaults(self):
        """Direct terrain settings and RendererConfig share one texel-space default."""
        settings = TestShadowTechniqueValidation()._make_shadow_settings("pcss")
        public = ShadowParams()

        assert settings.pcss_blocker_radius == pytest.approx(
            public.pcss_blocker_radius
        )
        assert settings.pcss_filter_radius == pytest.approx(public.pcss_filter_radius)
        assert settings.light_size == pytest.approx(public.light_size)

    @pytest.mark.parametrize(
        ("field_name", "value"),
        (
            ("pcss_light_radius", np.nan),
            ("pcss_blocker_radius", np.inf),
            ("pcss_filter_radius", -np.inf),
            ("light_size", np.nan),
        ),
    )
    def test_terrain_shadow_rejects_non_finite_pcss_controls(
        self, field_name: str, value: float
    ):
        kwargs = {field_name: value}
        with pytest.raises(ValueError, match=rf"{field_name} must be finite"):
            ShadowSettings(
                enabled=True,
                technique="PCSS",
                resolution=2048,
                cascades=1,
                max_distance=20.0,
                softness=1.0,
                intensity=1.0,
                slope_scale_bias=0.001,
                depth_bias=0.0005,
                normal_bias=0.0002,
                min_variance=1e-4,
                light_bleed_reduction=0.5,
                evsm_exponent=40.0,
                fade_start=1.0,
                **kwargs,
            )


class TestValidateShadowTechnique:
    """Test the validate_shadow_technique function directly."""

    @pytest.mark.parametrize("technique", ["hard", "pcf", "pcss", "vsm", "evsm", "msm", "none"])
    def test_accepts_supported_techniques(self, technique: str):
        """P0.2/M3: Should accept all techniques including VSM/EVSM/MSM."""
        result = validate_shadow_technique(technique)
        assert result == technique

    def test_rejects_csm_with_explanation(self):
        """Should reject 'csm' with explanation that it's the pipeline, not a filter."""
        with pytest.raises(ValueError) as exc_info:
            validate_shadow_technique("csm")
        
        error_msg = str(exc_info.value)
        assert "csm" in error_msg.lower()
        assert "pipeline" in error_msg.lower() or "not a valid filter" in error_msg.lower()


class TestShadowMemoryBudget:
    """Test shadow memory budget validation."""

    def test_public_renderer_budget_counts_all_moment_textures(self):
        params = ShadowParams(technique="evsm", map_size=2048, cascades=2)
        assert params.atlas_memory_bytes() == 160 * 1024 * 1024

        with pytest.raises(ValueError, match="exceeds 256 MiB"):
            load_renderer_config(
                {
                    "shadows": {
                        "technique": "evsm",
                        "map_size": 4096,
                        "cascades": 1,
                    }
                }
            )

    @pytest.mark.parametrize("map_size", (-1, 0, 255, 257))
    def test_public_renderer_rejects_invalid_shadow_dimensions(self, map_size: int):
        with pytest.raises(ValueError, match="greater than zero|power of two|at least 256"):
            load_renderer_config(
                {"shadows": {"map_size": map_size, "cascades": 1}}
            )

    def test_public_renderer_preserves_legacy_small_shadow_maps(self):
        hard = load_renderer_config(
            {"shadows": {"technique": "hard", "map_size": 128, "cascades": 1}}
        )
        filtered = load_renderer_config(
            {"shadows": {"technique": "pcf", "map_size": 256, "cascades": 1}}
        )
        assert hard.shadows.map_size == 128
        assert filtered.shadows.map_size == 256

    def test_memory_budget_normal_config(self):
        """Normal shadow config should pass memory budget check."""
        # 4096x4096 * 4 cascades * 4 bytes = 256 MiB (within 512 MiB budget)
        settings = ShadowSettings(
            enabled=True,
            technique="PCF",
            resolution=4096,
            cascades=4,
            max_distance=4000.0,
            softness=1.5,
            intensity=0.8,
            slope_scale_bias=0.001,
            depth_bias=0.0005,
            normal_bias=0.0002,
            min_variance=1e-4,
            light_bleed_reduction=0.5,
            evsm_exponent=40.0,
            fade_start=1.0,
        )
        assert settings.resolution == 4096
        assert settings.cascades == 4

    def test_memory_estimate_increases_with_resolution(self):
        """Higher resolution should increase memory estimate."""
        low_res = ShadowSettings(
            enabled=True, technique="PCF", resolution=1024, cascades=2,
            max_distance=4000.0, softness=1.5, intensity=0.8,
            slope_scale_bias=0.001, depth_bias=0.0005, normal_bias=0.0002,
            min_variance=1e-4, light_bleed_reduction=0.5, evsm_exponent=40.0, fade_start=1.0,
        )
        high_res = ShadowSettings(
            enabled=True, technique="PCF", resolution=4096, cascades=2,
            max_distance=4000.0, softness=1.5, intensity=0.8,
            slope_scale_bias=0.001, depth_bias=0.0005, normal_bias=0.0002,
            min_variance=1e-4, light_bleed_reduction=0.5, evsm_exponent=40.0, fade_start=1.0,
        )
        assert high_res._estimate_memory_bytes() > low_res._estimate_memory_bytes()

    def test_vsm_budget_includes_persistent_blur_intermediate(self):
        with pytest.raises(ValueError, match="exceed memory budget"):
            ShadowSettings(
                enabled=True,
                technique="VSM",
                resolution=4096,
                cascades=2,
                max_distance=4000.0,
                softness=1.5,
                intensity=0.8,
                slope_scale_bias=0.001,
                depth_bias=0.0005,
                normal_bias=0.0002,
                min_variance=1e-4,
                light_bleed_reduction=0.5,
                evsm_exponent=40.0,
                fade_start=1.0,
            )

    def test_budget_preserves_requested_native_terrain_resolution(self):
        settings = ShadowSettings(
            enabled=True, technique="PCF", resolution=1024, cascades=1,
            max_distance=4000.0, softness=1.5, intensity=0.8,
            slope_scale_bias=0.001, depth_bias=0.0005, normal_bias=0.0002,
            min_variance=1e-4, light_bleed_reduction=0.5,
            evsm_exponent=40.0, fade_start=1.0,
        )
        assert settings.resolution == 1024
        assert settings._estimate_memory_bytes() == 4 * 1024 * 1024


def _create_step_dem(width: int = 256, height: int = 256, cliff_height: float = 100.0) -> np.ndarray:
    """Create a synthetic step-DEM with a sharp cliff for shadow testing.
    
    Left half is low (0), right half is high (cliff_height).
    This creates a long shadow boundary where HARD/PCF/PCSS will differ.
    
    Args:
        width: DEM width in pixels
        height: DEM height in pixels
        cliff_height: Height of the cliff in meters
    
    Returns:
        2D numpy array with shape (height, width) containing elevation values
    """
    dem = np.zeros((height, width), dtype=np.float32)
    # Right half is elevated
    dem[:, width // 2:] = cliff_height
    return dem


def _rasterio_available() -> bool:
    try:
        import rasterio
        return not getattr(rasterio, "__forge3d_stub__", False)
    except Exception:
        return False


def _save_geotiff(dem: np.ndarray, path: Path) -> None:
    """Save a DEM array as a GeoTIFF file.

    Uses rasterio to write a simple GeoTIFF with default CRS and transform.
    """
    import rasterio
    from rasterio.transform import from_bounds
    
    height, width = dem.shape
    # Create a simple transform (1 meter per pixel, origin at 0,0)
    transform = from_bounds(0, 0, width, height, width, height)
    
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=1,
        dtype=dem.dtype,
        crs='EPSG:32610',  # UTM zone 10N (arbitrary but valid)
        transform=transform,
    ) as dst:
        dst.write(dem, 1)


@pytest.mark.skipif(not _rasterio_available(), reason="rasterio not installed")
@pytest.mark.offscreen
class TestShadowTechniqueDifferentiation:
    """Test that different shadow techniques produce different outputs.

    Uses a synthetic step-DEM with a sharp cliff to guarantee visible shadow edges.
    """
    
    @pytest.fixture
    def step_dem_path(self, tmp_path: Path) -> Path:
        """Create a temporary step-DEM GeoTIFF for testing."""
        dem = _create_step_dem(width=256, height=256, cliff_height=100.0)
        dem_path = tmp_path / "step_dem.tif"
        _save_geotiff(dem, dem_path)
        return dem_path
    
    def _render_with_technique(self, dem_path: Path, technique: str, output_path: Path) -> bytes:
        """Render the DEM with the specified shadow technique and return the image bytes."""
        import subprocess
        import sys
        
        # Use terrain_demo.py CLI which handles all setup correctly
        # Use mesh mode for perspective, and low sun for visible shadows
        # The 512 shadow res ensures filtering differences are visible
        cmd = [
            sys.executable, "-B", "examples/terrain_demo.py",
            "--dem", str(dem_path),
            "--size", "320", "180",
            "--shadows", technique,
            "--shadow-map-res", "512",
            "--sun-elevation", "10",
            "--sun-azimuth", "45",
            "--ibl-intensity", "0",
            "--hdr", "assets/hdri/snow_field_4k.hdr",
            "--output", str(output_path),
            "--overwrite",
            "--camera-mode", "mesh",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=".")
        if result.returncode != 0:
            raise RuntimeError(f"Render failed: {result.stderr}")
        return output_path.read_bytes()
    
    @pytest.mark.xfail(reason="HARD vs PCF differences are subtle in this test scene")
    @pytest.mark.skipif(
        not Path("assets/hdri/snow_field_4k.hdr").exists(),
        reason="HDR asset not available"
    )
    def test_hard_vs_pcf_differ(self, step_dem_path: Path, tmp_path: Path):
        """HARD and PCF techniques must produce different outputs."""
        hard_path = tmp_path / "hard.png"
        pcf_path = tmp_path / "pcf.png"
        
        hard_bytes = self._render_with_technique(step_dem_path, "hard", hard_path)
        pcf_bytes = self._render_with_technique(step_dem_path, "pcf", pcf_path)
        
        hard_hash = hashlib.md5(hard_bytes).hexdigest()
        pcf_hash = hashlib.md5(pcf_bytes).hexdigest()
        
        assert hard_hash != pcf_hash, f"HARD and PCF produced identical output: {hard_hash}"
    
    @pytest.mark.skipif(
        not Path("assets/hdri/snow_field_4k.hdr").exists(),
        reason="HDR asset not available"
    )
    def test_hard_vs_vsm_differ(self, step_dem_path: Path, tmp_path: Path):
        """P0.2/M3: HARD and VSM techniques must produce different outputs."""
        hard_path = tmp_path / "hard.png"
        vsm_path = tmp_path / "vsm.png"
        
        hard_bytes = self._render_with_technique(step_dem_path, "hard", hard_path)
        vsm_bytes = self._render_with_technique(step_dem_path, "vsm", vsm_path)
        
        hard_hash = hashlib.md5(hard_bytes).hexdigest()
        vsm_hash = hashlib.md5(vsm_bytes).hexdigest()
        
        assert hard_hash != vsm_hash, f"HARD and VSM produced identical output: {hard_hash}"

    @pytest.mark.xfail(reason="VSM vs EVSM differences are subtle - both use variance-based filtering")
    @pytest.mark.skipif(
        not Path("assets/hdri/snow_field_4k.hdr").exists(),
        reason="HDR asset not available"
    )
    def test_vsm_vs_evsm_differ(self, step_dem_path: Path, tmp_path: Path):
        """P0.2/M3: VSM and EVSM techniques must produce different outputs."""
        vsm_path = tmp_path / "vsm.png"
        evsm_path = tmp_path / "evsm.png"
        
        vsm_bytes = self._render_with_technique(step_dem_path, "vsm", vsm_path)
        evsm_bytes = self._render_with_technique(step_dem_path, "evsm", evsm_path)
        
        vsm_hash = hashlib.md5(vsm_bytes).hexdigest()
        evsm_hash = hashlib.md5(evsm_bytes).hexdigest()
        
        assert vsm_hash != evsm_hash, f"VSM and EVSM produced identical output: {vsm_hash}"

    @pytest.mark.xfail(reason="EVSM vs MSM differences are subtle - both use moment-based filtering")
    @pytest.mark.skipif(
        not Path("assets/hdri/snow_field_4k.hdr").exists(),
        reason="HDR asset not available"
    )
    def test_evsm_vs_msm_differ(self, step_dem_path: Path, tmp_path: Path):
        """P0.2/M3: EVSM and MSM techniques must produce different outputs."""
        evsm_path = tmp_path / "evsm.png"
        msm_path = tmp_path / "msm.png"
        
        evsm_bytes = self._render_with_technique(step_dem_path, "evsm", evsm_path)
        msm_bytes = self._render_with_technique(step_dem_path, "msm", msm_path)
        
        evsm_hash = hashlib.md5(evsm_bytes).hexdigest()
        msm_hash = hashlib.md5(msm_bytes).hexdigest()
        
        assert evsm_hash != msm_hash, f"EVSM and MSM produced identical output: {evsm_hash}"


def _is_hardware_viewer_adapter(probe: dict) -> bool:
    if probe.get("status") != "ok" or probe.get("software_fallback"):
        return False
    if str(probe.get("device_type", "")).lower() not in HARDWARE_DEVICE_TYPES:
        return False
    name = str(probe.get("name", "")).lower()
    return not any(token in name for token in SOFTWARE_ADAPTER_TOKENS)


def _viewer_hardware_adapter_available() -> bool:
    try:
        import forge3d as f3d

        if not f3d.has_gpu():
            return False
        return _is_hardware_viewer_adapter(
            f3d.device_probe(os.environ.get("WGPU_BACKEND"))
        )
    except Exception:
        return False


@pytest.mark.parametrize(
    ("probe", "expected"),
    (
        (
            {
                "status": "ok",
                "device_type": "DiscreteGpu",
                "name": "NVIDIA GeForce RTX 3070",
                "software_fallback": False,
            },
            True,
        ),
        (
            {
                "status": "ok",
                "device_type": "Cpu",
                "name": "Microsoft Basic Render Driver (WARP)",
                "software_fallback": True,
            },
            False,
        ),
        (
            {
                "status": "ok",
                "device_type": "DiscreteGpu",
                "name": "llvmpipe software rasterizer",
                "software_fallback": False,
            },
            False,
        ),
        (
            {
                "status": "ok",
                "device_type": "DiscreteGpu",
                "name": "nominal hardware",
                "software_fallback": True,
            },
            False,
        ),
    ),
)
def test_evsm_regression_requires_hardware_adapter(probe: dict, expected: bool):
    assert _is_hardware_viewer_adapter(probe) is expected


def _pyramid_dem(path: Path, n: int = 512, pix: float = 20.0) -> Path:
    """Flat plain with one tall isolated pyramid -> guaranteed long cast shadow."""
    import rasterio
    from rasterio.transform import from_bounds

    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = n * 0.35
    r = np.maximum(np.abs(xx - c), np.abs(yy - c))
    dem = (np.clip(1.0 - r / (n * 0.12), 0.0, 1.0) * 900.0).astype(np.float32)
    with rasterio.open(
        path, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32",
        crs="EPSG:32610", transform=from_bounds(0, 0, n * pix, n * pix, n, n),
    ) as dst:
        dst.write(dem, 1)
    return path


@pytest.mark.skipif(not _rasterio_available(), reason="rasterio not installed")
@pytest.mark.skipif(
    os.environ.get("RUN_M06_VIEWER_CI") != "1",
    reason="required M-06 NVIDIA/Vulkan viewer lane only",
)
@pytest.mark.interactive_viewer
@pytest.mark.viewer
class TestEvsmExposureParity:
    """EVSM must light the scene like the other techniques, not black it out.

    Regression guard for the EVSM moment pipeline: the moment atlas is
    Rgba16Float, so exp(c * depth) with c=40 overflows to +Inf (and exp(-40*d)
    flushes to zero), which made every EVSM fragment resolve to ~0 visibility.
    The negative lobe must also be stored negated so its Chebyshev bound is
    monotonically increasing, otherwise EVSM reports "lit" everywhere instead.
    """

    @pytest.fixture(autouse=True)
    def _require_hardware_adapter(self):
        if not _viewer_hardware_adapter_available():
            pytest.skip(
                "EVSM visual-quality regression requires a hardware GPU adapter"
            )

    def _render(
        self, viewer, technique: str, out: Path, *, debug_mode: int = 0
    ) -> np.ndarray:
        viewer.send_ipc({
            "cmd": "set_terrain", "phi": 90.0, "theta": 55.0, "fov": 30.0,
            "radius": 18000.0, "zscale": 1.0, "sun_azimuth": 270.0,
            "sun_elevation": 8.0, "sun_intensity": 2.0, "ambient": 0.15,
            "shadow": 1.0, "background": [1.0, 1.0, 1.0],
        })
        # The cast-shadow fidelity oracle requires 2048; software adapters are
        # routed away from this test by the class capability gate above.
        viewer.send_ipc({
            "cmd": "set_terrain_pbr", "enabled": True, "shadow_technique": technique,
            "shadow_map_res": 2048, "exposure": 1.0, "msaa": 1,
            "ibl_intensity": 0.0, "debug_mode": debug_mode,
            "sky": {"enabled": False},
        })
        viewer.snapshot(str(out), width=640, height=400)
        from PIL import Image
        img = np.asarray(Image.open(out).convert("RGB"), dtype=np.float32) / 255.0
        return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]

    def test_evsm_is_not_black(self, tmp_path: Path):
        import forge3d as f3d

        dem = _pyramid_dem(tmp_path / "pyramid.tif")
        with f3d.open_viewer_async(terrain_path=str(dem), width=640, height=400,
                                   timeout=45.0) as viewer:
            sequence = [
                self._render(viewer, technique, tmp_path / f"{index}_{technique}.png")
                for index, technique in enumerate(("pcf", "evsm", "pcf", "evsm"))
            ]

        assert np.array_equal(sequence[0], sequence[2]), (
            "PCF display changed across an EVSM round trip"
        )
        assert np.array_equal(sequence[1], sequence[3]), (
            "EVSM display changed across a PCF round trip"
        )
        lum = {"pcf": sequence[0], "evsm": sequence[1]}

        means = {}
        for tech, luminance in lum.items():
            terrain = luminance < 0.97  # exclude the white background
            terrain_pixels = int(terrain.sum())
            assert 0 < terrain_pixels < terrain.size, (
                f"{tech}: terrain mask must exclude the white background; "
                f"selected {terrain_pixels}/{terrain.size} pixels"
            )
            means[tech] = float(luminance[terrain].mean())

        # EVSM must not be globally darker than PCF by more than 20%.
        assert means["evsm"] >= means["pcf"] * 0.8, (
            f"EVSM is broken-dark: terrain mean {means['evsm']:.3f} vs "
            f"PCF {means['pcf']:.3f}"
        )

        # ...and it must still cast a real shadow (some pixels clearly darker
        # than the lit plain), not just return "fully lit" everywhere.
        terrain = lum["evsm"] < 0.97
        vals = lum["evsm"][terrain]
        shadowed = float((vals < np.percentile(vals, 95) * 0.6).mean())
        assert shadowed >= 0.01, (
            f"EVSM casts no shadow: only {shadowed:.4f} of terrain is shadowed"
        )

    def test_evsm_banding_is_bounded_in_raw_visibility(self, tmp_path: Path):
        import forge3d as f3d

        dem = _pyramid_dem(tmp_path / "pyramid.tif")
        with f3d.open_viewer_async(
            terrain_path=str(dem), width=640, height=400, timeout=45.0
        ) as viewer:
            terrain_reference = self._render(
                viewer, "pcf", tmp_path / "pcf_reference.png"
            )
            raw_sequence = [
                self._render(
                    viewer,
                    technique,
                    tmp_path / f"{index}_{technique}_raw.png",
                    debug_mode=35,
                )
                for index, technique in enumerate(("pcf", "evsm", "pcf", "evsm"))
            ]

        assert np.array_equal(raw_sequence[0], raw_sequence[2]), (
            "PCF raw visibility changed across an EVSM round trip"
        )
        assert np.array_equal(raw_sequence[1], raw_sequence[3]), (
            "EVSM raw visibility changed across a PCF round trip"
        )
        pcf, evsm = raw_sequence[:2]
        terrain = terrain_reference < 0.97
        assert terrain.sum() >= 50_000, "viewer framing has too little terrain"

        cast = terrain & (pcf < 0.6)
        radius = 3
        neighborhoods = np.lib.stride_tricks.sliding_window_view(
            np.pad(cast, radius, constant_values=False),
            (2 * radius + 1, 2 * radius + 1),
        )
        neighborhood_has_cast = neighborhoods.any(axis=(-2, -1))
        cast_core = terrain & neighborhoods.all(axis=(-2, -1))
        shadow_edge = terrain & neighborhood_has_cast & ~cast_core
        far_lit = terrain & ~neighborhood_has_cast & (pcf > 0.99)
        assert cast_core.sum() >= 500, "PCF cast shadow has no measurable interior"
        assert shadow_edge.sum() >= 1_000, "PCF cast shadow has no measurable edge"
        assert far_lit.sum() >= 10_000, "PCF has no measurable far-lit terrain"

        horizontal_pairs = cast_core[:, :-1] & cast_core[:, 1:]
        vertical_pairs = cast_core[:-1, :] & cast_core[1:, :]
        jumps = np.concatenate(
            (
                np.abs(np.diff(evsm, axis=1))[horizontal_pairs],
                np.abs(np.diff(evsm, axis=0))[vertical_pairs],
            )
        )
        discontinuity_fraction = float((jumps > 0.2).mean())
        p99_jump = float(np.quantile(jumps, 0.99))
        max_jump = float(jumps.max())
        retained_shadow = float((evsm[cast_core] < 0.6).mean())
        print(
            "EVSM raw visibility: "
            f"discontinuity={discontinuity_fraction:.6f}, "
            f"p99_jump={p99_jump:.6f}, max_jump={max_jump:.6f}, "
            f"retained_shadow={retained_shadow:.6f}"
        )
        assert discontinuity_fraction <= 0.05, (
            "EVSM raw visibility contains alternating shadow bands: "
            f"{discontinuity_fraction:.4f} adjacent interior pairs jump by >0.2"
        )
        assert p99_jump <= 0.25 and max_jump <= 0.5, (
            "EVSM raw visibility still contains severe alternating slabs: "
            f"p99 jump={p99_jump:.4f}, max jump={max_jump:.4f}"
        )
        assert retained_shadow >= 0.1, (
            "EVSM artifact suppression erased the PCF-defined cast-shadow core: "
            f"only {retained_shadow:.4f} remains clearly shadowed"
        )
        far_lit_delta = evsm[far_lit] - pcf[far_lit]
        far_lit_abs_delta = float(np.abs(far_lit_delta).mean())
        assert float(far_lit_delta.mean()) >= -0.02, (
            "EVSM globally dims terrain away from the cast shadow: "
            f"far-lit mean delta={far_lit_delta.mean():.4f}"
        )
        assert far_lit_abs_delta <= 0.03, (
            "EVSM differs from PCF away from the cast shadow: "
            f"far-lit mean absolute delta={far_lit_abs_delta:.4f}"
        )

        evsm_difference = np.abs(evsm - pcf)
        differentiated_soft = (
            shadow_edge
            & (evsm_difference > 0.01)
            & (evsm > 0.05)
            & (evsm < 0.95)
        )
        differentiated_soft_pixels = int(differentiated_soft.sum())
        soft_fraction = float(differentiated_soft_pixels / shadow_edge.sum())
        mean_edge_difference = float(evsm_difference[shadow_edge].mean())
        print(
            "EVSM localized soft transition: "
            f"mean_edge_delta={mean_edge_difference:.6f}, "
            f"far_lit_delta={far_lit_abs_delta:.6f}, "
            f"soft_pixels={differentiated_soft_pixels}, "
            f"soft_fraction={soft_fraction:.6f}"
        )
        assert mean_edge_difference >= 0.03, (
            "EVSM's moment-native shadow edge is too close to PCF: "
            f"mean edge difference={mean_edge_difference:.4f}"
        )
        assert mean_edge_difference >= far_lit_abs_delta + 0.02, (
            "EVSM's difference is not localized to the shadow edge: "
            f"edge={mean_edge_difference:.4f}, far-lit={far_lit_abs_delta:.4f}"
        )
        assert differentiated_soft_pixels >= 500 and soft_fraction >= 0.05, (
            "EVSM produces no materially localized soft transition: "
            f"{differentiated_soft_pixels} pixels ({soft_fraction:.4f} of edge)"
        )


def _native_terrain_gpu_available() -> bool:
    try:
        from _terrain_runtime import terrain_rendering_available

        return terrain_rendering_available()
    except Exception:
        return False


@pytest.mark.offscreen
@pytest.mark.skipif(sys.platform != "win32", reason="DX12 requires Windows")
def test_deterministic_dx12_shadow_reactivation(tmp_path):
    from _terrain_runtime import _running_on_unsupported_hosted_windows_ci

    required = os.environ.get("RUN_M06_VIEWER_CI") == "1"
    if not required and _running_on_unsupported_hosted_windows_ci():
        pytest.skip("hosted Windows runner without physical DX12")
    # Both backend and determinism are process-wide choices made at startup.
    env = dict(
        os.environ,
        WGPU_BACKEND="dx12",
        WGPU_BACKENDS="dx12",
        FORGE3D_DETERMINISTIC="1",
        FORGE3D_NO_BOOTSTRAP="1",
    )
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "from _terrain_runtime import check_dx12_shadow_reactivation; "
            "check_dx12_shadow_reactivation(Path(sys.argv[1]))",
            str(tmp_path),
        ],
        cwd=Path(__file__).parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=360,
    )
    if child.returncode == 77 and not required:
        pytest.skip(f"physical DX12 adapter unavailable: {child.stdout}")
    assert child.returncode == 0, child.stdout + child.stderr


def _native_pyramid_heightmap(size: int = 128) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    center = size * 0.42
    radius = np.maximum(np.abs(xx - center), np.abs(yy - center))
    return np.clip(1.0 - radius / (size * 0.12), 0.0, 1.0).astype(np.float32)


@pytest.mark.skipif(
    not _native_terrain_gpu_available(),
    reason="no terrain-capable hardware-backed forge3d runtime",
)
@pytest.mark.offscreen
def test_native_vsm_casts_shadow_moment_visibility_pcss_and_msm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Native MSM uses four moments, moment filters stay visible, and PCSS widens."""
    import forge3d as f3d
    from _terrain_runtime import _write_test_hdr
    from forge3d.terrain_params import PomSettings, make_terrain_params_config

    monkeypatch.setenv("FORGE3D_TERRAIN_SHADOW_DEBUG", "raw")
    hdr_path = tmp_path / "constant.hdr"
    _write_test_hdr(hdr_path)

    session = f3d.Session(window=False)
    renderer = f3d.TerrainRenderer(session)
    material_set = f3d.MaterialSet.terrain_default()
    ibl = f3d.IBL.from_hdr(str(hdr_path), intensity=0.0)
    heightmap = _native_pyramid_heightmap()
    flat_mask_map = f3d.Colormap1D.from_stops(
        stops=[
            (0.0, "#ffffff"),
            (0.001, "#000000"),
            (1.0, "#000000"),
        ],
        domain=(0.0, 1.0),
    )
    flat_mask_overlay = f3d.OverlayLayer.from_colormap1d(
        flat_mask_map, strength=1.0
    )

    def render(
        technique: str,
        *,
        enabled: bool = True,
        terrain: np.ndarray | None = None,
        curve_mode: str = "linear",
        curve_power: float = 1.0,
        curve_lut: np.ndarray | None = None,
        pcss_blocker_radius: float = 6.0,
        pcss_filter_radius: float = 4.0,
        light_size: float = 1.0,
        pcss_light_radius: float = 0.0,
        shadow_resolution: int = 1024,
    ) -> np.ndarray:
        shadows = ShadowSettings(
            enabled=enabled,
            technique=technique,
            resolution=shadow_resolution,
            cascades=1,
            max_distance=20.0,
            softness=1.0,
            intensity=1.0,
            slope_scale_bias=0.001,
            depth_bias=0.0005,
            normal_bias=0.0002,
            min_variance=1e-4,
            light_bleed_reduction=0.5,
            evsm_exponent=40.0,
            fade_start=1.0,
            pcss_blocker_radius=pcss_blocker_radius,
            pcss_filter_radius=pcss_filter_radius,
            light_size=light_size,
            pcss_light_radius=pcss_light_radius,
        )
        config = make_terrain_params_config(
            size_px=(320, 240),
            render_scale=1.0,
            terrain_span=4.0,
            msaa_samples=1,
            z_scale=2.0,
            exposure=1.0,
            domain=(0.0, 1.0),
            albedo_mode="colormap",
            colormap_strength=1.0,
            ibl_enabled=False,
            ibl_intensity=0.0,
            light_azimuth_deg=315.0,
            light_elevation_deg=12.0,
            sun_intensity=3.0,
            cam_radius=6.0,
            cam_phi_deg=135.0,
            cam_theta_deg=55.0,
            fov_y_deg=52.0,
            camera_mode="mesh:zup",
            debug_mode=1 if not enabled else 0,
            height_curve_mode=curve_mode,
            height_curve_strength=0.0 if curve_mode == "linear" else 1.0,
            height_curve_power=curve_power,
            height_curve_lut=curve_lut,
            overlays=[flat_mask_overlay],
            shadows=shadows,
            pom=PomSettings(False, "Occlusion", 0.0, 1, 1, 0, False, False),
        )
        return renderer.render_terrain_pbr_pom(
            material_set=material_set,
            env_maps=ibl,
            params=f3d.TerrainRenderParams(config),
            heightmap=heightmap if terrain is None else terrain,
        ).to_numpy()

    first_frame_512 = (
        render("vsm", shadow_resolution=512)[..., 0].astype(np.float32) / 255.0
    )
    raw = {
        technique: render(technique)[..., :3].astype(np.float32) / 255.0
        for technique in ("pcf", "vsm", "evsm", "msm")
    }
    # Reconfigure a live renderer through three physical atlas sizes. Each
    # transition must recreate matching depth/moment/blur resources.
    resized_high = (
        render("vsm", shadow_resolution=2048)[..., 0].astype(np.float32) / 255.0
    )
    resized_back = (
        render("vsm", shadow_resolution=512)[..., 0].astype(np.float32) / 255.0
    )
    luminance = {technique: image[..., 0] for technique, image in raw.items()}
    terrain_reference = (
        render("pcf", enabled=False)[..., 0].astype(np.float32) / 255.0
    )
    terrain = terrain_reference > 0.9
    assert terrain.any(), "shadow-disabled native render contains no flat terrain"
    for technique, image in raw.items():
        assert np.max(np.abs(image[..., 0][terrain] - image[..., 1][terrain])) <= (
            1.0 / 255.0
        )
        assert np.max(np.abs(image[..., 0][terrain] - image[..., 2][terrain])) <= (
            1.0 / 255.0
        )

    cast_shadow = terrain & (luminance["pcf"] < 0.6)
    assert float(cast_shadow.sum() / terrain.sum()) >= 0.01, (
        "deterministic pyramid produced no measurable PCF cast-shadow region"
    )
    radius = 3
    neighborhoods = np.lib.stride_tricks.sliding_window_view(
        np.pad(cast_shadow, radius, constant_values=False),
        (2 * radius + 1, 2 * radius + 1),
    )
    neighborhood_has_cast = neighborhoods.any(axis=(-2, -1))
    cast_core = terrain & neighborhoods.all(axis=(-2, -1))
    far_lit = terrain & ~neighborhood_has_cast & (luminance["pcf"] > 0.99)
    assert cast_core.sum() >= 500, "native PCF cast shadow has no measurable interior"
    assert far_lit.sum() >= 5_000, "native PCF has no measurable far-lit terrain"

    pcf_exposure = float(luminance["pcf"][far_lit].mean())
    for label, image in (
        ("VSM first frame at 512", first_frame_512),
        ("VSM after 1024->2048 resize", resized_high),
        ("VSM after 2048->512 resize", resized_back),
    ):
        exposure = float(image[far_lit].mean())
        shadowed = float(((image < exposure * 0.6) & cast_shadow).sum() / terrain.sum())
        assert exposure >= pcf_exposure * 0.8, (
            f"{label} breaks lit exposure: {exposure:.3f} vs PCF {pcf_exposure:.3f}"
        )
        assert shadowed >= 0.01, (
            f"{label} casts no shadow: only {shadowed:.4f} of terrain is clearly shadowed"
        )

    for technique in ("vsm", "evsm", "msm"):
        exposure = float(luminance[technique][far_lit].mean())
        shadowed = float(
            ((luminance[technique] < exposure * 0.6) & cast_shadow).sum()
            / terrain.sum()
        )
        print(
            f"{technique}: exposure={exposure:.6f}, "
            f"pcf={pcf_exposure:.6f}, shadowed={shadowed:.6f}"
        )
        assert exposure >= pcf_exposure * 0.8, (
            f"{technique.upper()} breaks lit exposure: {exposure:.3f} vs "
            f"PCF {pcf_exposure:.3f}"
        )
        assert shadowed >= 0.01, (
            f"{technique.upper()} casts no shadow: only {shadowed:.4f} "
            "of terrain is clearly shadowed"
        )

    evsm_far_delta = luminance["evsm"][far_lit] - luminance["pcf"][far_lit]
    evsm_far_abs_delta = float(np.abs(evsm_far_delta).mean())
    evsm_retained_core = float((luminance["evsm"][cast_core] < 0.6).mean())
    print(
        "native EVSM localization: "
        f"far_mean_delta={evsm_far_delta.mean():.6f}, "
        f"far_abs_delta={evsm_far_abs_delta:.6f}, "
        f"retained_core={evsm_retained_core:.6f}"
    )
    assert float(evsm_far_delta.mean()) >= -0.02, (
        "native EVSM globally dims terrain away from the cast shadow: "
        f"far-lit mean delta={evsm_far_delta.mean():.4f}"
    )
    assert evsm_far_abs_delta <= 0.03, (
        "native EVSM differs from PCF away from the cast shadow: "
        f"far-lit mean absolute delta={evsm_far_abs_delta:.4f}"
    )
    assert evsm_retained_core >= 0.1, (
        "native EVSM erased the PCF-defined cast-shadow core: "
        f"only {evsm_retained_core:.4f} remains clearly shadowed"
    )

    msm_cast_difference = float(
        np.mean(np.abs(luminance["msm"][cast_shadow] - luminance["vsm"][cast_shadow]))
    )
    print(f"MSM vs VSM cast-shadow MAE={msm_cast_difference:.6f}")
    assert not np.array_equal(raw["msm"], raw["vsm"]), (
        "MSM and VSM produced byte-identical native output"
    )
    assert msm_cast_difference >= 0.005, (
        "MSM does not visibly consume its third and fourth moments: "
        f"cast-shadow MAE={msm_cast_difference:.6f}"
    )

    pcss = {
        light_size: (
            render(
                "pcss", light_size=light_size, pcss_filter_radius=16.0
            )[..., 0].astype(np.float32)
            / 255.0
        )
        for light_size in (1.0, 12.0)
    }
    pcss_mae = {
        radius: float(
            np.mean(np.abs(visibility[terrain] - luminance["pcf"][terrain]))
        )
        for radius, visibility in pcss.items()
    }
    print(f"PCSS vs PCF MAE: {pcss_mae}")
    assert pcss_mae[12.0] >= 0.002, (
        f"wide-light PCSS aliases PCF: MAE={pcss_mae[12.0]:.6f}"
    )
    assert pcss_mae[12.0] >= pcss_mae[1.0] + 0.00075, (
        f"light-size response is only a near-fixed perturbation: {pcss_mae}"
    )

    def edge_geometry(
        pcf_visibility: np.ndarray, terrain_mask: np.ndarray
    ) -> tuple[np.ndarray, int]:
        cast = terrain_mask & (pcf_visibility < 0.6)
        padded = np.pad(cast, 1)
        interior = (
            cast
            & padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
        edge = cast & ~interior
        assert edge.any(), "deterministic cast shadow has no measurable edge"
        band = np.lib.stride_tricks.sliding_window_view(
            np.pad(edge, 12), (25, 25)
        ).any(axis=(-2, -1))
        return band & terrain_mask, int(edge.sum())

    edge_band, edge_count = edge_geometry(luminance["pcf"], terrain)

    def transition_width(
        visibility: np.ndarray, band: np.ndarray, denominator: int
    ) -> float:
        transition = 4.0 * visibility * (1.0 - visibility)
        return float(transition[band].sum() / denominator)

    widths = {
        radius: transition_width(visibility, edge_band, edge_count)
        for radius, visibility in pcss.items()
    }
    print(f"PCSS transition widths: {widths}")
    assert widths[12.0] >= widths[1.0] + 0.25, (
        f"larger PCSS light size did not widen the cast-shadow transition: {widths}"
    )

    curve_heightmap = np.zeros_like(heightmap)
    curve_heightmap[30:78, 30:78] = np.float32(0.5)
    curve_heightmap[30, 30] = np.float32(1.0)
    intermediate = curve_heightmap == np.float32(0.5)
    assert float(intermediate.mean()) >= 0.1

    lut = np.zeros(256, dtype=np.float32)
    curve_cases = (
        (
            "pow",
            8.0,
            None,
            np.power(curve_heightmap, np.float32(8.0)).astype(np.float32),
        ),
        (
            "lut",
            1.0,
            lut,
            lut[np.rint(curve_heightmap * 255.0).astype(np.int32)],
        ),
    )
    for mode, power, curve_lut, prewarped in curve_cases:
        curved = render(
            "pcf",
            terrain=curve_heightmap,
            curve_mode=mode,
            curve_power=power,
            curve_lut=curve_lut,
        )
        reference = render("pcf", terrain=prewarped)
        mean_abs = float(
            np.mean(
                np.abs(
                    curved[..., :3].astype(np.float32)
                    - reference[..., :3].astype(np.float32)
                )
            )
            / 255.0
        )
        print(f"{mode}: curved-vs-prewarped MAE={mean_abs:.6f}")
        assert mean_abs <= 0.01, (
            f"{mode} caster diverges from the receiver curve: MAE={mean_abs:.6f}"
        )


@pytest.mark.skipif(
    not terrain_rendering_available(),
    reason="no terrain-safe GPU for the engine's render path",
)
def test_a_saddle_cell_caster_matches_the_visible_mesh(tmp_path):
    """The caster must triangulate a cell the way the visible mesh does.

    A checkerboard DEM makes every cell a saddle: corners
    ``[[lo, hi], [hi, lo]]``. The visible mesh splits TL->BR, so its centre is
    ``lo``; the caster used to split TR->BL, so its centre was ``hi``. Under a
    near-vertical sun the drawn surface must stay lit — a caster that floats a
    full relief above it shadows every cell instead.

    Mesh mode is the path where the rasterizer has a real vertex surface, so
    this is the camera mode that can distinguish the two triangulations.
    """
    import forge3d as f3d
    from forge3d import terrain_demo as td
    from forge3d.config import ShadowParams

    from _terrain_runtime import _write_test_hdr

    dem = np.zeros((64, 64), dtype=np.float32)
    dem[::2, ::2] = 120.0
    dem[1::2, 1::2] = 120.0
    colormap = td._build_colormap((0.0, 120.0), colormap_name="terrain", heightmap=dem)
    hdr = tmp_path / "sky.hdr"
    _write_test_hdr(hdr)
    renderer = f3d.TerrainRenderer(f3d.Session(window=False))
    ibl = f3d.IBL.from_hdr(str(hdr), intensity=0.0)

    def render(enabled: bool) -> np.ndarray:
        params = td._build_params(
            size=(256, 256),
            render_scale=1.0,
            terrain_span=4000.0,
            msaa=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0.0, 120.0),
            colormap=colormap,
            albedo_mode="material",
            colormap_strength=0.5,
            ibl_enabled=False,
            light_azimuth_deg=0.0,
            light_elevation_deg=89.0,
            sun_intensity=5.0,
            cam_radius=3000.0,
            cam_phi_deg=90.0,
            cam_theta_deg=35.0,
            fov_y_deg=45.0,
            camera_mode="mesh:zup:north:dem",
            clip=(0.1, 8000.0),
            shadow_config=ShadowParams(
                enabled=enabled, technique="hard", map_size=2048, cascades=1
            ),
        )
        frame = renderer.render_terrain_pbr_pom(
            material_set=f3d.MaterialSet.terrain_default(),
            env_maps=ibl,
            params=params,
            heightmap=dem,
            target=None,
        )
        return np.asarray(frame.to_numpy())[..., :3].astype(np.float64)

    without = render(False)
    with_shadow = render(True)
    changed = np.abs(without - with_shadow).sum(axis=2) > 8
    mean_abs = float(np.abs(without - with_shadow).mean())

    assert changed.mean() < 0.01, (
        f"the saddle field shadowed itself over {changed.mean():.1%} of the frame"
    )
    assert mean_abs < 0.5, f"the saddle field darkened by {mean_abs:.2f} on average"


@pytest.mark.skipif(
    not terrain_rendering_available(),
    reason="no terrain-safe GPU for the engine's render path",
)
def test_screen_mode_shadow_follows_an_off_centre_cliff(tmp_path):
    """A cliff 500 m from the frame centre must still cast its shadow.

    Screen mode packs a unit spacing into `u_terrain` while the caster and its
    ortho camera work in metres. The receiver used the unit spacing, so its
    lookup covered only the middle of the shadow map: a centred cliff cast a
    shadow, and the same cliff moved 500 m east cast none at all.
    """
    import forge3d as f3d
    from forge3d import terrain_demo as td
    from forge3d.config import ShadowParams

    from _terrain_runtime import _write_test_hdr

    size, span, relief, sun_elevation = 128, 2000.0, 120.0, 30.0
    metres_per_pixel = span / size
    colormap = td._build_colormap(
        (0.0, relief), colormap_name="terrain", heightmap=np.zeros((size, size), np.float32)
    )
    hdr = tmp_path / "sky.hdr"
    _write_test_hdr(hdr)
    renderer = f3d.TerrainRenderer(f3d.Session(window=False))
    ibl = f3d.IBL.from_hdr(str(hdr), intensity=0.0)

    def render(cliff_column: int, enabled: bool) -> np.ndarray:
        dem = np.zeros((size, size), dtype=np.float32)
        dem[:, cliff_column:] = relief
        params = td._build_params(
            size=(size, size),
            render_scale=1.0,
            terrain_span=span,
            msaa=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0.0, relief),
            colormap=colormap,
            albedo_mode="material",
            colormap_strength=0.5,
            ibl_enabled=False,
            light_azimuth_deg=45.0,
            light_elevation_deg=sun_elevation,
            sun_intensity=5.0,
            cam_radius=800.0,
            cam_phi_deg=140.0,
            cam_theta_deg=55.0,
            fov_y_deg=45.0,
            camera_mode="screen",
            clip=(0.1, 6000.0),
            shadow_config=ShadowParams(
                enabled=enabled, technique="hard", map_size=2048, cascades=1
            ),
        )
        frame = renderer.render_terrain_pbr_pom(
            material_set=f3d.MaterialSet.terrain_default(),
            env_maps=ibl,
            params=params,
            heightmap=dem,
            target=None,
        )
        return np.asarray(frame.to_numpy())[..., :3].astype(np.float64)

    def shadow_mask(cliff_column: int) -> np.ndarray:
        without = render(cliff_column, False)
        with_shadow = render(cliff_column, True)
        return np.abs(without - with_shadow).sum(axis=2) > 8

    centred = shadow_mask(64)
    shifted = shadow_mask(96)

    # The shadow is a band beside each cliff, not the whole frame: the ground
    # beyond its physical length stays lit.
    assert 0.03 < centred.mean() < 0.15, f"centred cliff changed {centred.mean():.1%}"
    assert 0.03 < shifted.mean() < 0.15, f"off-centre cliff changed {shifted.mean():.1%}"

    # It sits on the shadow side of its own cliff, and moves with it.
    centred_x = np.nonzero(centred)[1]
    shifted_x = np.nonzero(shifted)[1]
    assert centred_x.max() <= 64 and shifted_x.max() <= 96
    expected_shift = 32 * metres_per_pixel / metres_per_pixel  # 500 m in pixels
    assert abs((shifted_x.mean() - centred_x.mean()) - expected_shift) <= 4.0, (
        f"the shadow did not follow the cliff: {centred_x.mean():.1f} -> "
        f"{shifted_x.mean():.1f} px"
    )

@pytest.mark.skipif(
    not terrain_rendering_available(),
    reason="no terrain-safe GPU for the engine's render path",
)
def test_plain_mesh_caster_uses_the_visible_grid(tmp_path):
    """Plain mesh mode must not cast shadows from texels it never draws.

    The 512-wide visible grid samples even columns of a 1023-column DEM.
    The old 1024-wide caster also saw the ridge in column 511, so the frame
    shadowed itself from geometry it did not contain.
    """
    import forge3d as f3d
    from forge3d import terrain_demo as td
    from forge3d.config import ShadowParams

    from _terrain_runtime import _write_test_hdr

    size, span, relief = 1023, 4000.0, 40.0
    dem = np.zeros((size, size), dtype=np.float32)
    dem[:, 511] = relief
    colormap = td._build_colormap((0.0, relief), colormap_name="terrain", heightmap=dem)
    hdr = tmp_path / "sky.hdr"
    _write_test_hdr(hdr)
    renderer = f3d.TerrainRenderer(f3d.Session(window=False))
    ibl = f3d.IBL.from_hdr(str(hdr), intensity=0.0)

    def render(enabled: bool) -> np.ndarray:
        params = td._build_params(
            size=(256, 256),
            render_scale=1.0,
            terrain_span=span,
            msaa=1,
            z_scale=1.0,
            exposure=1.0,
            domain=(0.0, relief),
            colormap=colormap,
            albedo_mode="material",
            colormap_strength=0.5,
            ibl_enabled=False,
            light_azimuth_deg=0.0,
            light_elevation_deg=20.0,
            sun_intensity=5.0,
            cam_radius=span,
            cam_phi_deg=90.0,
            cam_theta_deg=35.0,
            fov_y_deg=45.0,
            camera_mode="mesh:zup",
            clip=(0.1, span * 2.0),
            shadow_config=ShadowParams(
                enabled=enabled, technique="hard", map_size=2048, cascades=1
            ),
        )
        frame = renderer.render_terrain_pbr_pom(
            material_set=f3d.MaterialSet.terrain_default(),
            env_maps=ibl,
            params=params,
            heightmap=dem,
            target=None,
        )
        report = json.loads(f3d.render_execution_report())
        shaders = report["engine"]["wgsl_module_hashes"]
        assert ("terrain.shadow_depth.shader" in shaders) == enabled
        assert not any(d["name"] == "orbis_terrain_shadows" for d in report["degradations"])
        return frame.to_numpy()

    without = render(False)
    with_shadow = render(True)
    np.testing.assert_array_equal(
        with_shadow, without, err_msg="the caster sampled a ridge the visible mesh skips"
    )


def test_globe_guard_precedes_all_terrain_cascade_lookups():
    """NoopShadow turns off runtime debug. The compiled overlay must also be safe."""
    pbr = (
        Path(__file__).parent.parent / "src" / "shaders" / "terrain_pbr_pom.wgsl"
    ).read_text(encoding="utf-8")
    guard = pbr.split("fn terrain_shadow_active()", 1)[1].split("\n}", 1)[0]
    assert "return csm_uniforms.cascade_count != 0u && !orbis_globe_active();" in guard
    for helper in ("calculate_shadow_terrain", "debug_shadow_with_vis"):
        body = pbr.split(f"fn {helper}(", 1)[1].split("\n}", 1)[0]
        assert body.index("if (!terrain_shadow_active())") < body.index("select_cascade_terrain(")
    assert (
        "if (TERRAIN_USE_SHADOWS && terrain_shadow_active() && "
        "(DEBUG_SHADOW_CASCADES || csm_debug_mode == SHADOW_DEBUG_CASCADES)) {"
        in " ".join(pbr.split())
    )


def test_shadow_diagnostics_share_the_production_factor():
    """Mode 31/32 must not re-derive a factor the shaded path no longer uses.

    Mode 32 used to show `max(shadow_factor, 0.30)` — the IBL-softened 0.80 —
    while production applied the direct 0.30 floor. The diagnostic has to call
    the same helper as the shaded path.
    """
    pbr = (
        Path(__file__).parent.parent / "src" / "shaders" / "terrain_pbr_pom.wgsl"
    ).read_text(encoding="utf-8")
    assert "fn direct_shadow_factor(shadow_visibility: f32) -> f32 {" in pbr
    assert "let shadow_clamped = direct_shadow_factor(shadow_visibility);" in pbr
    assert (
        "let ao_shadow_dbg = direct_shadow_factor(shadow_visibility) * max(occlusion, 0.65);"
        in pbr
    )
    assert "max(shadow_factor, 0.30)" not in pbr


def test_clipmap_receiver_and_two_sided_caster_source_contracts():
    """Lock the clipmap shadow receiver mode and two-sided heightfield caster."""
    root = Path(__file__).parent.parent
    upload = (root / "src" / "terrain" / "renderer" / "upload.rs").read_text(encoding="utf-8")
    pbr = (root / "src" / "shaders" / "terrain_pbr_pom.wgsl").read_text(encoding="utf-8")
    resources = (
        root / "src" / "terrain" / "renderer" / "shadows" / "resources.rs"
    ).read_text(encoding="utf-8")

    assert "is_clipmap_mode => 3.0," in upload
    norm_body = pbr.split("fn normalize_for_shadow(", 1)[1].split("\n}", 1)[0]
    assert "if (camera_mode == 1u || camera_mode == 2u)" in norm_body
    pipe_body = resources.split("fn create_shadow_depth_pipeline(", 1)[1].split(
        "depth_stencil:", 1
    )[0]
    assert "cull_mode: None," in pipe_body


@pytest.mark.skipif(
    not terrain_rendering_available(),
    reason="no terrain-safe GPU for the engine's render path",
)
def test_clipmap_shadows_avoid_lod_morph_self_shadowing_and_cast_ridge_shadows(tmp_path):
    """Clipmap mode must not self-shadow from morphed LOD rings vs the LOD-0 caster."""
    import forge3d as f3d
    from forge3d import terrain_demo as td
    from forge3d.config import ShadowParams
    from _terrain_runtime import _write_test_hdr

    size = 32
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dem = (
        0.5
        + 0.35 * np.sin(xx * 0.55) * np.cos(yy * 0.45)
        + 0.25 * np.exp(-((xx - 16.0) ** 2 + (yy - 16.0) ** 2) / 18.0)
    ).astype(np.float32)
    colormap = td._build_colormap(
        (float(dem.min()), float(dem.max())), colormap_name="terrain", heightmap=dem
    )
    hdr = tmp_path / "sky.hdr"
    _write_test_hdr(hdr)
    renderer = f3d.TerrainRenderer(f3d.Session(window=False))
    ibl = f3d.IBL.from_hdr(str(hdr), intensity=0.0)

    def render(elevation: float, enabled: bool, debug_mode: int = 0) -> np.ndarray:
        params = td._build_params(
            size=(128, 80),
            render_scale=1.0,
            terrain_span=1.0,
            msaa=1,
            z_scale=1.2,
            exposure=1.0,
            domain=(float(dem.min()), float(dem.max())),
            colormap=colormap,
            albedo_mode="material",
            colormap_strength=0.5,
            ibl_enabled=False,
            light_azimuth_deg=45.0,
            light_elevation_deg=elevation,
            sun_intensity=4.0,
            cam_radius=1.44,
            cam_phi_deg=135.0,
            cam_theta_deg=45.0,
            fov_y_deg=55.0,
            camera_mode="clipmap:4:32:32:10:0.3",
            clip=(0.1, 6000.0),
            shadow_config=ShadowParams(
                enabled=enabled, technique="hard", map_size=2048, cascades=1
            ),
            debug_mode=debug_mode,
        )
        frame = renderer.render_terrain_pbr_pom(
            material_set=f3d.MaterialSet.terrain_default(),
            env_maps=ibl,
            params=params,
            heightmap=dem,
            target=None,
        )
        return np.asarray(frame.to_numpy())[..., :3].astype(np.float64)

    # Under a near-vertical sun, a matched clipmap receiver/caster has negligible self-shadowing.
    overhead_off = render(85.0, False)
    overhead_on = render(85.0, True)
    overhead_darkened = (overhead_on - overhead_off).mean(axis=2) < -2.0
    assert overhead_darkened.mean() < 0.01, (
        f"clipmap self-shadowed {overhead_darkened.mean():.2%} of pixels under an overhead sun"
    )

    # Under a low sun, cast shadows darken leeward slopes without brightening any pixel.
    low_off = render(25.0, False)
    low_on = render(25.0, True)
    low_delta = (low_on - low_off).mean(axis=2)
    assert (low_delta < -2.0).mean() > 0.10, "clipmap low-sun cast shadows disappeared"
    assert (low_delta > 2.0).mean() == 0.0, "clipmap shadows unexpectedly brightened pixels"


@pytest.mark.skipif(
    not terrain_rendering_available(),
    reason="no terrain-safe GPU for the engine's render path",
)
def test_steep_back_facing_pit_cliff_casts_shadow_without_light_leak(tmp_path):
    """Two-sided terrain shadow casting prevents light leaking through back-facing cliffs."""
    import forge3d as f3d
    from forge3d import terrain_demo as td
    from forge3d.config import ShadowParams
    from _terrain_runtime import _write_test_hdr

    dem = np.ones((8, 8), dtype=np.float32)
    dem[2:6, 2:6] = 0.0
    colormap = td._build_colormap((0.0, 1.0), colormap_name="terrain", heightmap=dem)
    hdr = tmp_path / "sky.hdr"
    _write_test_hdr(hdr)
    renderer = f3d.TerrainRenderer(f3d.Session(window=False))
    ibl = f3d.IBL.from_hdr(str(hdr), intensity=0.0)

    params = td._build_params(
        size=(128, 80),
        render_scale=1.0,
        terrain_span=1.0,
        msaa=1,
        z_scale=1.35,
        exposure=1.0,
        domain=(0.0, 1.0),
        colormap=colormap,
        albedo_mode="material",
        colormap_strength=0.5,
        ibl_enabled=False,
        light_azimuth_deg=45.0,
        light_elevation_deg=25.0,
        sun_intensity=4.0,
        cam_radius=1.44,
        cam_phi_deg=135.0,
        cam_theta_deg=45.0,
        fov_y_deg=55.0,
        camera_mode="screen",
        clip=(0.1, 6000.0),
        shadow_config=ShadowParams(
            enabled=True, technique="hard", map_size=2048, cascades=1
        ),
        debug_mode=31,
    )
    frame = renderer.render_terrain_pbr_pom(
        material_set=f3d.MaterialSet.terrain_default(),
        env_maps=ibl,
        params=params,
        heightmap=dem,
        target=None,
    )
    vis = np.asarray(frame.to_numpy())[..., 0] / 255.0
    # Pit center must be in shadow (back-face culling previously leaked light and left it 1.0).
    assert vis[40, 64] < 0.5, f"pit center leaked light through back-facing cliff: vis={vis[40, 64]:.3f}"
    assert (vis < 0.5).mean() >= 0.25, f"pit shadow area too small: {(vis < 0.5).mean():.2%}"
