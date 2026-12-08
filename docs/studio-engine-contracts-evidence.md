# Phase C: Studio engine contracts — upstream audit and candidate qualification

Date: 2026-12-08 · Branch `phase-c/engine-contracts` · Roadmap tasks C01–C07
(`forge3d-studio/docs/forge3d-studio-release-roadmap.html`, section C).

This document is the C01 symbol map and baseline record and the C07
qualification record. Measured numbers come from the runs listed in
[Evidence](#evidence); nothing here was published.

## 1. Revisions

| Role | Commit | Notes |
| --- | --- | --- |
| Selected upstream base | `85b620c58c88c483c0e221381b3cce212cc53df5` (2026-12-06) | `main`; tag `v1.53.1` (`e85d3c8f`) plus CI/test-only commits |
| Studio pin (rollback) | `9804091086364a1824ea8bb0e7f9f2a172fddf45` (2026-11-18) | pinned in Studio `.github/workflows/studio-tauri.yml` |
| Common ancestor | `f80dba3d` | pin is 183 commits ahead of it, upstream 213 |
| Control wheel | `forge3d-1.53.1-cp310-abi3-win_amd64.whl` | SHA-256 `ff9a1c676a1baf75be528befb947ef17de19a52ecab641634f229388ec234921` |

The pin is a Studio integration branch that never merged into `main`; the
release tag therefore lacks every contract below. Phase C ports only the
missing behaviour onto the upstream base. No pin history is merged: each
contract is re-implemented and tested on the upstream tree, with one commit
per contract (see [Commit boundaries](#6-commit-boundaries)).

## 2. Per-symbol table

"Upstream" is the observable behaviour of `85b620c5` (the control wheel).

| Symbol | Pin `98040910` | Upstream `85b620c5` | Studio caller | Required observable behaviour | Phase C owner paths |
| --- | --- | --- | --- | --- | --- |
| `geometry.instance_mesh_gpu_render(..., camera=)` | accepts an orbit camera (`36ec05ad`, `26de9b94`) | `TypeError: unexpected keyword 'camera'` | `src-tauri/src/studio_render.py:617` (glTF mesh composite) | validated eye/target/up/fov/aspect/near/far camera drives the native pass; omitted camera = original fixed view, byte-identical | `src/render/instancing.rs` (`geometry_instance_mesh_gpu_render_py`, `mesh_camera_from_dict`), `src/render/mesh_camera.rs` (new), `python/forge3d/geometry.py` (`mesh_camera_payload`) |
| `forge3d.io.write_hdr(path, rgb)` | present (`60089dd2`) | `AttributeError` | Studio `tests/test_studio_render_service.py:126`; environment fixtures | fixed Radiance header + flat RGBE bytes; 2×2 fixture byte-exact; invalid input never touches the destination | `python/forge3d/io.py` (`write_hdr`, `rgbe_quantization_step`, `RADIANCE_HEADER`); `map_scene._write_minimal_hdr` now uses it |
| `SkySettings(model="hdri")` → native sky model 4 | present (`0b416ee5`, `9e005ba2`) | `ValueError: model must be one of (...)` | `src-tauri/src/studio_render.py:548` (`model="hdri"`, `aerial_perspective=False`, `sky_exposure=` background intensity) | the IBL's own HDR drawn as background in the IBL's world orientation; `sky_exposure` only; aerial perspective refused; actionable missing-HDRI error | `python/forge3d/terrain_params.py`, `src/terrain/render_params/decode_atmosphere.rs`, `src/terrain/renderer/atmosphere.rs` (`SKY_MODEL_HDRI`, `HdriSkyState`, `hdri_world_to_env_rows`), `src/shaders/sky_hdri.wgsl` (new), `src/terrain/renderer/{upload,offline,aov,media,core,constructor}.rs`, `draw/{execute,mod}.rs`, `interactive/{execution,cartographic_depth}.rs`, `python/forge3d/map_scene.py` |
| `LightingPreset.settings['ibl']['intensity']` through `_TerrainRenderResources.env_maps` / `IBL.from_hdr` | intensity in the cache key (`23a23103`) | IBL cached by HDR bytes only and always built at `intensity=1.0`: the requested intensity never reaches the IBL | Studio `test_the_toon_viz_ibl_off_reaches_pixels`; Lighting tab IBL slider | key = (HDR content digest, normalized intensity); default 1.0, explicit 0 kept; negative/non-finite refused in Python and native; bounded LRU; logged | `python/forge3d/map_scene.py` (`_normalized_ibl_intensity`, `env_maps`, `IBL_CACHE_CAPACITY`), `src/lighting/ibl_wrapper.rs` |
| `MapScene.last_aov_frame`, `MapScene.last_terrain_params` | present (`8a4fd53f`, `23a23103`) | `AttributeError` | `src-tauri/src/studio_render.py:783, 1011`; `project_terrain_points(shared_frame=True)` at `:2129, :2753, :2939, :3045` | the AOV frame and exact `TerrainRenderParams` of the last render | `python/forge3d/map_scene.py` |
| `MapScene.last_frame` → `MapSceneFrame`, `MapScene.release_frame()` | — (new versioned equivalent) | absent | (Phase D consumer) | `forge3d.mapscene.frame/1`: beauty + requested planes + `TerrainFrameProjection`, owned copies, explicit release, cleared at render start | `python/forge3d/map_scene_frame.py` (new), `python/forge3d/map_scene.py`, `map_scene.pyi` |
| `TerrainRenderParams.project_terrain_points(points, shared_frame=)` | present | **present, unchanged** (11 references in `src/terrain/render_params/py_api.rs` on both) | as above | already passes; reused by `TerrainFrameProjection` | — |
| `_forge3d.__contracts__` / `forge3d._native.NativeExtensionMismatch` | — | absent | Studio engine probe (`src-tauri/src/forge3d.rs`, `import forge3d`) | a present but mismatched extension is refused at `import forge3d` | `src/lib_native.rs` (`NATIVE_CONTRACTS`), `python/forge3d/_native.py` |

Native owners were found by searching the selected checkout for each
`#[pyfunction]`/`#[pymethods]` binding (`rg -n "fn geometry_instance_mesh_gpu_render_py|fn from_hdr|fn set_intensity|\"hosek-wilkie\" =>" src`).

### Documented limits

* `OrbitCamera` has no roll and MapScene has no crop window; the frame and
  projection tests cover non-square frames. Roll and crop are applied by
  Studio after the engine frame (out of Phase C scope).
* The HDRI sky samples the equirect at mip 0 with bilinear filtering; very
  large environments (above the adapter's `max_texture_dimension_2d`) are
  refused with an actionable error.
* `IBL_CACHE_CAPACITY = 4` environments per shared renderer.
* Final-frame cache (C05 recheck): ANAMNESIS keys a replayable frame on the
  pinned HDR bytes, the IBL resource fingerprint (which includes the
  intensity's float bits) and the recipe settings. It needed no change.
  `test_the_frame_cache_keys_on_intensity_and_hdr_bytes` pins this: a changed
  intensity and changed bytes each miss, and a repeat hits.
* No test-only override exists in the changed production code: the Phase C
  diff of `python/` and `src/` reads no environment variable and has no test
  hook. The only environment variable added, `FORGE3D_PHASE_C_EVIDENCE`, is
  read by the test helper alone.

## 3. Contract tests and the clean-base baseline

Every contract test file was run against the control wheel (the clean
upstream base) and against the candidate, both installed, with
`FORGE3D_TEST_INSTALLED_WHEEL=1 FORGE3D_NO_BOOTSTRAP=1 PYTHONNOUSERSITE=1`
(the conftest then refuses any repository-local import).

| Contract | Test target | Control (upstream) | Candidate |
| --- | --- | --- | --- |
| C02 | `tests/test_mesh_gpu_camera.py` + native `render::mesh_camera::tests` | 38 failed (`camera` keyword unknown) | 38 passed; native 6 passed |
| C03 | `tests/test_write_hdr.py` | collection error (`ImportError: write_hdr`) | 24 passed (incl. the clean-interpreter import from the installed wheel) |
| C04 | `tests/test_hdri_sky.py` + native `atmosphere::hdri_frame_tests` | 17 failed, 5 passed (the 5 are analytic-model / unknown-model regression guards) | 22 passed; native 2 passed |
| C05 | `tests/test_ibl_intensity_cache.py` | 25 failed, 1 passed (the native negative-intensity guard, already upstream) | 26 passed |
| C06 | `tests/test_mapscene_frame.py` | 24 failed (`last_frame`, `forge3d.map_scene_frame` absent) | 24 passed |
| C07 | `tests/test_native_capabilities.py` (handshake) | 11 failed, 5 passed (no `REQUIRED_NATIVE_CONTRACTS`) | 16 passed |

Fixtures are independent of the engine under test: `tests/_engine_contract_scenes.py`
has its own RGBE writer, cardinal and ramp environments, and an independent
transcription of the Z-up orbit rays; the mesh tests use their own pinhole model.

## 4. Build and toolchain

| Item | Candidate | Control (rollback) |
| --- | --- | --- |
| Source | branch `phase-c/engine-contracts` at `74a8a2d4` (built from the working tree before its last three commits were recorded; afterwards `git diff e5c8bb7e HEAD -- src Cargo.* pyproject.toml` is empty and all 184 installed `forge3d/*.py[i]` files equal `HEAD`, line endings aside) | tag `v1.53.1` `e85d3c8f` |
| Wheel | `forge3d-1.53.1-cp310-abi3-win_amd64.whl` | same name |
| Wheel SHA-256 | `0fb1c6277dffa33381e84f2be58897c0a3792b1a5a3c328079bfba2341f9389b` | `ff9a1c676a1baf75be528befb947ef17de19a52ecab641634f229388ec234921` |
| `forge3d/_forge3d.pyd` SHA-256 (in wheel = installed) | `26333f2001cd03fe0e1899335f3fc9be8c83c838d62f2599cd6b6f6fa3aee268` | `d5af8717c4e88d66af33a43ba86b326c28b70f8644dba50e4a1c1fde8e45514c` |
| `_forge3d.__contracts__` | `mesh-gpu-camera/1`, `sky-hdri/1`, `ibl-intensity/1` | none (attribute absent) |
| Wheel tag / ABI | `cp310-abi3-win_amd64` (Generator maturin 1.16.0), stable ABI 3, CPython ≥ 3.10 | same |
| RECORD entries verified | 212 (one more than control: `forge3d/map_scene_frame.py`) | 211 |
| Profile | `release-lto` (fat LTO, 1 codegen unit, `panic = "abort"`, symbols stripped) | — |
| Features (`[tool.maturin].features`) | `extension-module, weighted-oit, enable-pbr, enable-tbn, enable-gpu-instancing, enable-staging-rings, enable-inverse-pt, copc_laz, cog_streaming, gis-remote, geos-topology, atmosphere-bake, shader-contract-asserts, enable-globe, splat-fusion` | same |
| Lockfiles | `Cargo.lock` SHA-256 `be55d2a8da66edf89db65b1bef762d798f6e6d0b1784b1324581f8f04895bb20` (unchanged from base); `pyproject.toml` `8759fc2573d88b6c23bbb6234044005647675b486e559ee9b172ade45c55f9b1` (unchanged) | — |
| Rust | rustc 1.97.1 (`8bab26f4f` 2026-07-14), cargo 1.97.1, host `x86_64-pc-windows-msvc` | — |
| C/C++ toolset | Visual Studio Community 2022 17.14.36310.24, MSVC 14.44.35207 | — |
| Build interpreter | CPython 3.13.14 (MSC v.1944, AMD64) | — |
| Test interpreter | CPython 3.13.14, fresh `venv`, `PYTHONNOUSERSITE=1`, deps pinned to the control freeze: numpy 2.5.5, scipy 1.18.1, rasterio 1.5.2, affine 3.0.1, pillow 13.0.0, pytest 9.2.0, plus pyproj 3.8.0 and shapely 2.2.0 (needed by the GIS regression files) | same |
| GPU adapter | NVIDIA GeForce RTX 3070, Vulkan, driver 610.60, discrete, no software fallback | same |

The LTO build is not byte-reproducible: rebuilding the same tree gives a
different native digest. The digests above therefore identify this artifact,
not the tree, and the archived wheel is the qualified input.

The candidate keeps the version `1.53.1`: picking a release number is not a
Phase C decision. It is told apart from the control by its wheel and native
digests above and, at runtime, by `_forge3d.__contracts__`.

Commands (from the worktree root):

```sh
maturin build --profile release-lto -i <python3.13> -o <out>
cargo fmt --check
cargo forge3d-clippy-acceptance            # alias; ends in -D warnings
cargo test --lib --features default,extension-module,enable-pbr,enable-tbn,enable-gpu-instancing,enable-staging-rings,weighted-oit,enable-globe -- hdri_frame_tests mesh_camera
# fresh env: python -m venv E; E/python -m pip install -r <control freeze minus forge3d>; pip install --no-deps <wheel>
E/python -I scripts/phase_c_qualify_wheel.py <wheel> report.json <worktree>
FORGE3D_TEST_INSTALLED_WHEEL=1 FORGE3D_NO_BOOTSTRAP=1 PYTHONNOUSERSITE=1 E/python -m pytest -p no:cacheprovider --junitxml=X <tests>
python scripts/assert_junit_zero_skips.py X
```

## 5. Qualification (C07)

All runs use the installed artifact from a fresh environment
(`D:\forge3d\cache\phase-c-envs\candidate-final2`), never the source tree.
The wheel was rebuilt once (`final` → `final2`) after the regression set
found the two `map_scene.py` defects fixed in `3d051efc`; every result below
is from `final2`. The mandatory GPU lanes are switched on for every run
(`tools/lanes.env`): `FORGE3D_RUN_GPU_ANAMNESIS`, `FORGE3D_RUN_TERRAIN_GOLDENS`,
`FORGE3D_RUN_ORBIS_GPU`, `FORGE3D_RUN_OBLIQUA_GPU`, `FORGE3D_RUN_PRESET_PARITY`,
`FORGE3D_TESSELLA_REQUIRED_GPU`, and `FORGE3D_EXPECTED_ADAPTER_PROBE` pointing at
`runs/adapter-probe.json` (`scripts/terrain_ci_probe.py --mode terrain --require-nvidia-vulkan --json`).

### 5.1 Installed artifact

`scripts/phase_c_qualify_wheel.py` (run with `python -I` from outside the
checkout) passed: all 212 RECORD entries match their installed files (hash and
size); `forge3d`, `forge3d._forge3d` and all 103 imported `forge3d.*` modules
resolve under the environment's `site-packages`; the source checkout is not on
`sys.path`; the installed `.pyd` equals the one inside the wheel. Report:
`candidate-final2-report.json`. The same check repeated after every run below
(`candidate-final2-report-post.json`) found the environment unchanged. During `reg3` a
regression-set test started the conftest's `maturin develop` bootstrap in a child
process. It wrote an ignored `python/forge3d/_forge3d.pyd` into the checkout and
modified the tracked `python/forge3d/forge3d.pdb`, which was restored. The installed
artifact under test was not touched.

### 5.2 Conformance

| Lane | Result | Skips |
| --- | --- | --- |
| Contract fixtures C02–C07 (`tests/test_{write_hdr,mesh_gpu_camera,hdri_sky,ibl_intensity_cache,mapscene_frame,native_capabilities}.py`, HEAD `74a8a2d4`) | 150 passed | 0 (`scripts/assert_junit_zero_skips.py`) |
| Native unit tests with `extension-module` (`render::mesh_camera`, `atmosphere::hdri_frame_tests`) | 8 passed | 0 |
| Native unit tests, CI feature set (`shader_sources`: WGSL assembly and validation, incl. `sky_hdri`) | 18 passed | 0 |
| Source gates (`test_shader_proofs`, `test_shader_reachability`, `test_world_coord_f32_gate`, `test_api_contracts`, `test_alpha_source_gate`) | 241 passed | 0 |
| Studio's seven contract tests (`tests/test_studio_mesh_composite.py` ×3, `tests/test_studio_render_service.py` ×4; `FORGE3D_STUDIO_PYTHON` = candidate env) | 7 passed | 0 |
| Studio full Python suite (Studio `8f7531b5`) | 84 passed | 0 |
| `cargo fmt --check`; `cargo forge3d-clippy-acceptance` | clean, 0 warnings | — |
| Upstream regression set (125 files, 2523 tests; CI env, HEAD `3990b316`) | 2485 passed, 1 xfailed, 1 failed (identical on the control; see below) | 35, each identical on the control; none in a mandatory GPU lane |

Measured contract evidence (CSV under `runs/candidate-final2/evidence/`):

* C02, observed silhouette centroid vs the independent pinhole (px): 128²,
  320×200, 200×320 and 256×144 frames all within 0.2 px. Studio-scale orbit
  at 256²: 40° observed (183.50, 118.06) vs projected (183.47, 118.06); 70°
  (157.00, 123.00) vs (156.83, 122.83). Both stay right of x = 128, and the
  40° offset (55.5 px) exceeds the 70° offset (29.0 px) by 26.5 px. The mesh
  changes 118 pixels (summed |ΔRGB| > 8; > 20 required) and removing it
  restores the baseline exactly. The Studio-boundary cases (rectangular
  output, explicit null FOV with the 45° fallback) are Studio's own
  `test_studio_mesh_composite.py`, passing above.
* C05 on the 512² Fuji frame: every toggle of 1 → 0 → 1 and 0 → 1 → 0 changes
  26 182 pixels (> 1 000 required); the warm endpoint equals a fresh-process
  render exactly (0 pixels, max |Δ| 0).

**Regression scope.** The set is every upstream test file (125 of 442) that
references a changed symbol. It was chosen with
`grep -lE "SkySettings|IBL\.from_hdr|instance_mesh_gpu_render|MapScene\(|last_aov_frame|_write_minimal_hdr|env_maps|sky_model|render_sky" tests/test_*.py`,
minus the Phase C contract files (list: `regression-set.txt`). The candidate
ran them from the branch checkout; the control ran the files listed below from
the base checkout (`.worktrees/phase-c-base`), so each wheel was tested with
its own tests.
The remaining 317 upstream files were not run in this qualification.

**Runs.** The candidate ran the whole set twice.

1. `reg2`, with the GPU lanes of `tools/lanes.env`: 2472 passed, 5 failed,
   10 errors, 35 skipped, 1 xfailed, in 4 h 45 min. That run includes the
   10 000-mutation native ANAMNESIS test, which passed.
2. `reg3`, after the golden refresh, with CI's backend pin as well
   (`tools/lanes-ci.env`): 2485 passed, 1 failed, 35 skipped, 1 xfailed, in 1 h 28 min.
   The one failure is the device-fingerprint test in the table below. This run deselects only the 10 000-mutation
   test, which `reg2` had already passed.

The full control run of the same set was stopped after 5 h, still in the
10 000-mutation test. The control build runs about 5× slower on this machine
(its recipe-golden file takes 166 s against the candidate's 33 s), which fits
the Vulkan validation output it prints, so a full pass was not practical.
Instead, every candidate failure, error and skip was rerun from the base
checkout under the control wheel with the same environment:

| Candidate result in `reg2` | Control, same environment | Resolution |
| --- | --- | --- |
| `test_recipe_goldens[mapscene_terrain_raster]`, `[mapscene_material_maps]` failed | passed | the intended C05 change; goldens re-rendered ([5.5](#55-intended-pixel-change-recipe-goldens)) |
| `test_anamnesis_inertness::test_native_hdr_cache_preserves_eight_byte_texels` failed | failed identically | needs CI's `WGPU_BACKEND=vulkan` for deterministic mode. Passes on both with the pin, and in `reg3` |
| `test_anamnesis_scene::test_public_scene_600_frame_fresh_process_acceptance` failed | passed | a timing ratio (warm replay must be ≤ 1/10 of cold): 0.678 s vs 5.446 s, measured while the control job loaded the machine. Passes in isolation (two runs) and in `reg3` |
| `test_anamnesis_inertness::test_unqualified_native_profile_retains_real_device_fingerprint` failed | failed identically | needs `FORGE3D_DETERMINISTIC=1` as well as the pin; no CI workflow names this test. Passes on both with them; it is the one `reg3` failure |
| `test_terrain_vt_pbr_families` (10 setup errors) | identical errors | an upstream fixture bug: an adapter probe with `requested_backend: null` is read as the backend name `"None"`. With a probe written under CI's `WGPU_BACKEND=vulkan`, 16 of 16 pass on both, and in `reg3` |
| 33 skips in 9 files | the same 33 skips, same reasons | the Metal-only AETHER reference (6); the AUTOCHIRON and SIDERA viewer references, which run only with `FORGE3D_DETERMINISM_TEST_BACKEND=vulkan` (with it both pass on the candidate; on the control AUTOCHIRON fails and SIDERA passes); the `resurgam-test-hooks` build (12); absent HDR test assets, e.g. `assets/snow_field_4k.hdr` (7); the M-06 viewer lane (2); interactive-viewer opt-ins (2); OIDN and mypy not installed |
| 2 skips, `test_recipe_goldens` backend-variant proofs | the same | not selected by default; the NVIDIA proof passes when selected |

No failure appears on the candidate alone except the intended golden change.
No mandatory GPU lane was skipped: ANAMNESIS, terrain goldens, ORBIS,
OBLIQUA, preset parity and TESSELLA all executed.

### 5.3 Behaviour that must not change

`tests/phase_c_control_parity.py` ran twice under the control and once under
the candidate (`final2`). All 16 content digests are identical between control and
candidate: the default-lighting beauty PNG; the HDR beauty pixels
(`hdr_frame`); the four analytic skies (aerial perspective off) and
Hosek–Wilkie with aerial perspective; the built-in 2×2 environment; the legacy
no-camera mesh RGBA; and the exact float32 arrays handed to the EXR writer
for every albedo/normal/depth file export. Only EXR container bytes differ,
and they differ between the two control runs as well (the encoder's output
is not reproducible run to run), so EXR files are compared through their
input arrays.

### 5.4 Mismatched extension and rollback

In a disposable environment (`mismatch-disposable2`) built from the candidate
wheel, the control's `_forge3d.pyd` (`d5af8717…`) was copied over the
candidate's. `python -I -c "import forge3d"` exits 1:

```
forge3d._native.NativeExtensionMismatch: forge3d 1.53.1 refuses the native extension
...\mismatch-disposable2\Lib\site-packages\forge3d\_forge3d.pyd: it reports version '1.53.1'
and contracts []; missing ['mesh-gpu-camera/1', 'sky-hdri/1', 'ibl-intensity/1'].
Reinstall the forge3d wheel so the Python package and its _forge3d extension come from the same build.
```

The exact control wheel (`ff9a1c67…`) was then force-reinstalled into the same
environment. Its installed-artifact report again shows the control's 211
RECORD entries and native `d5af8717…` (`rollback2-report.json`), and the
parity script (`runs/p3-rollback/`) reproduces all 16 recorded control
content digests; only EXR container bytes differ, as between two control runs. The control wheel stays unchanged as the
rollback artifact, and the Studio pin `98040910` is not touched.

The reverse direction (a control Python package over a candidate extension)
cannot be refused retroactively: the control predates the handshake. It is
harmless, because the control never calls the new native contracts.

### 5.5 Intended pixel change: recipe goldens

C05 changes pixels on purpose, wherever a recipe asks for an IBL intensity
other than 1. Every recipe golden lights with the `rainier_showcase` preset,
and that preset sets `settings['ibl']['intensity'] = 0.3`. The control
always built the shared IBL at 1.0, and the native terrain renderer reads the
intensity only from the IBL object. So the preset's 0.3 never reached the
image, and the goldens recorded that.

| Scenes (24 rendered) | Candidate vs control |
| --- | --- |
| `mapscene_screen_space_contact`, `mapscene_concordia` | identical |
| the other 22 renders (21 distinct scenes) | darker by a mean of 0.93–2.13 levels, max 8 |
| of those, over the 2.0 MAD / 0.995 SSIM gate | `mapscene_terrain_raster` (MAD 2.1348; the `nvidia-vulkan` variant too), `mapscene_material_maps` (SSIM 0.9889) |

Pixel review: with `env_maps` forced back to intensity 1.0, the candidate
reproduces all 24 control renders byte for byte (`runs/rg-force1-tmp`). The
requested intensity is therefore the only change. `3990b316` re-rendered the
21 changed canonical goldens and the `nvidia-vulkan` variant with
`FORGE3D_UPDATE_RECIPE_GOLDENS=1` on the RTX 3070 / Vulkan lane, which is
upstream's own practice. The pinned and unpinned renders are identical.
Afterwards `tests/test_recipe_goldens.py` gives 35 passed, 2 skipped. The
skips are the Metal and NVIDIA backend-variant proofs, which run only when
selected. The NVIDIA proof passes when selected
(`FORGE3D_RECIPE_GOLDEN_VARIANT=nvidia-vulkan`). The committed signed certificates are unchanged
and still verify. `mapscene_terrain_raster.metal.png` needs a Metal runner
and is **not** refreshed: the optional Metal diagnostic will report it until
it is re-rendered on macOS.

Nothing was published, tagged or pushed.

## 6. Commit boundaries

One commit per contract on `phase-c/engine-contracts`, on top of `85b620c5`.
Each one is reversible on its own, and each carries its own test target.

| Commit | Contract | Test target |
| --- | --- | --- |
| `20e738db` | shared fixtures (`tests/_engine_contract_scenes.py`) | — |
| `ee86e42f` | C02 mesh camera | `tests/test_mesh_gpu_camera.py`, `render::mesh_camera::tests` |
| `8de86694` | C03 `write_hdr` | `tests/test_write_hdr.py` |
| `831f252e` | C06 frame and projection | `tests/test_mapscene_frame.py` |
| `6fc4726f` | C04 HDRI sky | `tests/test_hdri_sky.py`, `atmosphere::hdri_frame_tests` |
| `4aea576b` | C05 IBL intensity | `tests/test_ibl_intensity_cache.py` |
| `e5c8bb7e` | C07 native handshake and qualification tools | `tests/test_native_capabilities.py`, `tests/phase_c_control_parity.py` |
| `8338c779` | C04 follow-up: the sRGB-transfer source check reads the HDRI-sky condition | `tests/test_atmosphere_reference.py` |
| `3d051efc` | C06 fix: frames publish from non-native params (no projection) and from AOV adapters without `has_*` flags | `tests/test_mapscene_frame.py`; regression files `test_mapscene_*` |
| `74a8a2d4` | C07 follow-up: parity hashes the natively saved HDR beauty pixels | `tests/phase_c_control_parity.py` |
| `3990b316` | C05 consequence: recipe goldens re-rendered now that the preset IBL intensity reaches pixels ([5.5](#55-intended-pixel-change-recipe-goldens)) | `tests/test_recipe_goldens.py` |

C06 lands before C04 and C05 because their GPU tests read their masks from
`MapScene.last_frame`. `python/forge3d/map_scene.py` is shared by C03–C06, so
it was split by hunk into cumulative stages from the base. Each stage parses
and has no name defined only by a later stage, and the last stage reproduces
the final file byte for byte.

Only the final tree was built into a wheel and qualified. The intermediate
commits were not built one by one.

## Evidence

Run directory: `D:\forge3d\cache\phase-c-envs\`. It is outside the repository
and is the local archive of both environments and their inputs.

| Evidence | Path (relative to the run directory) |
| --- | --- |
| Candidate wheel (qualified) | `wheels/final2/forge3d-1.53.1-cp310-abi3-win_amd64.whl` (`wheels/final/` is the superseded first build) |
| Control wheel (rollback) | `D:\forge3d-studio\.worktrees\forge3d-1.53.1-integration\wheels\forge3d-1.53.1-cp310-abi3-win_amd64.whl` |
| Environments | `candidate-final2/`, `control-1.53.1/`, `mismatch-disposable2/` (now holding the reinstalled control); freezes `*.freeze.txt` |
| Installed ABI reports | `candidate-final2-report.json`, `control-1.53.1-report.json`, `mismatch-disposable2-report.json`, `rollback2-report.json` |
| Build log | `final2-build.log` |
| Lane environment | `tools/lanes.env` (GPU lanes), `tools/lanes-ci.env` (plus CI's `WGPU_BACKEND=vulkan` and `runs/adapter-probe-vulkan.json`) |
| Qualification chain | `tools/qualify_chain.sh`; summary `runs/chain-final2.log` |
| Contract results (candidate) | `runs/candidate-final2/contracts.{log,xml}`, CSV `runs/candidate-final2/evidence/` |
| Contract results (control, clean base) | `runs/control-contracts/*.{log,xml}` (C06: `test_mapscene_frame-v2.xml`) |
| Source gates, source-text set | `runs/candidate-final2/{gates,source-text}.{log,xml}`; control `runs/src2-control-1.53.1.{log,xml}` |
| Clippy | `runs/final/clippy.log` (no Rust changed after it) |
| Native unit tests | `cargo-test.log`, `cargo-test-ext.log` |
| Studio suites | `runs/candidate-final2/studio-{focused,full}.{log,xml}` |
| Regression set | `regression-set.txt`; `runs/reg2-candidate-final2.{log,xml}`, `runs/reg3-candidate-final2.{log,xml}`; control comparisons `runs/{an3,an3v-*,t5,rg,rg-force1,nv,skipf,vtp,fp}-{cand,ctrl}*` |
| Recipe golden review | `runs/rg-ctrl-tmp/`, `runs/rg-cand-tmp/`, `runs/rg-force1-tmp/` (renders), `runs/rg-verify-unpinned.xml` |
| Parity | `runs/p3-control-a/`, `runs/p3-control-b/`, `runs/candidate-final2/parity/`, `runs/p3-rollback/` (`digests.json`, `.npy` arrays) |
| Mismatch and rollback | `runs/mismatch2-setup.log`, `runs/mismatch2-import.log`, `rollback2-report.json`, `runs/p3-rollback/` |
