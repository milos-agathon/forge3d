# Phase C: Studio engine contracts — upstream audit and candidate qualification

Date: 2026-12-10 (first issued 2026-12-08) · Branch `phase-c/engine-contracts`; qualified code at `830962f4` · Roadmap tasks C01–C07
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
| Public control wheel | `forge3d-1.53.1-cp310-abi3-win_amd64.whl` | SHA-256 `ff9a1c676a1baf75be528befb947ef17de19a52ecab641634f229388ec234921` |
| Studio pin wheel | `forge3d-1.49.0-cp310-abi3-win_amd64.whl` | SHA-256 `546a9f2f03054024e0a2eaa990a13333d051dd9682358be9b085ba36ab6eefc5`, the Studio control build of `98040910`; the rollback target |

The pin is a Studio integration branch that never merged into `main`; the
release tag therefore lacks every contract below. Phase C ports only the
missing behaviour onto the upstream base. No pin history is merged: each
contract is re-implemented and tested on the upstream tree, with one commit
per contract (see [Commit boundaries](#6-commit-boundaries)).

## 2. Per-symbol table

"Upstream" is the observable behaviour of `85b620c5`: the public control wheel, and `base-lto`, that commit built with the candidate's toolchain.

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

* `OrbitCamera` has no roll and MapScene renders no crop window. Studio rolls
  by rendering a larger sensor and resampling it. The frame contract covers
  that step: `MapSceneFrame.view(crop=, roll_deg=, size=)` returns a frame
  resampled into the cropped and rolled image, and `TerrainFrameProjection.view`
  projects into that same image. The roll uses Studio's `RolledFrame` affine.
  The beauty is bilinear; every AOV plane is nearest, so its background
  sentinel and unit normals survive. `test_crop_and_roll_keep_projected_landmarks_registered`
  checks the planes and projected landmarks for crop, roll and crop + roll
  on the non-square GPU frame, against an independent PIL affine.
* A render served from the ANAMNESIS frame cache publishes a frame with
  `replayed=True`. Its beauty is the replayed bytes. Its projection is rebuilt
  from the recipe with the same terrain samples, no-data floor, CHRONOS frame
  and internal size, so its projected points equal the drawn frame's exactly.
  A replay has no AOV planes, because a cacheable render requests none.
  Before the fix in `f3c031c0`, a replay left `last_frame` and
  `last_terrain_params` as `None`. The projection costs the replay one
  heightmap load. On the 2594² Fuji DEM at 512×384 that is about 30 ms on top
  of about 270 ms (median of 7), against a 39 s cold render
  (`tools/replay_cost.py`, `runs/replay-cost-final3.txt`). `anamnesis.render_sequence`, which the ANAMNESIS
  timing tests drive, does not take this path. If the frame cannot be built,
  the replay writes no image and publishes no frame (`830962f4`).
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

Every contract test file was run against two clean-base controls and against
the candidate, all installed, with
`FORGE3D_TEST_INSTALLED_WHEEL=1 FORGE3D_NO_BOOTSTRAP=1 PYTHONNOUSERSITE=1`
(the conftest then refuses any repository-local import). The controls are the
public `1.53.1` wheel and `base-lto`, the selected base `85b620c5` built with
the candidate's own profile and toolchain ([4](#4-build-and-toolchain)). The
contract files come from the candidate's `HEAD` `830962f4`.

| Contract | Test target | Control `1.53.1` | Control `base-lto` | Candidate `final3` |
| --- | --- | --- | --- | --- |
| C02 | `tests/test_mesh_gpu_camera.py` + native `render::mesh_camera::tests` | 38 failed (`camera` keyword unknown) | 38 failed | 38 passed; native 6 passed |
| C03 | `tests/test_write_hdr.py` | collection error (`ImportError: write_hdr`) | the same | 24 passed (incl. the clean-interpreter import from the installed wheel) |
| C04 | `tests/test_hdri_sky.py` + native `atmosphere::hdri_frame_tests` | 27 failed, 6 passed | 27 failed, 6 passed | 33 passed; native 2 passed |
| C05 | `tests/test_ibl_intensity_cache.py` | 25 failed, 1 passed | 25 failed, 1 passed | 26 passed |
| C06 | `tests/test_mapscene_frame.py` | 40 failed | 40 failed | 40 passed |
| C07 | `tests/test_native_capabilities.py` (handshake) | 11 failed, 5 passed | 11 failed, 5 passed | 16 passed |
| | total | 141 failed, 17 passed, 1 error | the same | 177 passed, 0 skipped |

The controls pass only guards that hold on any build:

* **C04.** The four analytic models still validate, unknown models are still
  rejected, and the landmark fixture matches its pinned SHA-256.
* **C05.** The native negative-intensity guard, which is already upstream.
* **C07.** The pre-existing import-order and export-identity checks, which the
  handshake must keep.

Fixtures are independent of the engine under test: `tests/_engine_contract_scenes.py`
has its own RGBE writer, cardinal, ramp and asymmetric-landmark environments,
and an independent transcription of the Z-up orbit rays; the mesh tests use
their own pinhole model; the crop and roll checks use PIL's affine resampler.

**C01 full baseline.** The whole regression set ([5.2](#52-conformance)) ran
unchanged against `base-lto` from the base checkout (`.worktrees/phase-c-base`
at `85b620c5`, clean before and after). It ran with CI's lane environment
(`tools/lanes-ci.env`) and nothing deselected, so this includes the
10 000-mutation ANAMNESIS test. It took 8 h 42 min (`runs/reg4-base-lto.*`):

| Base result | Count | Tests |
| --- | --- | --- |
| passed | 2484 | — |
| failed | 3 | `test_anamnesis_inertness::test_unqualified_native_profile_retains_real_device_fingerprint` (`RuntimeError: terra-determinata-native-portable-v1 requires FORGE3D_DETERMINISTIC=1`; a lane-environment failure, explained in [5.2](#52-conformance)); `test_anamnesis_scene::test_public_scene_600_frame_acceptance` and `::test_public_scene_600_frame_fresh_process_acceptance` (warm-replay speed ratios, e.g. 9.9× against the 20× floor, measured while two full regressions shared the GPU; both builds sit near this floor, [5.2](#52-conformance)) |
| skipped | 35 | the reasons in [5.2](#52-conformance) |
| xfailed | 1 | — |

## 4. Build and toolchain

| Item | Candidate `final3` | Base build `base-lto` | Public control | Studio pin (rollback) |
| --- | --- | --- | --- | --- |
| Source | `phase-c/engine-contracts` at `830962f4`; the working tree differed from it only in this document | `85b620c5`, the `phase-c-base` worktree | tag `v1.53.1` `e85d3c8f` | `98040910` |
| Wheel | `forge3d-1.53.1-cp310-abi3-win_amd64.whl` | same name | same name | `forge3d-1.49.0-cp310-abi3-win_amd64.whl` |
| Wheel SHA-256 | `3452afe5aed74dd0b52fafe084ae3340266ef88fc033f381e6a7c84c714334ba` | `b7fc2d94e529189f0a8232d6b9fe180919de02e6f6aa88306b827db82e1f0a0b` | `ff9a1c676a1baf75be528befb947ef17de19a52ecab641634f229388ec234921` | `546a9f2f03054024e0a2eaa990a13333d051dd9682358be9b085ba36ab6eefc5` |
| `forge3d/_forge3d.pyd` SHA-256 (in wheel = installed) | `1d2d64d1cd9a5e3f24fd30366cb50b69408fbd6d9cd4d8cc133509626dd6b40c` | `f18e1b706321dd45aa2829850dcc123bad7bad3fbff7c48210edf54f2ac9102b` | `d5af8717c4e88d66af33a43ba86b326c28b70f8644dba50e4a1c1fde8e45514c` | `2c821c7f9a14dc79cd69faa535309ec43e7e73f1fcd159fec8343c7cb084a3f4` |
| `_forge3d.__contracts__` | `mesh-gpu-camera/1`, `sky-hdri/1`, `ibl-intensity/1` | none | none | none (predates the handshake) |
| RECORD entries verified | 212 (one more than the base: `forge3d/map_scene_frame.py`) | 211 | 211 | — |
| Profile | `release-lto` (fat LTO, 1 codegen unit, `panic = "abort"`, symbols stripped), 12 min 31 s | `release-lto`, 13 min 07 s | release | Studio's build |

Common to `final3` and `base-lto`:

* **Wheel tag and ABI.** `cp310-abi3-win_amd64` (Generator maturin 1.16.0), stable ABI 3, CPython ≥ 3.10.
* **Features** (`[tool.maturin].features`). `extension-module, weighted-oit, enable-pbr, enable-tbn, enable-gpu-instancing, enable-staging-rings, enable-inverse-pt, copc_laz, cog_streaming, gis-remote, geos-topology, atmosphere-bake, shader-contract-asserts, enable-globe, splat-fusion`.
* **Lockfiles.** Both are unchanged from the base:
  * `Cargo.lock` SHA-256 `be55d2a8da66edf89db65b1bef762d798f6e6d0b1784b1324581f8f04895bb20`;
  * `pyproject.toml` SHA-256 `8759fc2573d88b6c23bbb6234044005647675b486e559ee9b172ade45c55f9b1`.
* **Rust.** rustc 1.97.1 (`8bab26f4f` 2026-07-14), cargo 1.97.1, host `x86_64-pc-windows-msvc`.
* **C/C++ toolset.** Visual Studio Community 2022 17.14.36310.24, MSVC 14.44.35207.
* **Build interpreter.** CPython 3.13.14 (MSC v.1944, AMD64).
* **Test interpreter.**
  * CPython 3.13.14, in a fresh `venv` per wheel, with `PYTHONNOUSERSITE=1`.
  * Dependencies are pinned to the control freeze: numpy 2.5.5, scipy 1.18.1, rasterio 1.5.2, affine 3.0.1, pillow 13.0.0 and pytest 9.2.0.
  * The GIS regression files also need pyproj 3.8.0 and shapely 2.2.0.
  * `final3-xarray` is the same environment plus the optional `xarray` extra.
* **GPU adapter.** NVIDIA GeForce RTX 3070, Vulkan, driver 610.60, discrete, no software fallback.

The LTO build is not byte-reproducible: rebuilding the same tree gives a
different native digest. The digests above therefore identify this artifact,
not the tree, and the archived wheel is the qualified input. `base-lto`
exists so that every timing-sensitive comparison sets the candidate against
the same compiler, profile and features. The public control wheel was
built differently and runs about 5× slower on this machine.

The candidate keeps the version `1.53.1`: picking a release number is not a
Phase C decision. It is told apart from the base by its wheel and native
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
(`D:\forge3d\cache\phase-c-envs\candidate-final3`), never the source tree.
The wheel was built three times:

* `final`, superseded after the regression set found the two `map_scene.py`
  defects fixed in `3d051efc`.
* `final2`, superseded after review found the replay and crop/roll gaps that
  `f3c031c0` and `830962f4` close.
* `final3`. Every result below is from `final3`.

The mandatory GPU lanes are switched on for every run
(`tools/lanes.env`): `FORGE3D_RUN_GPU_ANAMNESIS`, `FORGE3D_RUN_TERRAIN_GOLDENS`,
`FORGE3D_RUN_ORBIS_GPU`, `FORGE3D_RUN_OBLIQUA_GPU`, `FORGE3D_RUN_PRESET_PARITY`,
`FORGE3D_TESSELLA_REQUIRED_GPU`, and `FORGE3D_EXPECTED_ADAPTER_PROBE` pointing at
`runs/adapter-probe.json` (`scripts/terrain_ci_probe.py --mode terrain --require-nvidia-vulkan --json`).

### 5.1 Installed artifact

`scripts/phase_c_qualify_wheel.py` was run with `python -I` from outside the
checkout, and it passed:

* All 212 RECORD entries match their installed files, by hash and size.
* `forge3d`, `forge3d._forge3d` and all 103 imported `forge3d.*` modules resolve
  under the environment's `site-packages`.
* The source checkout is not on `sys.path`.
* The installed `.pyd` equals the one inside the wheel.

The report is `candidate-final3-report.json`. After every run below the same
check was repeated, and `pip freeze` was compared with the freeze taken at
install (`candidate-final3-report-post.json`). Neither had changed. Every run
records `git status` of the checkout it ran from before and after; none
changed it.

### 5.2 Conformance

| Lane | Result | Skips |
| --- | --- | --- |
| Contract fixtures C02–C07 (`tests/test_{write_hdr,mesh_gpu_camera,hdri_sky,ibl_intensity_cache,mapscene_frame,native_capabilities}.py`, `HEAD` `830962f4`) | 177 passed | 0 (`scripts/assert_junit_zero_skips.py`) |
| Native unit tests with `extension-module` (`render::mesh_camera`, `atmosphere::hdri_frame_tests`) | 8 passed | 0 |
| Native unit tests, CI feature set (`shader_sources`: WGSL assembly and validation, incl. `sky_hdri`) | 18 passed | 0 |
| Source gates (`test_shader_proofs`, `test_shader_reachability`, `test_world_coord_f32_gate`, `test_api_contracts`, `test_alpha_source_gate`) | 241 passed | 0 |
| Source-text set (`source-text-set.txt`) | 594 passed | 1, `test_dask_stub.py`: real `xarray` is an optional extra, absent from the pinned environment. In `final3-xarray` (the same wheel plus `xarray`) the file gives 2 passed, 0 skipped |
| Studio's seven contract tests (`tests/test_studio_mesh_composite.py` ×3, `tests/test_studio_render_service.py` ×4; `FORGE3D_STUDIO_PYTHON` = candidate env), from a clean `git archive` of Studio `8f7531b5` | 7 passed | 0 |
| Studio full Python suite, same export | 84 passed | 0 |
| `cargo fmt --check`; `cargo forge3d-clippy-acceptance` | clean, 0 warnings, rerun on `830962f4` | — |
| CI's "Visual Goldens (NVIDIA Vulkan)" job, every step replayed ([5.6](#56-the-ci-gpu-job)) | every step passes with zero skips; ORBIS and physical-python are load-sensitive upstream, on the base too | 0 |
| Upstream regression set (125 files, 2523 tests; CI env; nothing deselected) | 2486 passed, 1 xfailed, 1 failed: the fingerprint test, failing identically on the base and passing on both under CI's `FORGE3D_DETERMINISTIC=1` (below) | 35, each identical on the base |

The Studio runs use a `git archive` export (`studio-8f7531b5/`). The live
Studio checkout holds another session's uncommitted edits to
`src-tauri/src/studio_render.py` and `tests/test_studio_render_service.py`, so
it is not a pinned input. In the export:

* those two files hash to their blobs at `8f7531b5`;
* the seven LFS DEMs are byte-identical to the checkout's.

Measured contract evidence (CSV under `runs/candidate-final3/evidence/`):

* **C02.** Observed silhouette centroid against the independent pinhole:
  * The 128², 320×200, 200×320 and 256×144 frames are all within 0.2 px.
  * At the Studio-scale orbit at 256², 40° is observed at (183.50, 118.06)
    against (183.47, 118.06) projected, and 70° at (157.00, 123.00) against
    (156.83, 122.83).
  * Both stay right of x = 128. The 40° offset (55.5 px) exceeds the 70°
    offset (29.0 px) by 26.5 px.
  * The mesh changes 118 pixels (summed |ΔRGB| > 8; more than 20 are
    required). Removing it restores the baseline exactly.
  * The Studio-boundary cases (rectangular output, and an explicit null FOV
    with the 45° fallback) are Studio's own `test_studio_mesh_composite.py`.
* **C04.** The asymmetric-landmark environment
  (`tests/fixtures/phase_c/asymmetric_landmarks.hdr`, pinned by SHA-256)
  draws a different cardinal pair at each of four yaws (0°, 90°, 180°, 270°).
  * Every landmark centroid lands within the frozen 0.5 px tolerance of the
    independent ray transcription; the largest deviation measured is 0.209 px
    (`c04_landmarks.csv`).
  * Every landmark covers between 248 and 340 pixels.
  * At every yaw there are two controls: the sky disabled, and no environment
    at all. Both draw one clear colour, identical to each other, with no
    landmark pixel. The HDRI view at the same yaw draws more than 200
    landmark pixels.
  * A mirrored copy of the environment fails the landmark check.
* **C05.** On the 512² Fuji frame:
  * Every toggle of 1 → 0 → 1 and 0 → 1 → 0 changes 26 182 pixels (more than
    1 000 are required).
  * The warm endpoint equals a fresh-process render exactly (0 pixels, max
    |Δ| 0).
* **C06.**
  * **Cache replay.** Each publishes a `replayed=True` frame. Its projection
    equals the drawn frame's for every probed point.
  * **Failed replay.** It publishes neither a frame nor the image.
  * **Crop and roll.** `FrameView` crop, roll and crop + roll keep every AOV
    plane and every projected landmark registered with the resampled beauty.
    This holds on the non-square GPU frame, against PIL's affine.

**Regression scope.** The set is every upstream test file (125 of 442) that
references a changed symbol. It was chosen with
`grep -lE "SkySettings|IBL\.from_hdr|instance_mesh_gpu_render|MapScene\(|last_aov_frame|_write_minimal_hdr|env_maps|sky_model|render_sky" tests/test_*.py`,
minus the Phase C contract files (list: `regression-set.txt`). Each wheel ran
its own tests:

* the candidate ran them from the branch checkout;
* `base-lto` ran them from the base checkout.

The remaining 317 upstream files are covered by CI's GPU job ([5.6](#56-the-ci-gpu-job)),
the source gates and the source-text set, as far as those reach.

**Runs.** The candidate ran the set from the branch checkout at `830962f4`
with `tools/lanes-ci.env`, in two parts:

* `reg5` completed 40 tests, all passed, before its process was stopped.
* `reg6` ran the other 2483 with those 40 deselected
  (`runs/reg6-candidate-final3/done.txt`) and took 6 h 37 min.

The checkout was clean before and after both parts. Together they cover all
2523 tests. The per-test comparison with the base's JUnit XML
(`tools/reg_compare.py`, output `runs/reg-compare-candidate-final3.txt`)
agrees with the other session's independent one (`runs/reg-compare-final3/`):

| Outcome | Candidate `final3` | Base `base-lto` |
| --- | --- | --- |
| passed | 2486 | 2484 |
| failed | 1 | 3 |
| skipped | 35 | 35 |
| xfailed | 1 | 1 |

* Both builds collected the same 2523 tests. Every skip, and the xfail, is the
  same test with the same reason on both.
* The only differing outcomes are the two 600-frame speed tests, which failed
  on the base and passed on the candidate.
* **The one candidate failure** is
  `test_anamnesis_inertness::test_unqualified_native_profile_retains_real_device_fingerprint`.
  It fails identically on the base. The test selects the portable compatibility
  profile, which requires `FORGE3D_DETERMINISTIC=1`. The local lane sets
  `FORGE3D_RUN_GPU_ANAMNESIS=1` globally without it. No CI step selects this
  test:
  * it is `@slow` and gated on `FORGE3D_RUN_GPU_ANAMNESIS`;
  * the fast lane (`ci_pytest_lane.py --profile fast`) runs with that flag but
    excludes slow tests;
  * the slow lane (`test-python-slow`) does not set the flag.

  Run alone (`tools/timing_ab.sh`, `tools/fail_rerun.sh`):

  | Fingerprint test, run alone | Candidate | Base |
  | --- | --- | --- |
  | with `FORGE3D_DETERMINISTIC=1` | 3 of 3 passed | 3 of 3 passed |
  | lane environment unchanged | 0 of 3 passed (same `RuntimeError`) | 0 of 3 passed (same `RuntimeError`) |

* **The 600-frame speed tests** were rerun alone, alternating between the two
  builds (`runs/failrerun-final3/`, `runs/timing-ab-final3/`):

  | Test | Candidate | Base |
  | --- | --- | --- |
  | `test_public_scene_600_frame_acceptance` (warm/cold ratio ≥ 20×) | 8 of 9 passed (miss: 19.28×) | 8 of 9 passed (miss: 18.87×) |
  | `test_public_scene_600_frame_fresh_process_acceptance` | 3 of 3 passed | 3 of 3 passed |

  * Over the six `timing-ab` rounds the candidate measured 20.9–123.7×
    (median 22.9×) and the base 18.9–27.1× (median 20.9×).
  * Both builds sit near the floor and miss it at the same rate. The machine
    was shared throughout with the self-hosted Actions runner (running the
    same ANAMNESIS tests) and with Phase E's replay. Together with the base's
    two misses in its full run, this is upstream marginality, not a Phase C
    change.

### 5.3 Behaviour that must not change

`tests/phase_c_control_parity.py` ran twice under the public control and once
under `final3`. Its 22 outputs compare as follows:

* **The 15 content digests.** These are identical between control and
  candidate, and between the two control runs:
  * the default-lighting beauty PNG;
  * the HDR beauty pixels (`hdr_frame`);
  * the four analytic skies (aerial perspective off) and Hosek–Wilkie with
    aerial perspective;
  * the built-in 2×2 environment;
  * the legacy no-camera mesh RGBA;
  * the exact float32 arrays handed to the EXR writer for every
    albedo/normal/depth file export.
* **The 7 EXR containers.** They also match once decoded. The headers are
  identical, and so is every tile's payload after RLE decoding
  (`tools/exr_content.py`, `runs/candidate-final3/parity/exr-content.jsonl`).
  Only the order the tiles are written in differs. That happens between the
  two control runs too (`hdr_exr_aovs_aov-normal.exr`), because the tile
  compression is parallel.

### 5.4 Mismatched extension and rollback to the Studio pin

`tools/rollback_pin.sh` rehearses the rollback in a disposable environment
(`rollback-final3`), with the exact Studio pin artifact: wheel `546a9f2f…`,
built from `98040910`, native `2c821c7f…`.

1. It installs the candidate `final3` (native `1d2d64d1…`).
2. It copies the pin's `_forge3d.pyd` over the candidate's. `python -I -c "import forge3d"` exits 1:

   ```
   forge3d._native.NativeExtensionMismatch: forge3d 1.53.1 refuses the native extension
   ...\rollback-final3\Lib\site-packages\forge3d\_forge3d.pyd: it reports version '1.49.0'
   and contracts []; missing ['mesh-gpu-camera/1', 'sky-hdri/1', 'ibl-intensity/1'].
   Reinstall the forge3d wheel so the Python package and its _forge3d extension come from the same build.
   ```
3. It force-reinstalls the pin wheel. The checks then show a clean pin:
   * the installed-artifact report passes (`3-pin-report.json`);
   * no file of the candidate is left behind (`stale=0`: every installed
     `forge3d` file is in the pin's RECORD);
   * the installed native equals the pin's (`2c821c7f…`);
   * `pip freeze` names the pin wheel by its SHA-256.
4. Studio `8f7531b5` passes with the pin installed: the seven contract tests
   give 7 passed and the full Python suite 84 passed, both with zero skips.
   Run from the clean export, the pin gives the same: 7 passed and 84 passed, zero skips
   (`runs/studio-clean-pin/`).
5. It rolls forward to the candidate. The report passes and the native is
   `1d2d64d1…` again.

The pin wheel and the candidate wheel are both kept unchanged as artifacts.
Nothing in Studio was changed, and the pin stays `98040910`.

The reverse direction cannot be refused retroactively: a pin or public
Python package over a candidate extension predates the handshake. It is
harmless, because neither calls the new native contracts.

### 5.5 Intended pixel change: recipe goldens

C05 changes pixels on purpose wherever a recipe asks for an IBL intensity
other than 1. Every recipe golden lights with the `rainier_showcase` preset,
and that preset sets `settings['ibl']['intensity'] = 0.3`. The control always
built the shared IBL at 1.0, and the native terrain renderer reads the
intensity only from the IBL object. So the preset's 0.3 never reached the
image, and the goldens recorded that.

| Scenes (24 rendered) | Candidate vs control |
| --- | --- |
| `mapscene_screen_space_contact`, `mapscene_concordia` | identical |
| the other 22 renders (21 distinct scenes) | darker by a mean of 0.93–2.13 levels, max 8 |
| of those, over the 2.0 MAD / 0.995 SSIM gate | `mapscene_terrain_raster` (MAD 2.1348; the `nvidia-vulkan` variant too), `mapscene_material_maps` (SSIM 0.9889) |

**Pixel review.** With `env_maps` forced back to intensity 1.0, the candidate
reproduces all 24 control renders byte for byte (`runs/rg-force1-tmp`). The
requested intensity is therefore the only change.

**Refresh.** `3990b316` re-rendered the 21 changed canonical goldens and the
`nvidia-vulkan` variant with `FORGE3D_UPDATE_RECIPE_GOLDENS=1` on the
RTX 3070 / Vulkan lane, which is upstream's own practice. The pinned and
unpinned renders are identical. The committed signed certificates are
unchanged and still verify.

**Result.** On `final3`, the whole of `tests/test_recipe_goldens.py` passes in
the regression set. CI's visual step ([5.6](#56-the-ci-gpu-job)) runs its gate
test and the NVIDIA render-and-match test, and both pass. The two
backend-variant proofs (Metal and NVIDIA) run only when selected; the NVIDIA
proof passes when selected (`FORGE3D_RECIPE_GOLDEN_VARIANT=nvidia-vulkan`).

`mapscene_terrain_raster.metal.png` needs a Metal runner and is **not**
refreshed. The optional Metal diagnostic will report it until it is
re-rendered on macOS.

### 5.6 The CI GPU job

`tools/ci_gpu_job.sh` replays every step of `.github/workflows/ci.yml`'s
"Visual Goldens (NVIDIA Vulkan)" job against the installed `final3`, from the
branch checkout at `830962f4`. Each step uses the job's own environment:
`WGPU_BACKEND=vulkan`, the `nvidia-vulkan` golden variants and the adapter
probe. Every step writes its own JUnit and is checked with the job's
`assert_junit_zero_skips.py`.

| Step | Result (`runs/ci-gpu-final3/`) |
| --- | --- |
| adapter probe | RTX 3070, Vulkan, driver 610.60, no software fallback |
| SUTURA | 182 passed |
| D02 raster styles | 3 passed |
| C06 publication | 87 passed |
| CHRONOS | 63 passed |
| visual (terrain and recipe goldens, SUBSTRATIA) | 47 passed |
| SIDERA | 5 passed |
| AETHER (probe, custom bake, suite) | 71 passed |
| ORBIS (`run_nvidia_visual_acceptance.py --suite orbis`), incl. `test_orbis_globe_quality.py` | 40 passed in each of three repeat runs ([below](#orbis-and-the-physical-viewer-steps-under-load)) |
| ORBIS evidence | written |
| AEQUITAS | 37 passed |
| PROMETHEUS | 46 passed |
| former quarantine | 128 passed |
| AUTOCHIRON | 44 passed |
| physical-python GPU checks | 11 passed |
| DIFFERENTIA | 5 passed |
| splat fusion | 35 passed |
| OBLIQUA, incl. `test_obliqua_poster.py` | 251 passed |
| physical-python (`scripts.ci_required_nvidia_python`) | 92 of 93 under load, the categoria viewer case passing 3 of 3 times on its own ([below](#orbis-and-the-physical-viewer-steps-under-load)) |
| the 41 GPU-only Rust checks, plus the globe check, each `cargo test --release --lib --features <CI's set> <check> -- --exact` | 42 of 42, each exactly "1 passed; 0 failed; 0 ignored" (`runs/ci-gpu-final3-rust/`) |

Every JUnit above has zero skips. Before and after the job, `git status` of
the checkout was the same.

#### ORBIS and the physical viewer steps under load

These two steps fail intermittently on this machine whenever other GPU work
runs alongside. Other sessions kept the GPU busy throughout, including two
full regression runs. Both steps fail on the same-toolchain base build too,
under the same conditions:

* **ORBIS streaming.** It does one bounded, non-blocking poll and upload per
  rendered waypoint, and the globe-quality tests allow a fixed number of
  waypoints (180 or 240) to converge. A starved loader thread therefore leaves
  the streamed frame equal to the unstreamed one. The failure reads
  `assert 7.701475176129298 > 7.701475176129298` in
  `test_streamed_swiss_detail_is_registered_and_reaches_source_resolution`,
  or as unsharpened normals in `test_globe_terrain_normals_are_sunlit_not_crumbled`.
* **Viewer sockets.** These time out at 10 s (a command) or 30 s (the READY
  line).

`tools/quiet_reruns.sh` and `tools/categoria_ab.sh` alternate the candidate and
`base-lto` under identical conditions, one run after the other:

| Step | Candidate `final3` | Base `base-lto` |
| --- | --- | --- |
| ORBIS suite, 5 alternating runs (`runs/quiet-final3/`) | 3 clean passes (runs 3–5, 40 passed each, zero skips). Run 1 failed the streamed-Swiss test. Run 2 was cut off when the driving shell was stopped, and is not counted | 1 clean pass in 5. Runs 1, 3, 4 and 5 each failed one of three globe-quality tests (normals, streamed Swiss, oblique view) |
| categoria viewer GeoTIFF test, all 9 cases, 3 alternating runs (`runs/categoria-ab/`) | 3 of 3 clean (9 passed each, zero skips); the case that timed out in the job (`int64-nodata-linear_light-0.8`, three viewers) passes each time | 0 of 3: each run failed one case, a different one each time (`int64-legacy-1.0`, `uint8-linear_light-0.8`, `uint8-linear_light-1.0`), twice on the 30 s READY line and once on a command |

The candidate does no worse than the base in either step, and every failure
seen belongs to a test that also fails on the base. Phase C touches the globe
and viewer paths in only two ways:

* The environment is passed through `SkyEnvironment::from_ibl`.
* An HDRI sky pipeline is built lazily, only when a scene asks for
  `model="hdri"`.

Neither ORBIS nor the categoria viewer test asks for it. The flakiness is
upstream's, and no test was relaxed.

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
| `f3c031c0` | C06 fix: a cache replay publishes its frame and exact projection; `FrameView` crop and roll for frames and projections | `tests/test_mapscene_frame.py` |
| `a791594e` | C04 follow-up: pinned asymmetric landmark environment at four yaws within a frozen 0.5 px tolerance; sky-disabled and no-environment controls at every yaw | `tests/test_hdri_sky.py`, `tests/fixtures/phase_c/asymmetric_landmarks.hdr` |
| `830962f4` | C06 follow-up: a replay builds its frame before publishing the image, so a failure leaves neither | `tests/test_mapscene_frame.py` |

C06 lands before C04 and C05 because their GPU tests read their masks from
`MapScene.last_frame`. `python/forge3d/map_scene.py` is shared by C03–C06, so
it was split by hunk into cumulative stages from the base. Each stage parses
and has no name defined only by a later stage, and the last stage reproduces
the final file byte for byte.

Only the final tree was built into a wheel and qualified. The intermediate
commits were not built one by one. No Rust source changed after `e5c8bb7e`:
`git diff e5c8bb7e 830962f4 -- src Cargo.toml Cargo.lock` is empty.

## Evidence

Run directory: `D:\forge3d\cache\phase-c-envs\`. It is outside the repository
and is the local archive of every environment and its inputs. Paths are
relative to it.

| Evidence | Path |
| --- | --- |
| Candidate wheel (qualified) | `wheels/final3/forge3d-1.53.1-cp310-abi3-win_amd64.whl` (`wheels/final/`, `wheels/final2/` are superseded builds) |
| Base build (same toolchain) | `wheels/base-lto/forge3d-1.53.1-cp310-abi3-win_amd64.whl`; build log `base-lto-build.log` |
| Public control wheel | `D:\forge3d-studio\.worktrees\forge3d-1.53.1-integration\wheels\forge3d-1.53.1-cp310-abi3-win_amd64.whl` |
| Studio pin wheel (rollback) | `wheels/pin-98040910/forge3d-1.49.0-cp310-abi3-win_amd64.whl`, copied from `D:\forge3d-studio\.worktrees\review-wheels-98040910\` (the Studio control `546a9f2f…`) |
| Environments | `candidate-final3/`, `final3-xarray/`, `base-lto/`, `control-1.53.1/`, `rollback-final3/`, `pin-98040910-env/`; freezes `*.freeze.txt` |
| Installed-artifact reports | `candidate-final3-report.json`, `candidate-final3-report-post.json`, `final3-xarray-report.json`, `base-lto-report.json`, `control-1.53.1-report.json`, `pin-98040910-env-report.json`, `runs/rollback-final3/{1-candidate,3-pin,5-forward}-report.json` |
| Build log | `final3-build.log` |
| Lane environment | `tools/lanes.env` (GPU lanes), `tools/lanes-ci.env` (plus CI's `WGPU_BACKEND=vulkan` and `runs/adapter-probe-vulkan.json`) |
| Qualification chain | `tools/qualify_chain.sh`; results `runs/candidate-final3/` |
| Contract results (candidate) | `runs/candidate-final3/contracts.{log,xml}`, CSV `runs/candidate-final3/evidence/` |
| Contract results (controls) | `runs/ctrl-contracts-1531/`, `runs/ctrl-contracts-base-lto/` (`tools/control_contracts.sh`) |
| Source gates, source-text set | `runs/candidate-final3/{gates,source-text}.{log,xml}`, `runs/candidate-final3/source-text-xarray.xml` |
| Clippy | `runs/clippy-830962f4.{log,commit}` |
| Native unit tests | `cargo-test.log`, `cargo-test-ext.log` |
| Studio suites (clean export) | `studio-8f7531b5/` (export); `runs/studio-clean-final3/`, `runs/studio-clean-pin/` (`tools/studio_clean.sh`) |
| CI GPU job replay | `runs/ci-gpu-final3/`, `runs/ci-gpu-final3-rust/` (`tools/ci_gpu_job.sh`) |
| ORBIS and viewer A/B | `runs/quiet-final3/` (`tools/quiet_reruns.sh`), `runs/categoria-ab/` (`tools/categoria_ab.sh`) |
| Regression set | `regression-set.txt`; base `runs/reg4-base-lto.{log,xml,commit,status-*}`; candidate `runs/reg5-candidate-final3.*` (first 40) and `runs/reg6-candidate-final3/` (`part1.{log,xml}`, `done.txt`, `status-*`); comparison `tools/reg_compare.py`, `runs/reg-compare-candidate-final3.txt`, `runs/reg-compare-final3/` |
| Failure reruns | `runs/failrerun-final3/` (`tools/fail_rerun.sh`), `runs/timing-ab-final3/` (`tools/timing_ab.sh`) |
| Recipe golden review | `runs/rg-ctrl-tmp/`, `runs/rg-cand-tmp/`, `runs/rg-force1-tmp/` (renders), `runs/rg-verify-unpinned.xml` |
| Parity | `runs/p3-control-a/`, `runs/p3-control-b/`, `runs/candidate-final3/parity/` (`digests.json`, `.npy` arrays, `exr-content.jsonl`) |
| Mismatch and rollback | `runs/rollback-final3/` (`tools/rollback_pin.sh`; `summary.txt`, `2-mismatch-import.log`, `3-stale-files.txt`, `3-pin.freeze.txt`) |
