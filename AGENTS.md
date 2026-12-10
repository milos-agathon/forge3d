# forge3d: notes for coding agents

forge3d is a Rust + wgpu renderer for maps and terrain, driven from Python (PyO3, maturin).
People use it to make map films and posters. A change is worth making when it makes those
faster to produce, better looking, or more correct.

- Build and test: [CONTRIBUTING.md](CONTRIBUTING.md).
- Rust and CI conventions: `.claude/rules/`.

## Rules that each cost real time when broken

- The Python package and its `_forge3d` extension must come from the same build. forge3d
  refuses a mismatched pair (`NativeExtensionMismatch`); rebuild with `maturin develop` after
  switching branches.
- Never set `FORGE3D_UPDATE_RECIPE_GOLDENS=1` outside `certificate-refresh.yml`: it re-signs
  certificates with the dev key. Re-render a golden on the CI lane that owns it.
- A test that compares a function with a stored copy of its own output proves nothing. Test
  against an independent implementation or a published value, and make sure the test fails
  when the code it covers is deleted.
- Read the Rust signature before wiring a Python call. Every `#[pyclass]` must be registered
  in `src/lib.rs`, or Python cannot see it.
- Full acceptance runs on one shared physical GPU. "Parent device is lost" and out-of-memory
  failures there are usually contention: rerun when the GPU is idle before bisecting.

The incident notes that used to live in this file are in its git history
(`git log -p -- AGENTS.md`).
