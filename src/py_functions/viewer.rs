use super::super::*;
use crate::viewer::{run_viewer, set_initial_commands, set_initial_terrain_config, ViewerConfig};

fn validate_snapshot_size(
    snapshot_width: Option<u32>,
    snapshot_height: Option<u32>,
) -> PyResult<()> {
    match (snapshot_width, snapshot_height) {
        (Some(w), Some(h)) => {
            reject_if!(w == 0 || h == 0 => pyo3::exceptions::PyValueError::new_err(
                "snapshot_width and snapshot_height, if provided, must be positive",
            ));
        }
        (Some(_), None) | (None, Some(_)) => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "snapshot_width and snapshot_height must be provided together",
            ));
        }
        (None, None) => {}
    }
    Ok(())
}

py_signature! { raw
#[pyfunction]
pub(crate) fn open_viewer(
    width: [u32] = [1024],
    height: [u32] = [768],
    title: [String] = ["forge3d Interactive Viewer".to_string()],
    vsync: [bool] = [true],
    fov_deg: [f32] = [45.0],
    znear: [f32] = [0.1],
    zfar: [f32] = [1000.0],
    obj_path: [Option<String>] = [None],
    gltf_path: [Option<String>] = [None],
    snapshot_path: [Option<String>] = [None],
    snapshot_width: [Option<u32>] = [None],
    snapshot_height: [Option<u32>] = [None],
    initial_commands: [Option<Vec<String>>] = [None],
) -> PyResult<()> {
    // Argument validation mirroring the Python wrapper
    if obj_path.is_some() && gltf_path.is_some() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "obj_path and gltf_path are mutually exclusive; provide at most one",
        ));
    }

    validate_snapshot_size(snapshot_width, snapshot_height)?;

    let config = ViewerConfig {
        width,
        height,
        title,
        vsync,
        fov_deg,
        znear,
        zfar,
        snapshot_width,
        snapshot_height,
    };

    let commands = obj_path.map(|path| format!(":obj {path}"))
        .or_else(|| gltf_path.map(|path| format!(":gltf {path}")));
    launch_viewer(config, commands, snapshot_path, initial_commands, false)
}
}

py_signature! { raw
/// Open an interactive terrain viewer with a preconfigured RendererConfig.
///
/// This mirrors `open_viewer` but takes a `RendererConfig` describing the terrain
/// scene (DEM, HDR/IBL, colormap, material controls, etc.). The viewer setup
/// (window size, FOV, znear/zfar, snapshot options, initial commands) is identical
/// to `open_viewer` so the Python wrapper can share validation logic.
#[pyfunction]
pub(crate) fn open_terrain_viewer(
    cfg: [PyObject],
    width: [u32] = [1024],
    height: [u32] = [768],
    title: [String] = ["forge3d Terrain Interactive Viewer".to_string()],
    vsync: [bool] = [true],
    fov_deg: [f32] = [45.0],
    znear: [f32] = [0.1],
    zfar: [f32] = [1000.0],
    snapshot_path: [Option<String>] = [None],
    snapshot_width: [Option<u32>] = [None],
    snapshot_height: [Option<u32>] = [None],
    initial_commands: [Option<Vec<String>>] = [None],
) -> PyResult<()> {
    // cfg is currently unused on the Rust side; keep it to preserve the Python API shape.
    let _ = cfg;

    // Argument validation mirrors open_viewer
    validate_snapshot_size(snapshot_width, snapshot_height)?;

    let config = ViewerConfig {
        width,
        height,
        title,
        vsync,
        fov_deg,
        znear,
        zfar,
        snapshot_width,
        snapshot_height,
    };

    launch_viewer(config, None, snapshot_path, initial_commands, true)
}
}

fn launch_viewer(
    config: ViewerConfig,
    load_command: Option<String>,
    snapshot_path: Option<String>,
    initial_commands: Option<Vec<String>>,
    terrain: bool,
) -> PyResult<()> {
    // Use the viewer's command parser. Load and snapshot first, then append
    // custom commands in the same order as if the user typed them on stdin.
    let commands: Vec<String> = load_command
        .into_iter()
        .chain(snapshot_path.map(|path| format!(":snapshot {path}")))
        .chain(initial_commands.into_iter().flatten())
        .collect();
    apply_if!(!commands.is_empty() => set_initial_commands(commands));

    let context = if terrain {
        // The viewer attaches this scene when run_viewer constructs it.
        set_initial_terrain_config(RendererConfig::default());
        "Terrain viewer"
    } else {
        "Viewer"
    };
    run_viewer(config).map_err(|error| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("{context} error: {error}"))
    })
}

#[pyfunction]
#[pyo3(signature = (args=None))]
pub(crate) fn run_interactive_viewer_cli(
    py: Python<'_>,
    args: Option<Vec<String>>,
) -> PyResult<()> {
    use crate::cli::interactive_viewer::run_interactive_viewer_cli_with_args;

    let argv = args.unwrap_or_default();
    py.allow_threads(move || run_interactive_viewer_cli_with_args(argv).map_err(|e| e.to_string()))
        .map_err(crate::core::error::runtime_context("interactive_viewer error"))
}
