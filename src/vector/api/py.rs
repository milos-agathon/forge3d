use std::sync::Mutex;

use crate::core::error::{RenderError, OrError as _};
use glam::Vec2;
use numpy::{ndarray::ArrayView2, Element, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;

use super::core::{CrsType, GraphDef, PointDef, PolygonDef, PolylineDef, VectorApi, VectorStyle};

fn pair_array<'a, T: Element>(
    data: &'a PyReadonlyArray2<'_, T>,
    name: &str,
    dimension: char,
) -> Result<ArrayView2<'a, T>, String> {
    reject_if!(!data.is_contiguous() =>
        format!("{name} array must be C-contiguous (row-major); use np.ascontiguousarray()"));
    let rows = data.as_array();
    let (height, width) = rows.dim();
    reject_if!(
        width != 2 => format!("{name} must have shape ({dimension}, 2); got shape ({height}, {width})")
    );
    Ok(rows)
}

fn checked_vector_rows<V>(
    row_count: usize,
    name: &str,
    coordinates: impl Fn(usize) -> (f32, f32),
    vertex: impl Fn(Vec2) -> V,
) -> Result<Vec<V>, String> {
    let mut vertices = Vec::with_capacity(row_count);
    for i in 0..row_count {
        let (x, y) = coordinates(i);
        reject_if!(!x.is_finite() || !y.is_finite() =>
            format!("{name} {i} has non-finite coordinates: ({x}, {y})"));
        vertices.push(vertex(Vec2::new(x, y)));
    }
    Ok(vertices)
}

/// NOTE: Numpy inputs must be 2D arrays shaped (N, 2). Parameters are accepted as
/// `PyReadonlyArray2<'py, T>` (owned pyo3 handles). Do not use `&PyReadonlyArray2<T>`
/// in #[pyfunction] signatures because pyo3 cannot extract references from Python call sites.
pub fn parse_polygon_from_numpy<'py>(
    exterior: PyReadonlyArray2<'py, f64>,
) -> Result<Vec<Vec2>, RenderError> {
    let exterior_arr =
        pair_array(&exterior, "Polygon exterior", 'N').map_err(RenderError::Upload)?;
    let vertices = checked_vector_rows(
        exterior_arr.nrows(),
        "Polygon vertex",
        |i| {
            let x = exterior_arr[[i, 0]] as f32;
            let y = exterior_arr[[i, 1]] as f32;
            (x, y)
        },
        std::convert::identity,
    )
    .map_err(RenderError::Upload)?;
    Ok(vertices)
}

static GLOBAL_VECTOR_API: Mutex<Option<VectorApi>> = Mutex::new(None);

fn with_global_api<F, T>(f: F) -> PyResult<T>
where
    F: FnOnce(&mut VectorApi) -> Result<T, RenderError>,
{
    let mut api_guard = GLOBAL_VECTOR_API.lock()
        .or_runtime_error("Failed to acquire vector API lock")?;

    apply_if!(api_guard.is_none() => *api_guard = Some(VectorApi::new()));

    let api = api_guard
        .as_mut()
        .expect("vector API must exist after initialization");
    f(api).map_err(|e| e.to_py_err())
}

#[pyfunction]
#[pyo3(
    text_signature = "(exterior_coords, holes=None, fill_color=None, stroke_color=None, stroke_width=1.0)"
)]
pub fn add_polygons_py<'py>(
    _py: Python<'py>,
    exterior_coords: PyReadonlyArray2<'py, f64>,
    holes: Option<Vec<PyReadonlyArray2<'py, f64>>>,
    fill_color: Option<[f32; 4]>,
    stroke_color: Option<[f32; 4]>,
    stroke_width: Option<f32>,
) -> PyResult<Vec<u32>> {
    let exterior = parse_polygon_from_numpy(exterior_coords).map_err(|e| e.to_py_err())?;

    let mut hole_rings = Vec::new();
    if let Some(hole_arrays) = holes {
        for hole_array in hole_arrays {
            let hole_vertices = parse_polygon_from_numpy(hole_array).map_err(|e| e.to_py_err())?;
            hole_rings.push(hole_vertices);
        }
    }

    let polygon = PolygonDef {
        exterior,
        holes: hole_rings,
        style: VectorStyle {
            fill_color: fill_color.unwrap_or([0.2, 0.4, 0.8, 1.0]),
            stroke_color: stroke_color.unwrap_or([0.0, 0.0, 0.0, 1.0]),
            stroke_width: stroke_width.unwrap_or(1.0),
            point_size: 4.0,
        },
    };

    with_global_api(|api| {
        api.add_polygons(vec![polygon], CrsType::Planar)
            .map(|ids| ids.into_iter().map(|id| id.0).collect())
    })
}

#[pyfunction]
#[pyo3(text_signature = "(path_coords, stroke_color=None, stroke_width=1.0)")]
pub fn add_lines_py<'py>(
    _py: Python<'py>,
    path_coords: PyReadonlyArray2<'py, f64>,
    stroke_color: Option<[f32; 4]>,
    stroke_width: Option<f32>,
) -> PyResult<Vec<u32>> {
    let path_arr =
        pair_array(&path_coords, "Path", 'N').map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let path = checked_vector_rows(
        path_arr.nrows(),
        "Path vertex",
        |i| {
            let x = path_arr[[i, 0]] as f32;
            let y = path_arr[[i, 1]] as f32;
            (x, y)
        },
        std::convert::identity,
    )
    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    let polyline = PolylineDef {
        path,
        style: VectorStyle {
            fill_color: [0.0, 0.0, 0.0, 0.0],
            stroke_color: stroke_color.unwrap_or([0.0, 0.0, 0.0, 1.0]),
            stroke_width: stroke_width.unwrap_or(1.0),
            point_size: 4.0,
        },
    };

    with_global_api(|api| {
        api.add_lines(vec![polyline], CrsType::Planar)
            .map(|ids| ids.into_iter().map(|id| id.0).collect())
    })
}

#[pyfunction]
#[pyo3(text_signature = "(positions, fill_color=None, point_size=4.0)")]
pub fn add_points_py<'py>(
    _py: Python<'py>,
    positions: PyReadonlyArray2<'py, f64>,
    fill_color: Option<[f32; 4]>,
    point_size: Option<f32>,
) -> PyResult<Vec<u32>> {
    let pos_arr = pair_array(&positions, "Positions", 'N')
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let points = checked_vector_rows(
        pos_arr.nrows(),
        "Position",
        |i| {
            let x = pos_arr[[i, 0]] as f32;
            let y = pos_arr[[i, 1]] as f32;
            (x, y)
        },
        |position| PointDef {
            position,
            style: VectorStyle {
                fill_color: fill_color.unwrap_or([1.0, 0.0, 0.0, 1.0]),
                stroke_color: [0.0, 0.0, 0.0, 1.0],
                stroke_width: 1.0,
                point_size: point_size.unwrap_or(4.0),
            },
        },
    )
    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

    with_global_api(|api| {
        api.add_points(points, CrsType::Planar)
            .map(|ids| ids.into_iter().map(|id| id.0).collect())
    })
}

#[pyfunction]
#[pyo3(
    text_signature = "(nodes, edges, node_fill_color=None, node_size=4.0, edge_stroke_color=None, edge_width=1.0)"
)]
pub fn add_graph_py<'py>(
    _py: Python<'py>,
    nodes: PyReadonlyArray2<'py, f64>,
    edges: PyReadonlyArray2<'py, u32>,
    node_fill_color: Option<[f32; 4]>,
    node_size: Option<f32>,
    edge_stroke_color: Option<[f32; 4]>,
    edge_width: Option<f32>,
) -> PyResult<u32> {
    let nodes_arr =
        pair_array(&nodes, "Nodes", 'N').map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let node_positions = checked_vector_rows(
        nodes_arr.nrows(),
        "Node",
        |i| {
            let x = nodes_arr[[i, 0]] as f32;
            let y = nodes_arr[[i, 1]] as f32;
            (x, y)
        },
        std::convert::identity,
    )
    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let edges_arr =
        pair_array(&edges, "Edges", 'M').map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let mut edge_pairs = Vec::with_capacity(edges_arr.shape()[0]);
    push_each!(edge_pairs, for i in 0..edges_arr.shape()[0] => (edges_arr[[i, 0]], edges_arr[[i, 1]]));

    let graph = GraphDef {
        nodes: node_positions,
        edges: edge_pairs,
        node_style: VectorStyle {
            fill_color: node_fill_color.unwrap_or([1.0, 0.0, 0.0, 1.0]),
            stroke_color: [0.0, 0.0, 0.0, 1.0],
            stroke_width: 1.0,
            point_size: node_size.unwrap_or(4.0),
        },
        edge_style: VectorStyle {
            fill_color: [0.0, 0.0, 0.0, 0.0],
            stroke_color: edge_stroke_color.unwrap_or([0.0, 0.0, 0.0, 1.0]),
            stroke_width: edge_width.unwrap_or(1.0),
            point_size: 4.0,
        },
    };

    with_global_api(|api| api.add_graph(graph, CrsType::Planar).map(|id| id.0))
}

#[pyfunction]
#[pyo3(text_signature = "()")]
pub fn clear_vectors_py() -> PyResult<()> {
    with_global_api(|api| {
        api.clear();
        Ok(())
    })
}

#[pyfunction]
#[pyo3(text_signature = "()")]
pub fn get_vector_counts_py() -> PyResult<(usize, usize, usize, usize)> {
    with_global_api(|api| Ok(api.get_counts()))
}
