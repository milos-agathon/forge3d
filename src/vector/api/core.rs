use crate::core::error::{RenderError, RenderResult};
use glam::Vec2;

/// Vector primitive ID returned from API calls
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VectorId(pub u32);

/// Supported CRS (Coordinate Reference Systems)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrsType {
    /// Planar coordinates (required - no geographic projections yet)
    Planar,
    /// Web Mercator (EPSG:3857) - common for web maps
    WebMercator,
}

settings_with_defaults! {
    /// Vector feature styles
    #[derive(Debug, Clone)]
    pub struct VectorStyle {
        // Blue fill
        pub fill_color: [f32; 4] = [0.2, 0.4, 0.8, 1.0],   // RGBA fill color
        // Black stroke
        pub stroke_color: [f32; 4] = [0.0, 0.0, 0.0, 1.0], // RGBA stroke color
        pub stroke_width: f32 = 1.0,      // Stroke width in world units
        pub point_size: f32 = 4.0,        // Point size in pixels
    }
}

/// Polygon definition with optional holes
#[derive(Debug, Clone)]
pub struct PolygonDef {
    pub exterior: Vec<Vec2>,   // Exterior ring (CCW)
    pub holes: Vec<Vec<Vec2>>, // Interior rings (CW)
    pub style: VectorStyle,
}

/// Polyline definition
#[derive(Debug, Clone)]
pub struct PolylineDef {
    pub path: Vec<Vec2>, // Line path coordinates
    pub style: VectorStyle,
}

/// Point definition
#[derive(Debug, Clone)]
pub struct PointDef {
    pub position: Vec2, // Point position
    pub style: VectorStyle,
}

/// Graph definition with nodes and edges
#[derive(Debug, Clone)]
pub struct GraphDef {
    pub nodes: Vec<Vec2>,       // Node positions
    pub edges: Vec<(u32, u32)>, // Edge pairs (from_node, to_node)
    pub node_style: VectorStyle,
    pub edge_style: VectorStyle,
}

/// Vector API implementation
pub struct VectorApi {
    next_id: u32,
    polygons: Vec<(VectorId, PolygonDef)>,
    polylines: Vec<(VectorId, PolylineDef)>,
    points: Vec<(VectorId, PointDef)>,
    graphs: Vec<(VectorId, GraphDef)>,
}

fn require_planar(crs: CrsType, message: &str) -> Result<(), RenderError> {
    reject_if!(crs != CrsType::Planar => RenderError::Upload(message.to_owned()));
    Ok(())
}

fn append<T>(
    next_id: &mut u32,
    destination: &mut Vec<(VectorId, T)>,
    geometry: T,
    validate: impl FnOnce(&T) -> Result<(), RenderError>,
) -> Result<VectorId, RenderError> {
    validate(&geometry)?;
    let id = VectorId(*next_id);
    *next_id += 1;
    destination.push((id, geometry));
    Ok(id)
}

fn append_all<T>(
    next_id: &mut u32,
    destination: &mut Vec<(VectorId, T)>,
    geometries: Vec<T>,
    validate: impl Fn(&T) -> Result<(), RenderError>,
) -> Result<Vec<VectorId>, RenderError> {
    // Validate and commit each primitive in order, even when a later one is rejected.
    let mut ids = Vec::new();
    push_each!(ids, for geometry in geometries => append(next_id, destination, geometry, &validate)?);
    Ok(ids)
}

fn validate_positions(vertices: &[Vec2], label: impl Fn(usize) -> String) -> RenderResult<()> {
    reject_if!(for (i, &Vec2 { x, y }) in vertices.iter().enumerate();
        !x.is_finite() || !y.is_finite() =>
            RenderError::Upload(format!("{} has non-finite coordinates: ({x}, {y})", label(i),)));
    Ok(())
}

impl VectorApi {
    pub fn new() -> Self {
        record_fields! { Self;
            (fields
                next_id: 1,
            )
            (value Vec::new(); polygons, polylines, points, graphs)
        }
    }

    /// H1: Add polygons with CRS validation
    pub fn add_polygons(
        &mut self,
        polygons: Vec<PolygonDef>,
        crs: CrsType,
    ) -> Result<Vec<VectorId>, RenderError> {
        // Validate CRS (planar-only).
        require_planar(
            crs,
            "Only planar CRS supported; geographic projections not implemented",
        )?;
        append_all(
            &mut self.next_id,
            &mut self.polygons,
            polygons,
            Self::validate_polygon,
        )
    }

    /// H1: Add polylines with validation
    pub fn add_lines(
        &mut self,
        lines: Vec<PolylineDef>,
        crs: CrsType,
    ) -> Result<Vec<VectorId>, RenderError> {
        require_planar(crs, "Only planar CRS supported")?;
        append_all(
            &mut self.next_id,
            &mut self.polylines,
            lines,
            Self::validate_polyline,
        )
    }

    /// H1: Add points
    pub fn add_points(
        &mut self,
        points: Vec<PointDef>,
        crs: CrsType,
    ) -> Result<Vec<VectorId>, RenderError> {
        require_planar(crs, "Only planar CRS supported")?;
        append_all(
            &mut self.next_id,
            &mut self.points,
            points,
            Self::validate_point,
        )
    }

    /// H1: Add graph (nodes + edges)  
    pub fn add_graph(&mut self, graph: GraphDef, crs: CrsType) -> Result<VectorId, RenderError> {
        require_planar(crs, "Only planar CRS supported")?;
        // Validate graph structure during insertion.
        append(
            &mut self.next_id,
            &mut self.graphs,
            graph,
            Self::validate_graph,
        )
    }

    /// Get current primitive counts for metrics
    pub fn get_counts(&self) -> (usize, usize, usize, usize) {
        (
            self.polygons.len(),
            self.polylines.len(),
            self.points.len(),
            self.graphs.len(),
        )
    }

    /// Clear all primitives
    pub fn clear(&mut self) {
        self.polygons.clear();
        self.polylines.clear();
        self.points.clear();
        self.graphs.clear();
    }

    // Validation helpers

    fn validate_polygon(polygon: &PolygonDef) -> Result<(), RenderError> {
        reject_if!(polygon.exterior.len() < 3 =>
            RenderError::upload("Polygon exterior must have at least 3 vertices"));

        // Check for finite coordinates
        validate_positions(&polygon.exterior, |i| {
            format!("Polygon exterior vertex {i}")
        })?;

        // Validate holes
        for (hole_idx, hole) in polygon.holes.iter().enumerate() {
            reject_if!(hole.len() < 3 =>
                RenderError::Upload(format!("Polygon hole {} must have at least 3 vertices", hole_idx)));

            validate_positions(hole, |i| format!("Polygon hole {hole_idx} vertex {i}"))?;
        }

        Ok(())
    }

    fn validate_polyline(line: &PolylineDef) -> Result<(), RenderError> {
        reject_if!(line.path.len() < 2 =>
            RenderError::upload("Polyline must have at least 2 vertices"));

        validate_positions(&line.path, |i| format!("Polyline vertex {i}"))
    }

    fn validate_point(point: &PointDef) -> Result<(), RenderError> {
        reject_if!(!point.position.x.is_finite() || !point.position.y.is_finite() =>
            RenderError::Upload(format!(
                "Point has non-finite coordinates: ({}, {})",
                point.position.x, point.position.y
            )));

        reject_if!(point.style.point_size <= 0.0 || !point.style.point_size.is_finite() =>
            RenderError::Upload(format!(
                "Point size must be positive and finite, got {}",
                point.style.point_size
            )));

        Ok(())
    }

    fn validate_graph(graph: &GraphDef) -> Result<(), RenderError> {
        reject_if!(graph.nodes.is_empty() =>
            RenderError::upload("Graph must have at least one node"));

        // Validate node positions
        validate_positions(&graph.nodes, |i| format!("Graph node {i}"))?;

        // Validate edge indices
        let node_count = graph.nodes.len() as u32;
        for (i, &(from, to)) in graph.edges.iter().enumerate() {
            reject_if! {
                via RenderError::Upload;
                from >= node_count =>
                    format!("Edge {} from_node {} exceeds node count {}", i, from, node_count),
                to >= node_count =>
                    format!("Edge {} to_node {} exceeds node count {}", i, to, node_count),
            }
        }

        Ok(())
    }
}
