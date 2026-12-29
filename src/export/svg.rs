//! SVG generation for vector geometry.
//!
//! Generates SVG documents from polygon and polyline definitions,
//! suitable for print-grade vector export.

use crate::vector::api::{PolygonDef, PolylineDef, VectorStyle};

use super::projection::{project_2d_to_screen, Bounds2D};

settings_with_defaults! {
    /// Configuration options for SVG export.
    #[derive(Debug, Clone)]
    pub struct SvgExportConfig {
        /// Decimal precision for coordinate values (default: 2).
        pub precision: u8 = 2,
        /// Optional background color (RGBA).
        pub background: Option<[f32; 4]> = None,
        /// Whether to include XML declaration (default: true).
        pub xml_declaration: bool = true,
        /// Whether to include a viewBox attribute (default: true).
        pub include_viewbox: bool = true,
        /// Stroke line cap style (default: "round").
        pub stroke_linecap: String = "round".to_string(),
        /// Stroke line join style (default: "round").
        pub stroke_linejoin: String = "round".to_string(),
    }
}

impl SvgExportConfig {
    /// Create config with custom precision.
    pub fn with_precision(mut self, precision: u8) -> Self {
        self.precision = precision;
        self
    }

    /// Set background color.
    pub fn with_background(mut self, r: f32, g: f32, b: f32, a: f32) -> Self {
        self.background = Some([r, g, b, a]);
        self
    }

    /// Disable XML declaration for embedding in HTML.
    pub fn without_xml_declaration(mut self) -> Self {
        self.xml_declaration = false;
        self
    }
}

fn rgb_bytes([r, g, b, _]: [f32; 4]) -> [u8; 3] {
    [r, g, b].map(|channel| (channel.clamp(0.0, 1.0) * 255.0) as u8)
}

/// Convert RGBA color (0..1) to CSS hex color string (#RRGGBB).
fn color_to_hex(c: [f32; 4]) -> String {
    let [r, g, b] = rgb_bytes(c);
    format!("#{r:02x}{g:02x}{b:02x}")
}

/// Convert RGBA color (0..1) to CSS rgba(), using hex for fully opaque colors.
pub(super) fn color_to_rgba(c: [f32; 4]) -> String {
    let a = c[3].clamp(0.0, 1.0);
    if (a - 1.0).abs() < 0.001 {
        color_to_hex(c)
    } else {
        let [r, g, b] = rgb_bytes(c);
        format!("rgba({r},{g},{b},{a:.2})")
    }
}

/// Format a coordinate with specified precision.
pub(super) fn format_coord(value: f32, precision: u8) -> String {
    format!("{:.prec$}", value, prec = precision as usize)
}

/// Generate style attributes for a vector element.
fn style_attributes(style: &VectorStyle, config: &SvgExportConfig, is_polygon: bool) -> String {
    let mut attrs = Vec::new();

    if is_polygon {
        // Fill for polygons
        apply_if!(style.fill_color[3] > 0.001 =>
            attrs.push(format!("fill=\"{}\"", color_to_rgba(style.fill_color)));
            otherwise attrs.push("fill=\"none\"".to_string()));
    } else {
        // No fill for polylines
        attrs.push("fill=\"none\"".to_string());
    }

    // Stroke
    if style.stroke_width > 0.0 && style.stroke_color[3] > 0.001 {
        attrs.push(format!("stroke=\"{}\"", color_to_rgba(style.stroke_color)));
        attrs.push(format!(
            "stroke-width=\"{}\"",
            format_coord(style.stroke_width, config.precision)
        ));
        attrs.push(format!("stroke-linecap=\"{}\"", config.stroke_linecap));
        attrs.push(format!("stroke-linejoin=\"{}\"", config.stroke_linejoin));
    } else if !is_polygon {
        // Polylines need a default stroke
        attrs.push("stroke=\"#000000\"".to_string());
        attrs.push("stroke-width=\"1\"".to_string());
    }

    attrs.join(" ")
}

fn begin_vector_svg(
    polygon_count: usize,
    polyline_count: usize,
    width: u32,
    height: u32,
    config: &SvgExportConfig,
) -> String {
    let mut svg = String::with_capacity(1024 * polygon_count + 256 * polyline_count + 512);

    // XML declaration
    apply_if!(config.xml_declaration => svg.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"));

    // SVG root element
    svg.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\"{}>\n",
        if config.include_viewbox {
            format!(" viewBox=\"0 0 {} {}\"", width, height)
        } else {
            format!(" width=\"{}\" height=\"{}\"", width, height)
        }
    ));

    // Background rectangle
    apply_if!(let Some(bg) = config.background =>
        svg.push_str(&format!(
            "  <rect x=\"0\" y=\"0\" width=\"{}\" height=\"{}\" fill=\"{}\"/>\n",
            width,
            height,
            color_to_rgba(bg)
        )));

    svg
}

fn point_pair(x: f32, y: f32, precision: u8) -> String {
    format!(
        "{},{}",
        format_coord(x, precision),
        format_coord(y, precision)
    )
}

fn push_points_element(
    svg: &mut String,
    vertices: impl Iterator<Item = (f32, f32)>,
    style: &VectorStyle,
    config: &SvgExportConfig,
    is_polygon: bool,
) {
    let element = if is_polygon { "polygon" } else { "polyline" };
    let points = crate::util::map_vec(vertices, |(x, y)| point_pair(x, y, config.precision))
        .join(" ");
    let attributes = style_attributes(style, config, is_polygon);
    svg.push_str(&format!(
        "  <{element} points=\"{points}\" {attributes}/>\n"
    ));
}

/// Write one input ring as a move, consecutive lines, and a close.
fn push_closed_ring(
    path: &mut String,
    vertices: impl Iterator<Item = (f32, f32)>,
    precision: u8,
    follows_another_ring: bool,
) {
    let move_to = if follows_another_ring { " M" } else { "M" };
    for (index, (x, y)) in vertices.enumerate() {
        path.push_str(if index == 0 { move_to } else { " L" });
        path.push_str(&point_pair(x, y, precision));
    }
    path.push_str(" Z");
}

/// Generate SVG from vector geometry.
///
/// # Arguments
/// * `polygons` - Polygon definitions with exterior rings and optional holes
/// * `polylines` - Polyline definitions with path coordinates
/// * `bounds` - Bounding box for coordinate mapping
/// * `width` - Output SVG width in pixels
/// * `height` - Output SVG height in pixels
/// * `config` - Export configuration options
///
/// # Returns
/// Complete SVG document as a string.
///
/// # Example
/// ```ignore
/// let svg = vectors_to_svg(
///     &polygons,
///     &polylines,
///     &bounds,
///     800,
///     600,
///     &SvgExportConfig::default()
/// );
/// std::fs::write("output.svg", svg)?;
/// ```
pub fn vectors_to_svg(
    polygons: &[PolygonDef],
    polylines: &[PolylineDef],
    bounds: &Bounds2D,
    width: u32,
    height: u32,
    config: &SvgExportConfig,
) -> String {
    let viewport = (width, height);
    let project = |point| project_2d_to_screen(point, bounds, viewport);
    let mut svg = begin_vector_svg(polygons.len(), polylines.len(), width, height, config);

    for polygon in polygons {
        let exterior = polygon.exterior.iter().copied().map(project);
        if polygon.holes.is_empty() {
            push_points_element(&mut svg, exterior, &polygon.style, config, true);
        } else {
            // Retain input ring order and use the evenodd rule to identify holes.
            let mut path = String::new();
            push_closed_ring(&mut path, exterior, config.precision, false);
            for hole in &polygon.holes {
                let vertices = hole.iter().copied().map(project);
                push_closed_ring(&mut path, vertices, config.precision, true);
            }
            svg.push_str(&format!(
                "  <path d=\"{}\" fill-rule=\"evenodd\" {}/>\n",
                path,
                style_attributes(&polygon.style, config, true)
            ));
        }
    }

    for polyline in polylines {
        let vertices = polyline.path.iter().copied().map(project);
        push_points_element(&mut svg, vertices, &polyline.style, config, false);
    }

    svg.push_str("</svg>");
    svg
}

/// Generate SVG from pre-projected screen coordinates.
///
/// Use this when you have already projected 3D coordinates to screen space.
pub fn vectors_to_svg_screen_coords(
    polygons: &[(Vec<(f32, f32)>, VectorStyle)],
    polylines: &[(Vec<(f32, f32)>, VectorStyle)],
    width: u32,
    height: u32,
    config: &SvgExportConfig,
) -> String {
    let mut svg = begin_vector_svg(polygons.len(), polylines.len(), width, height, config);
    for (is_polygon, features) in [(true, polygons), (false, polylines)] {
        for (vertices, style) in features {
            push_points_element(
                &mut svg,
                vertices.iter().copied(),
                style,
                config,
                is_polygon,
            );
        }
    }
    svg.push_str("</svg>");
    svg
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;

    #[test]
    fn test_color_to_hex() {
        assert_eq!(color_to_hex([1.0, 0.0, 0.0, 1.0]), "#ff0000");
        assert_eq!(color_to_hex([0.0, 1.0, 0.0, 1.0]), "#00ff00");
        assert_eq!(color_to_hex([0.0, 0.0, 1.0, 1.0]), "#0000ff");
        assert_eq!(color_to_hex([0.5, 0.5, 0.5, 1.0]), "#7f7f7f");
    }

    #[test]
    fn test_color_to_rgba() {
        assert_eq!(color_to_rgba([1.0, 0.0, 0.0, 1.0]), "#ff0000");
        assert_eq!(color_to_rgba([1.0, 0.0, 0.0, 0.5]), "rgba(255,0,0,0.50)");
    }

    #[test]
    fn test_empty_svg() {
        let svg = vectors_to_svg(
            &[],
            &[],
            &Bounds2D::default(),
            100,
            100,
            &SvgExportConfig::default(),
        );
        assert!(svg.contains("viewBox=\"0 0 100 100\""));
        assert!(!svg.contains("<polygon"));
        assert!(!svg.contains("<polyline"));
    }

    #[test]
    fn test_polygon_with_holes() {
        let polygon = PolygonDef {
            exterior: vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(100.0, 0.0),
                Vec2::new(100.0, 100.0),
                Vec2::new(0.0, 100.0),
            ],
            holes: vec![vec![
                Vec2::new(25.0, 25.0),
                Vec2::new(75.0, 25.0),
                Vec2::new(75.0, 75.0),
                Vec2::new(25.0, 75.0),
            ]],
            style: VectorStyle::default(),
        };

        let bounds = Bounds2D::from_extents(0.0, 0.0, 100.0, 100.0);
        let svg = vectors_to_svg(
            &[polygon],
            &[],
            &bounds,
            100,
            100,
            &SvgExportConfig::default(),
        );

        assert!(svg.contains("<path"));
        assert!(svg.contains("fill-rule=\"evenodd\""));
        assert!(svg.contains(" M")); // Hole starts with M
    }
}
