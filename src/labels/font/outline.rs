use lyon_geom::{traits::Transformation, CubicBezierSegment, LineSegment, QuadraticBezierSegment};
use lyon_path::{math, path::Builder, Event, PathEvent};
use ttf_parser::OutlineBuilder;

/// The control points and endpoint introduced by a glyph path command.
pub(crate) fn command_points(event: PathEvent) -> impl Iterator<Item = math::Point> {
    let points = match event {
        Event::Begin { at } | Event::Line { to: at, .. } => [Some(at), None, None],
        Event::Quadratic { ctrl, to, .. } => [Some(ctrl), Some(to), None],
        Event::Cubic {
            ctrl1, ctrl2, to, ..
        } => [Some(ctrl1), Some(ctrl2), Some(to)],
        Event::End { .. } => [None; 3],
    };
    points.into_iter().flatten()
}

pub(crate) struct GlyphTransform {
    pub scale: f32,
    pub offset: math::Point,
}

impl Transformation<f32> for GlyphTransform {
    fn transform_point(&self, p: math::Point) -> math::Point {
        math::point(
            self.offset.x + p.x * self.scale,
            self.offset.y + p.y * self.scale,
        )
    }

    fn transform_vector(&self, v: math::Vector) -> math::Vector {
        v * self.scale
    }
}

/// Emit straight segments in drawing order, including an explicit closing edge.
pub(crate) fn for_each_segment(
    event: PathEvent,
    tolerance: f32,
    mut visit: impl FnMut(&LineSegment<f32>),
) {
    match event {
        Event::Line { from, to }
        | Event::End {
            last: from,
            first: to,
            close: true,
        } => {
            visit(&LineSegment { from, to });
        }
        Event::Quadratic { from, ctrl, to } => {
            QuadraticBezierSegment { from, ctrl, to }.for_each_flattened(tolerance, &mut visit);
        }
        Event::Cubic {
            from,
            ctrl1,
            ctrl2,
            to,
        } => {
            CubicBezierSegment {
                from,
                ctrl1,
                ctrl2,
                to,
            }
            .for_each_flattened(tolerance, &mut visit);
        }
        Event::Begin { .. } | Event::End { close: false, .. } => {}
    }
}

pub(crate) struct PathSink<'a> {
    builder: &'a mut Builder,
    scale: f32,
    offset: glam::Vec2,
}

impl<'a> PathSink<'a> {
    pub(crate) fn new(builder: &'a mut Builder, scale: f32, offset: glam::Vec2) -> Self {
        Self {
            builder,
            scale,
            offset,
        }
    }

    fn point(&self, x: f32, y: f32) -> math::Point {
        math::point(
            self.offset.x + x * self.scale,
            self.offset.y - y * self.scale,
        )
    }
}

impl OutlineBuilder for PathSink<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.builder.begin(self.point(x, y));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.builder.line_to(self.point(x, y));
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.builder
            .quadratic_bezier_to(self.point(x1, y1), self.point(x, y));
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.builder
            .cubic_bezier_to(self.point(x1, y1), self.point(x2, y2), self.point(x, y));
    }

    fn close(&mut self) {
        self.builder.end(true);
    }
}
