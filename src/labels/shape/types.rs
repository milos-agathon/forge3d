use crate::labels::font::{FaceDescriptor, FontCollection};
use std::{ops::Range, sync::Arc};
use ttf_parser::Tag;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Direction {
    LeftToRight,
    RightToLeft,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShapedGlyph {
    pub glyph_id: u16,
    pub font_index: usize,
    pub cluster: u32,
    pub x_advance: i32,
    pub y_advance: i32,
    pub x_offset: i32,
    pub y_offset: i32,
    pub attached_to: Option<usize>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShapedRun {
    pub text_range: Range<usize>,
    pub glyphs: Vec<ShapedGlyph>,
    pub bidi_levels: Vec<u8>,
    pub direction: Direction,
    pub script: Tag,
    pub language: Option<Tag>,
}

#[derive(Clone)]
pub struct ShapedText {
    pub text: String,
    pub runs: Vec<ShapedRun>,
    pub levels: Vec<u8>,
    pub legal_breaks: Vec<usize>,
    pub fonts: Arc<FontCollection>,
    pub face_descriptors: Vec<FaceDescriptor>,
    pub size: f32,
}

#[derive(thiserror::Error, Clone, Debug, Eq, PartialEq)]
pub enum TextError {
    #[error("OpenType read out of bounds at {offset} for {length} bytes")]
    OutOfBounds {
        offset: usize,
        length: usize,
    },
    #[error("malformed OpenType {0}")]
    MalformedOpenType(&'static str),
    #[error("unsupported {table} lookup type {lookup_type} for script {script}")]
    UnsupportedLookup {
        table: &'static str,
        lookup_type: u16,
        script: Tag,
    },
    #[error("text size must be finite and positive")]
    InvalidSize,
    #[error("{0}")]
    Font(crate::labels::font::TextError),
    #[error("{0}")]
    Bidi(String),
    #[error("unsupported script {0}")]
    UnsupportedScript(String),
}

#[cfg(test)]
mod tests {
    use super::{Direction, ShapedRun};
    use ttf_parser::Tag;

    #[test]
    fn shaped_run_preserves_distinct_resolved_levels() {
        let run = ShapedRun {
            text_range: 0..2,
            glyphs: Vec::new(),
            bidi_levels: vec![0, 2],
            direction: Direction::LeftToRight,
            script: Tag::from_bytes(b"latn"),
            language: None,
        };
        assert_eq!(run.bidi_levels, vec![0, 2]);
    }
}
