use super::super::{gsub::Glyph, ShapedGlyph, TextError};
use crate::labels::font::to_q26_6;
use ttf_parser::GlyphId;

crate::core::record_with_constructor! {
    #[derive(Clone, Debug, Eq, PartialEq)]
    pub struct PositioningGlyph {
        pub id: GlyphId,
        pub cluster: u32,
    }
    => defaults {
        pub x_advance: i32 = 0,
        pub y_advance: i32 = 0,
        pub x_offset: i32 = 0,
        pub y_offset: i32 = 0,
        pub attached_to: Option<usize> = None,
        pub component_clusters: Vec<u32> = vec![cluster],
        pub ligature_component: Option<u16> = None,
    }
    pub fn new(fields);
}

impl PositioningGlyph {
    pub fn normalize(self, font_index: usize, units_per_em: u16) -> Result<ShapedGlyph, TextError> {
        reject_if!(units_per_em == 0 => TextError::MalformedOpenType("head unitsPerEm"));
        Ok(ShapedGlyph {
            glyph_id: self.id.0,
            font_index,
            cluster: self.cluster,
            x_advance: to_q26_6(self.x_advance, units_per_em),
            y_advance: to_q26_6(self.y_advance, units_per_em),
            x_offset: to_q26_6(self.x_offset, units_per_em),
            y_offset: to_q26_6(self.y_offset, units_per_em),
            attached_to: self.attached_to,
        })
    }
}

impl From<&Glyph> for PositioningGlyph {
    fn from(glyph: &Glyph) -> Self {
        let mut positioned = Self::new(glyph.id, glyph.cluster);
        positioned
            .component_clusters
            .clone_from(&glyph.component_clusters);
        positioned
    }
}
