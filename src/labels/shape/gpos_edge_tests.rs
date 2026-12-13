use super::gpos_tests::{
    apply_latin_gpos, coverage, glyphs, gpos, lookup, lookup_with_subtables, mark_fixture,
};
use super::PositioningGlyph;
use crate::labels::shape::TextError;
use ttf_parser::GlyphId;

mod tests {
    use super::*;

    #[test]
    fn rejects_unknown_and_truncated_extension_lookups() {
        let mut buffer = glyphs(&[10]);
        let error =
            apply_latin_gpos(&gpos(vec![lookup(3, vec![0, 1])]), &mut buffer, &[0]).unwrap_err();
        assert!(matches!(
            error,
            TextError::UnsupportedLookup {
                table: "GPOS",
                lookup_type: 3,
                ..
            }
        ));

        let extension = vec![0, 1, 0, 1, 0, 0, 1, 0];
        let error =
            apply_latin_gpos(&gpos(vec![lookup(9, extension)]), &mut buffer, &[0]).unwrap_err();
        assert!(matches!(error, TextError::OutOfBounds { .. }));

        let mut truncated_device = vec![0, 1, 0, 8, 0, 0x10, 0, 14];
        truncated_device.extend_from_slice(&coverage(10));
        truncated_device.extend_from_slice(&[0, 10, 0, 10, 0, 1]);
        let table = gpos(vec![lookup(1, truncated_device)]);
        let error = apply_latin_gpos(&table, &mut buffer, &[0]).unwrap_err();
        assert!(matches!(error, TextError::OutOfBounds { .. }));

        let mut valid = vec![0, 1, 0, 8, 0, 4, 0, 1];
        valid.extend_from_slice(&coverage(10));
        let table = gpos(vec![lookup_with_subtables(1, vec![valid, vec![0, 1]])]);
        let error = apply_latin_gpos(&table, &mut buffer, &[0]).unwrap_err();
        assert!(matches!(
            error,
            TextError::MalformedOpenType("GPOS subtable") | TextError::OutOfBounds { .. }
        ));

        let mut bad_device = vec![0, 1, 0, 8, 0, 0x10, 0x7f, 0xff];
        bad_device.extend_from_slice(&coverage(10));
        let table = gpos(vec![lookup(1, bad_device)]);
        let error = apply_latin_gpos(&table, &mut buffer, &[0]).unwrap_err();
        assert!(matches!(error, TextError::OutOfBounds { .. }));
    }

    #[test]
    fn normalizes_signed_font_units_once_with_half_away_rounding() {
        let mut glyph = PositioningGlyph::new(GlyphId(10), 0);
        glyph.x_advance = 1;
        glyph.x_offset = -1;
        let shaped = glyph.normalize(2, 128).unwrap();
        assert_eq!(shaped.font_index, 2);
        assert_eq!(shaped.x_advance, 1);
        assert_eq!(shaped.x_offset, -1);
        let glyph = PositioningGlyph::new(GlyphId(10), 0);
        assert!(matches!(
            glyph.normalize(0, 0),
            Err(TextError::MalformedOpenType("head unitsPerEm"))
        ));
    }

    #[test]
    fn positioning_overflow_is_a_structured_error() {
        let mut single = vec![0, 1, 0, 8, 0, 4, 0, 1];
        single.extend_from_slice(&coverage(10));
        let mut buffer = glyphs(&[10]);
        buffer[0].x_advance = i32::MAX;
        let error =
            apply_latin_gpos(&gpos(vec![lookup(1, single)]), &mut buffer, &[0]).unwrap_err();
        assert!(matches!(
            error,
            TextError::MalformedOpenType("GPOS positioning overflow")
        ));

        let mut buffer = glyphs(&[30, 10, 20]);
        buffer[0].x_advance = i32::MAX;
        buffer[1].x_advance = 1;
        let error = apply_latin_gpos(&gpos(vec![lookup(4, mark_fixture(4))]), &mut buffer, &[0])
            .unwrap_err();
        assert!(matches!(
            error,
            TextError::MalformedOpenType("GPOS positioning overflow")
        ));
    }
}
