use super::TextError;
use ttf_parser::GlyphId;

#[derive(Clone, Copy)]
pub struct Reader<'a> {
    data: &'a [u8],
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data }
    }

    pub fn slice_at(&self, offset: usize, length: usize) -> Result<&'a [u8], TextError> {
        let end = offset
            .checked_add(length)
            .ok_or(TextError::OutOfBounds { offset, length })?;
        self.data
            .get(offset..end)
            .ok_or(TextError::OutOfBounds { offset, length })
    }

    fn bytes<const N: usize>(&self, offset: usize) -> Result<[u8; N], TextError> {
        self.slice_at(offset, N)?.try_into()
            .map_err(|_| TextError::OutOfBounds { offset, length: N })
    }

    pub fn u16(&self, offset: usize) -> Result<u16, TextError> {
        self.bytes(offset).map(u16::from_be_bytes)
    }

    pub fn i16(&self, offset: usize) -> Result<i16, TextError> {
        self.bytes(offset).map(i16::from_be_bytes)
    }

    pub fn u32(&self, offset: usize) -> Result<u32, TextError> {
        self.bytes(offset).map(u32::from_be_bytes)
    }

    fn words(&self, offset: usize, count: u16) -> Result<&'a [Word], TextError> {
        Ok(bytemuck::cast_slice(self.slice_at(offset, usize::from(count) * 2)?))
    }
}

// Both format-2 tables use sorted, disjoint (start, end, value) ranges.
// Keep bytes big-endian and alignment one so lookup borrows the original data.
type Word = [u8; 2];
type GlyphRange = [Word; 3];

#[derive(Clone, Copy)]
enum Records<'a> {
    Words(&'a [Word]),
    Ranges(&'a [GlyphRange]),
}

impl<'a> Records<'a> {
    fn ranges(reader: Reader<'a>, count: u16, coverage: bool) -> Result<Self, TextError> {
        let bytes = reader.slice_at(4, usize::from(count) * 6)?;
        let ranges: &[GlyphRange] = bytemuck::cast_slice(bytes);
        let table = if coverage { "coverage" } else { "class definition" };
        let mut previous = None;
        let mut expected = 0u32;
        for range in ranges {
            let [start, end, value] = range.map(u16::from_be_bytes);
            reject_if!(start > end || previous.is_some_and(|last| start <= last) =>
                TextError::MalformedOpenType(table));
            if coverage {
                reject_if!(u32::from(value) != expected => TextError::MalformedOpenType(table));
                expected += u32::from(end - start) + 1;
                reject_if!(expected > u32::from(u16::MAX) + 1 => TextError::MalformedOpenType(table));
            }
            previous = Some(end);
        }
        Ok(Self::Ranges(ranges))
    }
}

fn range_for(ranges: &[GlyphRange], glyph: u16) -> Option<(u16, u16)> {
    let index = ranges.partition_point(|range| u16::from_be_bytes(range[1]) < glyph);
    let [start, _, value] = ranges.get(index)?.map(u16::from_be_bytes);
    (start <= glyph).then_some((start, value))
}

#[derive(Clone, Copy)]
pub struct Coverage<'a> {
    records: Records<'a>,
}

impl<'a> Coverage<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, TextError> {
        let reader = Reader::new(data);
        let format = reader.u16(0)?;
        let count = reader.u16(2)?;
        let records = match format {
            1 => {
                let glyphs = reader.words(4, count)?;
                reject_if!(glyphs.windows(2).any(|w| w[0] >= w[1]) =>
                    TextError::MalformedOpenType("coverage"));
                Records::Words(glyphs)
            }
            2 => Records::ranges(reader, count, true)?,
            _ => return Err(TextError::MalformedOpenType("coverage")),
        };
        Ok(Self { records })
    }

    pub fn index(&self, glyph: GlyphId) -> Option<u16> {
        match self.records {
            Records::Words(glyphs) => glyphs
                .binary_search(&glyph.0.to_be_bytes())
                .ok()
                .map(|i| i as u16),
            Records::Ranges(ranges) => {
                let (start, base) = range_for(ranges, glyph.0)?;
                base.checked_add(glyph.0 - start)
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct ClassDef<'a> {
    start: u16,
    records: Records<'a>,
}

impl<'a> ClassDef<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, TextError> {
        let reader = Reader::new(data);
        let (start, records) = match reader.u16(0)? {
            1 => {
                let count = reader.u16(4)?;
                let words = reader.words(6, count)?;
                let start = reader.u16(2)?;
                reject_if!(u32::from(start) + u32::from(count) > u32::from(u16::MAX) + 1 =>
                    TextError::MalformedOpenType("ClassDef glyph range"));
                (start, Records::Words(words))
            }
            2 => (0, Records::ranges(reader, reader.u16(2)?, false)?),
            _ => return Err(TextError::MalformedOpenType("class definition")),
        };
        Ok(Self { start, records })
    }

    pub fn get(&self, glyph: GlyphId) -> u16 {
        match self.records {
            Records::Words(words) => glyph.0.checked_sub(self.start)
                .and_then(|i| words.get(usize::from(i)))
                .map_or(0, |w| u16::from_be_bytes(*w)),
            Records::Ranges(ranges) => range_for(ranges, glyph.0).map_or(0, |(_, class)| class),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ClassDef, Coverage, Reader};
    use ttf_parser::GlyphId;

    #[test]
    fn reader_rejects_out_of_bounds_offsets() {
        assert!(Reader::new(&[0, 1]).slice_at(4, 2).is_err());
        assert!(Reader::new(&[0, 1]).u32(0).is_err());
    }

    #[test]
    fn coverage_format_one_returns_sorted_index() {
        let bytes = [0, 1, 0, 3, 0, 2, 0, 5, 0, 9];
        let coverage = Coverage::parse(&bytes).unwrap();
        assert_eq!(coverage.index(GlyphId(2)), Some(0));
        assert_eq!(coverage.index(GlyphId(9)), Some(2));
        assert_eq!(coverage.index(GlyphId(6)), None);
    }

    #[test]
    fn coverage_format_two_uses_range_start_index() {
        let bytes = [0, 2, 0, 2, 0, 3, 0, 5, 0, 0, 0, 10, 0, 11, 0, 3];
        let coverage = Coverage::parse(&bytes).unwrap();
        assert_eq!(coverage.index(GlyphId(4)), Some(1));
        assert_eq!(coverage.index(GlyphId(11)), Some(4));
        assert_eq!(coverage.index(GlyphId(9)), None);
    }

    #[test]
    fn class_definitions_support_both_formats() {
        let format_one = [0, 1, 0, 5, 0, 3, 0, 1, 0, 2, 0, 0];
        let classes = ClassDef::parse(&format_one).unwrap();
        assert_eq!(classes.get(GlyphId(5)), 1);
        assert_eq!(classes.get(GlyphId(6)), 2);
        assert_eq!(classes.get(GlyphId(9)), 0);

        let format_two = [0, 2, 0, 2, 0, 2, 0, 4, 0, 7, 0, 8, 0, 8, 0, 3];
        let classes = ClassDef::parse(&format_two).unwrap();
        assert_eq!(classes.get(GlyphId(3)), 7);
        assert_eq!(classes.get(GlyphId(8)), 3);
        assert_eq!(classes.get(GlyphId(7)), 0);
    }

    #[test]
    fn malformed_counts_are_rejected() {
        assert!(Coverage::parse(&[0, 1, 0, 2, 0, 4]).is_err());
        assert!(ClassDef::parse(&[0, 2, 0, 1, 0, 4]).is_err());
    }

    #[test]
    fn coverage_range_indices_must_be_contiguous() {
        let bytes = [0, 2, 0, 2, 0, 3, 0, 5, 0, 0, 0, 10, 0, 11, 0, 9];
        assert!(Coverage::parse(&bytes).is_err());
    }

    #[test]
    fn class_definition_format_one_rejects_glyph_range_overflow() {
        let bytes = [0, 1, 0xFF, 0xFF, 0, 2, 0, 1, 0, 2];
        assert!(ClassDef::parse(&bytes).is_err());
    }
}
