use super::super::{ot::Reader, TextError};
use ttf_parser::Tag;

pub(super) fn validate_lookup_type(
    data: &[u8],
    index: u16,
    script: Tag,
) -> Result<usize, TextError> {
    let reader = Reader::new(data);
    let list = usize::from(reader.u16(8)?);
    let count = usize::from(reader.u16(list)?);
    reader.slice_at(list + 2, count * 2)?;
    reject_if!(usize::from(index) >= count => TextError::MalformedOpenType("GPOS LookupList"));
    let lookup = list
        .checked_add(usize::from(reader.u16(list + 2 + usize::from(index) * 2)?))
        .ok_or(TextError::MalformedOpenType("GPOS LookupList"))?;
    let lookup_type = reader.u16(lookup)?;
    reject_if!(!matches!(lookup_type, 1 | 2 | 4 | 5 | 6 | 9) =>
        TextError::UnsupportedLookup { table: "GPOS", lookup_type, script });
    let subtable_count = usize::from(reader.u16(lookup + 4)?);
    reader.slice_at(lookup + 6, subtable_count * 2)?;
    apply_if!(reader.u16(lookup + 2)? & 0x0010 != 0 => reader.u16(lookup + 6 + subtable_count * 2)?);
    for subtable in 0..subtable_count {
        let mut target = lookup
            .checked_add(usize::from(reader.u16(lookup + 6 + subtable * 2)?))
            .ok_or(TextError::MalformedOpenType("GPOS subtable"))?;
        reader.slice_at(target, 2)?;
        let mut effective_type = lookup_type;
        if lookup_type == 9 {
            let extension = target;
            reject_if!(reader.u16(extension)? != 1 => TextError::MalformedOpenType("GPOS extension"));
            let nested = reader.u16(extension + 2)?;
            effective_type = nested;
            reject_if!(!matches!(nested, 1 | 2 | 4 | 5 | 6) =>
                TextError::UnsupportedLookup { table: "GPOS", lookup_type: nested, script });
            target = extension
                .checked_add(reader.u32(extension + 4)? as usize)
                .ok_or(TextError::MalformedOpenType("GPOS extension"))?;
            reader.slice_at(target, 2)?;
        }
        validate_subtable(reader, effective_type, target)?;
    }
    Ok(subtable_count)
}

fn validate_subtable(reader: Reader<'_>, kind: u16, base: usize) -> Result<(), TextError> {
    match kind {
        1 => validate_single(reader, base),
        2 => validate_pair(reader, base),
        4 | 6 => validate_mark_matrix(reader, base),
        5 => validate_mark_ligature(reader, base),
        _ => Ok(()),
    }
}

fn validate_pair(reader: Reader<'_>, base: usize) -> Result<(), TextError> {
    let first_format = reader.u16(base + 4)?;
    let second_format = reader.u16(base + 6)?;
    let first_size = value_size(first_format);
    let value_bytes = first_size + value_size(second_format);
    let check_records = |origin, offset, count: usize, prefix| {
        let size = prefix + value_bytes;
        reader.slice_at(offset, count.checked_mul(size).ok_or(malformed())?)?;
        for record in 0..count {
            let at = offset + record * size + prefix;
            validate_value(reader, origin, at, first_format)?;
            validate_value(reader, origin, at + first_size, second_format)?;
        }
        Ok(())
    };
    match reader.u16(base)? {
        1 => {
            let count = usize::from(reader.u16(base + 8)?);
            reader.slice_at(base + 10, count * 2)?;
            for index in 0..count {
                let set = add_offset(reader, base, base + 10 + index * 2)?;
                check_records(set, set + 2, usize::from(reader.u16(set)?), 2)?;
            }
            Ok(())
        }
        2 => {
            reader.slice_at(base, 16)?;
            let first = usize::from(reader.u16(base + 12)?);
            let second = usize::from(reader.u16(base + 14)?);
            let count = first.checked_mul(second).ok_or(malformed())?;
            check_records(base, base + 16, count, 0)
        }
        _ => Err(malformed()),
    }
}

fn validate_single(reader: Reader<'_>, base: usize) -> Result<(), TextError> {
    let format = reader.u16(base)?;
    let value_format = reader.u16(base + 4)?;
    match format {
        1 => {
            validate_value(reader, base, base + 6, value_format)?;
        }
        2 => {
            let count = usize::from(reader.u16(base + 6)?);
            let size = value_size(value_format);
            reader.slice_at(base + 8, count.checked_mul(size).ok_or(malformed())?)?;
            try_each!(index in 0..count =>
                validate_value(reader, base, base + 8 + index * size, value_format));
        }
        _ => return Err(malformed()),
    }
    Ok(())
}

fn value_size(format: u16) -> usize {
    usize::try_from(format.count_ones()).unwrap_or(0) * 2
}

fn validate_value(
    reader: Reader<'_>,
    base: usize,
    record: usize,
    format: u16,
) -> Result<(), TextError> {
    reader.slice_at(record, value_size(format))?;
    let mut cursor = record + usize::try_from((format & 0x000f).count_ones()).unwrap_or(0) * 2;
    for bit in [0x0010, 0x0020, 0x0040, 0x0080] {
        if format & bit != 0 {
            validate_device(reader, base, reader.u16(cursor)?)?;
            cursor += 2;
        }
    }
    Ok(())
}

fn validate_mark_matrix(reader: Reader<'_>, base: usize) -> Result<(), TextError> {
    reject_if!(reader.u16(base)? != 1 => malformed());
    let classes = usize::from(reader.u16(base + 6)?);
    validate_mark_array(reader, add_offset(reader, base, base + 8)?)?;
    validate_anchor_matrix(reader, add_offset(reader, base, base + 10)?, classes)
}

fn validate_mark_ligature(reader: Reader<'_>, base: usize) -> Result<(), TextError> {
    reject_if!(reader.u16(base)? != 1 => malformed());
    let classes = usize::from(reader.u16(base + 6)?);
    validate_mark_array(reader, add_offset(reader, base, base + 8)?)?;
    let array = add_offset(reader, base, base + 10)?;
    let count = usize::from(reader.u16(array)?);
    reader.slice_at(array + 2, count * 2)?;
    for index in 0..count {
        let attach = add_offset(reader, array, array + 2 + index * 2)?;
        let components = usize::from(reader.u16(attach)?);
        validate_anchor_offsets(reader, attach, attach + 2, components * classes)?;
    }
    Ok(())
}

fn validate_mark_array(reader: Reader<'_>, array: usize) -> Result<(), TextError> {
    let count = usize::from(reader.u16(array)?);
    reader.slice_at(array + 2, count * 4)?;
    for index in 0..count {
        let record = array + 2 + index * 4;
        validate_anchor(reader, array, reader.u16(record + 2)?)?;
    }
    Ok(())
}

fn validate_anchor_matrix(
    reader: Reader<'_>,
    matrix: usize,
    classes: usize,
) -> Result<(), TextError> {
    let rows = usize::from(reader.u16(matrix)?);
    validate_anchor_offsets(reader, matrix, matrix + 2, rows * classes)
}

fn validate_anchor_offsets(
    reader: Reader<'_>,
    base: usize,
    offsets: usize,
    count: usize,
) -> Result<(), TextError> {
    reader.slice_at(offsets, count * 2)?;
    try_each!(index in 0..count => validate_anchor(reader, base, reader.u16(offsets + index * 2)?));
    Ok(())
}

fn validate_anchor(reader: Reader<'_>, base: usize, offset: u16) -> Result<(), TextError> {
    return_if!(offset == 0 => Ok(()));
    let anchor = base.checked_add(usize::from(offset)).ok_or(malformed())?;
    match reader.u16(anchor)? {
        1 => reader.slice_at(anchor, 6).map(|_| ()),
        2 => reader.slice_at(anchor, 8).map(|_| ()),
        3 => {
            reader.slice_at(anchor, 10)?;
            validate_device(reader, anchor, reader.u16(anchor + 6)?)?;
            validate_device(reader, anchor, reader.u16(anchor + 8)?)
        }
        _ => Err(malformed()),
    }
}

fn validate_device(reader: Reader<'_>, base: usize, offset: u16) -> Result<(), TextError> {
    return_if!(offset == 0 => Ok(()));
    let device = base.checked_add(usize::from(offset)).ok_or(malformed())?;
    reader.slice_at(device, 6)?;
    match reader.u16(device + 4)? {
        0x8000 => Ok(()),
        format @ 1..=3 => {
            let start = reader.u16(device)?;
            let end = reader.u16(device + 2)?;
            let span = end.checked_sub(start).ok_or(malformed())?;
            let delta_count = 1 + usize::from(span);
            let per_word = 1usize << (4 - usize::from(format));
            let words = delta_count.div_ceil(per_word);
            reader.slice_at(device + 6, words * 2).map(|_| ())
        }
        _ => Err(malformed()),
    }
}

fn add_offset(reader: Reader<'_>, base: usize, at: usize) -> Result<usize, TextError> {
    base.checked_add(usize::from(reader.u16(at)?))
        .ok_or(malformed())
}

fn malformed() -> TextError {
    TextError::MalformedOpenType("GPOS subtable")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair_set_devices() -> Vec<u8> {
        // PairSet starts at byte 14. Both ValueRecords contain a device offset;
        // the VariationIndex tables start at PairSet + 8 and PairSet + 14.
        [
            1u16, 0, 0x0010, 0x0010, 1, 14, 0, 1, 2, 8, 14, 0, 0, 0x8000, 0, 0, 0x8000,
        ]
        .into_iter()
        .flat_map(u16::to_be_bytes)
        .collect()
    }

    #[test]
    fn pair_pos_devices_are_relative_to_pair_set() {
        let data = pair_set_devices();
        assert!(validate_pair(Reader::new(&data), 0).is_ok());
    }

    #[test]
    fn pair_pos_rejects_device_beyond_pair_set_bounds() {
        let mut data = pair_set_devices();
        // Isolate the second ValueRecord. Subtable + 22 is a valid table,
        // while PairSet + 22 lies beyond EOF and must be rejected.
        data[18..20].copy_from_slice(&0u16.to_be_bytes());
        data[20..22].copy_from_slice(&22u16.to_be_bytes());
        assert!(validate_pair(Reader::new(&data), 0).is_err());
    }
}
