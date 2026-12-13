use super::TextError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NamedInstance {
    pub name_id: u16,
    pub coordinates: Vec<([u8; 4], i32)>,
}

pub(super) fn field<const N: usize>(data: &[u8], offset: usize) -> Result<[u8; N], TextError> {
    data.get(offset..offset + N)
        .and_then(|bytes| bytes.try_into().ok())
        .ok_or(TextError::MalformedFvar)
}

pub(crate) fn parse_named_instances(data: &[u8]) -> Result<Vec<NamedInstance>, TextError> {
    reject_if!(data.get(0..4) != Some(&0x0001_0000u32.to_be_bytes()) => TextError::MalformedFvar);
    let word = |offset| field(data, offset).map(u16::from_be_bytes);
    let axes_offset = usize::from(word(4)?);
    let axis_count = usize::from(word(8)?);
    let axis_size = usize::from(word(10)?);
    let instance_count = usize::from(word(12)?);
    let instance_size = usize::from(word(14)?);
    reject_if!(axis_size < 20 || instance_size < 4 + axis_count * 4 => TextError::MalformedFvar);

    let record_at = |base: usize, index: usize, stride| {
        index.checked_mul(stride)
            .and_then(|offset| base.checked_add(offset))
            .ok_or(TextError::MalformedFvar)
    };
    let axes_end = record_at(axes_offset, axis_count, axis_size)?;
    let instances_end = record_at(axes_end, instance_count, instance_size)?;
    reject_if!(axes_offset < 16 || axes_end > data.len() || instances_end > data.len() =>
        TextError::MalformedFvar);

    let mut tags = Vec::with_capacity(axis_count);
    for axis in 0..axis_count {
        let offset = record_at(axes_offset, axis, axis_size)?;
        tags.push(field(data, offset)?);
    }

    let mut instances = Vec::with_capacity(instance_count);
    for index in 0..instance_count {
        let offset = record_at(axes_end, index, instance_size)?;
        let name_id = word(offset)?;
        let mut coordinates = Vec::with_capacity(axis_count);
        push_each!(coordinates, for (axis, tag) in tags.iter().enumerate() => (
            *tag,
            i32::from_be_bytes(field(data, offset + 4 + axis * 4)?),
        ));
        instances.push(NamedInstance {
            name_id,
            coordinates,
        });
    }
    Ok(instances)
}
