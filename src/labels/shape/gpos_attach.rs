use super::{add_position, overflow, value::adjusted, PositionMode, PositioningGlyph};
use ttf_parser::{gpos::Anchor as GposAnchor, Face};

pub(super) fn attach(
    face: &Face<'_>,
    buffer: &mut [PositioningGlyph],
    mark: usize,
    parent: usize,
    mark_anchor: GposAnchor<'_>,
    parent_anchor: GposAnchor<'_>,
    component: Option<u16>,
    mode: PositionMode,
) -> Result<(), super::TextError> {
    let parent_x = adjusted(face, parent_anchor.x, parent_anchor.x_device)?;
    let parent_y = adjusted(face, parent_anchor.y, parent_anchor.y_device)?;
    let mark_x = adjusted(face, mark_anchor.x, mark_anchor.x_device)?;
    let mark_y = adjusted(face, mark_anchor.y, mark_anchor.y_device)?;
    let anchor_delta_x = mode.scale(parent_x.checked_sub(mark_x).ok_or_else(overflow)?)?;
    let anchor_delta_y = mode.scale(parent_y.checked_sub(mark_y).ok_or_else(overflow)?)?;
    if mode.backward {
        buffer[mark].x_offset = anchor_delta_x;
        buffer[mark].y_offset = anchor_delta_y;
    } else {
        let origin = |end: usize, offset: i32, vertical: bool| {
            buffer[..end].iter().try_fold(offset, |sum, glyph| {
                add_position(sum, if vertical { glyph.y_advance } else { glyph.x_advance })
            })
        };
        let parent_x = origin(parent, buffer[parent].x_offset, false)?;
        let parent_y = origin(parent, buffer[parent].y_offset, true)?;
        let mark_x = origin(mark, buffer[mark].x_offset, false)?;
        let mark_y = origin(mark, buffer[mark].y_offset, true)?;
        let delta = |parent, anchor, mark| {
            add_position(parent, anchor)?.checked_sub(mark).ok_or_else(overflow)
        };
        let x_delta = delta(parent_x, anchor_delta_x, mark_x)?;
        let y_delta = delta(parent_y, anchor_delta_y, mark_y)?;
        buffer[mark].x_offset = add_position(buffer[mark].x_offset, x_delta)?;
        buffer[mark].y_offset = add_position(buffer[mark].y_offset, y_delta)?;
    }
    buffer[mark].x_advance = 0;
    buffer[mark].y_advance = 0;
    buffer[mark].attached_to = Some(parent);
    buffer[mark].ligature_component = component;
    Ok(())
}
