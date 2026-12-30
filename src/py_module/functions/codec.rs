use super::*;

fn paeth(left: u8, up: u8, upper_left: u8) -> u8 {
    let a = i16::from(left);
    let b = i16::from(up);
    let c = i16::from(upper_left);
    let p = a + b - c;
    let (da, db, dc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if da <= db && da <= dc {
        left
    } else if db <= dc {
        up
    } else {
        upper_left
    }
}

/// Reconstruct one Average or Paeth scanline, independently for each byte lane.
#[pyfunction]
fn _png_unfilter_row<'py>(
    py: Python<'py>,
    filtered: &[u8],
    above: &[u8],
    stride: usize,
    filter_type: u8,
) -> PyResult<Bound<'py, PyBytes>> {
    if filtered.len() != above.len() || stride == 0 || !matches!(filter_type, 3 | 4) {
        return Err(PyValueError::new_err("invalid PNG predictor row"));
    }
    PyBytes::new_bound_with(py, filtered.len(), |row| {
        for (i, &delta) in filtered.iter().enumerate() {
            let (left, upper_left) = if i < stride {
                (0, 0)
            } else {
                (row[i - stride], above[i - stride])
            };
            let predicted = if filter_type == 3 {
                ((u16::from(left) + u16::from(above[i])) >> 1) as u8
            } else {
                paeth(left, above[i], upper_left)
            };
            row[i] = delta.wrapping_add(predicted);
        }
        Ok(())
    })
}

pub(super) fn register_codec_py_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_functions! { m;
        encode_bc7_rgba8, decode_bc7_rgba8, encode_bc5_rg8, decode_bc5_rg8, compress_dem,
        decompress_dem, verify_dem, _png_unfilter_row,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::paeth;

    #[test]
    fn paeth_preserves_ties_and_wide_intermediates() {
        // For these two estimates the diagonal is as close as one neighbour.
        assert_eq!(paeth(0, 3, 2), 0);
        assert_eq!(paeth(3, 0, 2), 0);
        assert_eq!(paeth(255, 254, 0), 255);
        assert_eq!(paeth(0, 1, 255), 0);
        assert_eq!(paeth(100, 200, 150), 150);
    }
}
