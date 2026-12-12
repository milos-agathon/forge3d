use super::*;

pub(super) fn register_codec_py_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_functions! { m;
        encode_bc7_rgba8, decode_bc7_rgba8, encode_bc5_rg8, decode_bc5_rg8, compress_dem,
        decompress_dem, verify_dem,
    }
    Ok(())
}
