//! CPU F3DZ encoder.

use crate::core::error::OrError as _;
use super::format::{
    crc32, parse_prefix, put_len_u32, put_u16, put_u32, write_prefix, ContainerHeader,
    PageIndexEntry, FLAG_BASE_ONLY, PAGE_FLAG_BASE_ONLY, PAGE_FLAG_GPU_DIRECT, PAGE_FLAG_GPU_FAST,
    PAGE_FLAG_PROGRESSIVE, PAGE_HEADER_LEN, PAGE_MAGIC, PREDICTOR_LORENZO, PREDICTOR_PLANE,
    PREDICTOR_PREVIOUS_LOD, VERSION,
};
use super::predict::{
    decode_residual_tokens, encode_residual_tokens, fit_least_squares_plane, lorenzo_prefix_safe,
    normalize_residual_tokens, pack_direct_residual_tokens, pack_residual_tokens, quantize_source,
    reconstruct_values, PlaneModel, QuantizedSample,
};
use super::rans::RansEncoded;
use super::{F3dzError, F3dzResult};

crate::core::record_with_constructor! {
    #[derive(Clone, Debug)]
    pub struct EncodeOptions {
        pub epsilon: f32,
    }
    => defaults {
        pub progressive: bool = true,
        pub tile_size: u16 = super::format::MAX_GPU_PAGE_SIZE,
        pub height_datum: String = String::new(),
        /// Diagnostic ablation: bypass adaptive terrain prediction while keeping
        /// quantization, page structure, token packing, and rANS identical.
        pub force_order_zero: bool = false,
    }
    pub fn new(fields);
}

pub fn encode_dem(
    values: &[f32],
    width: u32,
    height: u32,
    options: &EncodeOptions,
) -> F3dzResult<Vec<u8>> {
    let header = source_header(values, width, height, options, options.progressive)?;
    let jobs: Vec<_> = source_pages(values, &header).collect();
    // Pages are independent by format contract. Encode bounded contiguous
    // chunks in parallel, then join handles in spawn order so the container is
    // byte-identical regardless of scheduler or host core count.
    let worker_count = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(jobs.len())
        .max(1);
    let chunk_size = jobs.len().div_ceil(worker_count);
    let encoded_pages = std::thread::scope(|scope| -> F3dzResult<Vec<EncodedPage>> {
        let handles: Vec<_> = crate::util::map_collect(jobs.chunks(chunk_size), |chunk| {
            scope.spawn(move || {
                crate::util::map_collect::<_, _, F3dzResult<Vec<_>>>(chunk.iter(), |job| {
                    encode_page(
                        &job.source,
                        job.width as usize,
                        job.height as usize,
                        options.epsilon,
                        options.progressive,
                        options.force_order_zero,
                    )
                })
            })
        });
        let mut encoded = Vec::with_capacity(jobs.len());
        for handle in handles {
            encoded.extend(handle.join()
                .or_message(F3dzError::InvalidArgument, "F3DZ page encoder thread panicked")??);
        }
        Ok(encoded)
    })?;

    let mut entries = Vec::with_capacity(header.page_count as usize);
    let mut payload_offset = header.payload_offset;
    for (page, encoded) in jobs.into_iter().zip(&encoded_pages) {
        let payload_len = u32::try_from(encoded.payload.len())
            .or_message(F3dzError::InvalidArgument, "page payload exceeds u32 length")?;
        let index = PageIndexEntry {
            page_x: page.page_x,
            page_y: page.page_y,
            width: page.width as u16,
            height: page.height as u16,
            predictor_id: encoded.predictor_id,
            flags: encoded.flags,
            payload_offset,
            payload_len,
            base_layer_len: encoded.base_layer_len,
            crc32: crc32(&encoded.payload),
            max_abs_err: encoded.max_abs_err,
            base_max_abs_err: encoded.base_max_abs_err,
            sample_count: page.width * page.height,
            nan_count: page.source.iter().filter(|value| value.is_nan()).count() as u32,
        };
        payload_offset = payload_offset.checked_add(u64::from(payload_len))
            .or_message(F3dzError::InvalidArgument, "container payload overflow")?;
        entries.push(index);
    }
    let mut out = write_prefix(&header, &entries)?;
    extend_slices!(out, for encoded in encoded_pages => &encoded.payload);
    Ok(out)
}

/// Size of the committed generic baseline: the same independent page index
/// and 2*epsilon Lorenzo residual grids, stored as little-endian u32 words and
/// compressed page-by-page with flate2's maximum zlib level.
#[cfg(feature = "cog_streaming")]
pub(crate) fn flate2_baseline_size(
    values: &[f32],
    width: u32,
    height: u32,
    options: &EncodeOptions,
) -> F3dzResult<usize> {
    use flate2::{write::ZlibEncoder, Compression};
    use std::io::Write;

    let header = source_header(values, width, height, options, false)?;
    let mut total = usize::try_from(header.payload_offset)
        .map_err(|_| F3dzError::argument("baseline prefix exceeds usize"))?;
    for page in source_pages(values, &header) {
        let quantized = quantize_source(&page.source, options.epsilon * 2.0, options.epsilon)?;
        let tokens = encode_residual_tokens(
            &quantized,
            page.width as usize,
            PREDICTOR_LORENZO,
            PlaneModel::default(),
            None,
        )?;
        let mut words = Vec::with_capacity(tokens.len() * 4);
        extend_slices!(words, for token in tokens => &token.to_le_bytes());
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::best());
        encoder.write_all(&words).map_err(|error| {
            F3dzError::InvalidArgument(format!("baseline zlib write failed: {error}"))
        })?;
        let compressed = encoder.finish().map_err(|error| {
            F3dzError::InvalidArgument(format!("baseline zlib finish failed: {error}"))
        })?;
        total = total.checked_add(compressed.len())
            .or_message(F3dzError::InvalidArgument, "baseline size overflow")?;
    }
    Ok(total)
}

fn source_header(
    values: &[f32],
    width: u32,
    height: u32,
    options: &EncodeOptions,
    progressive: bool,
) -> F3dzResult<ContainerHeader> {
    let expected = (width as usize).checked_mul(height as usize)
        .or_message(F3dzError::InvalidArgument, "DEM element count overflow")?;
    reject_if!(values.len() != expected =>
        F3dzError::InvalidArgument(format!("DEM contains {} values, expected {expected}", values.len())));
    ContainerHeader::new(
        width,
        height,
        options.tile_size,
        options.epsilon,
        progressive,
        options.height_datum.clone(),
    )
}

struct SourcePage {
    page_x: u32,
    page_y: u32,
    width: u32,
    height: u32,
    source: Vec<f32>,
}

/// Enumerate pages in the same row-major order as the serialized index.
fn source_pages<'a>(
    values: &'a [f32],
    header: &'a ContainerHeader,
) -> impl Iterator<Item = SourcePage> + 'a {
    let tile = u32::from(header.tile_size);
    let columns = header.width.div_ceil(tile);
    (0..header.page_count).map(move |index| {
        let page_x = index % columns;
        let page_y = index / columns;
        let x = page_x * tile;
        let y = page_y * tile;
        let width = tile.min(header.width - x);
        let height = tile.min(header.height - y);
        let mut source = Vec::with_capacity(width as usize * height as usize);
        for row in y..y + height {
            let start = row as usize * header.width as usize + x as usize;
            source.extend_from_slice(&values[start..start + width as usize]);
        }
        SourcePage {
            page_x,
            page_y,
            width,
            height,
            source,
        }
    })
}

struct EncodedPage {
    predictor_id: u8,
    flags: u8,
    base_layer_len: u32,
    max_abs_err: f32,
    base_max_abs_err: f32,
    payload: Vec<u8>,
}

fn encode_page(
    source: &[f32],
    width: usize,
    height: usize,
    epsilon: f32,
    progressive: bool,
    force_order_zero: bool,
) -> F3dzResult<EncodedPage> {
    let fine_step = epsilon * 2.0;
    let fine_quantized = quantize_source(source, fine_step, epsilon)?;
    let base_step = select_value!(progressive => epsilon * 8.0; otherwise fine_step);
    let base_bound = if progressive { epsilon * 4.0 } else { epsilon };
    let base_quantized = select_value!(progressive =>
        quantize_source(source, base_step, base_bound)?; otherwise fine_quantized.clone());
    let (predictor_id, selected_plane, base_scale, base_tokens, mut base_layer) =
        select_predictor_layer(&base_quantized, width, height, force_order_zero)?;
    let base_residual_tokens =
        super::predict::denormalize_residual_tokens(&base_tokens, base_scale)?;
    let decoded_base = decode_residual_tokens(
        &base_residual_tokens,
        width,
        predictor_id,
        selected_plane,
        None,
    )?;
    let gpu_fast = predictor_id != PREDICTOR_LORENZO
        || lorenzo_prefix_safe(&base_residual_tokens, width, &decoded_base);
    let base_reconstructed = reconstruct_values(&decoded_base, base_step);
    let base_max_abs_err = checked_max_error(source, &base_reconstructed, base_bound)?;

    let (
        enhancement_predictor,
        enhancement_scale,
        mut enhancement_layer,
        refined_quantized,
        enhancement_direct,
    ) = if progressive {
        let enhancement_tokens = encode_residual_tokens(
            &fine_quantized,
            width,
            PREDICTOR_PREVIOUS_LOD,
            PlaneModel::default(),
            Some(&decoded_base),
        )?;
        let (scale, enhancement_tokens) = normalize_residual_tokens(&enhancement_tokens)?;
        let layer = encode_token_layer(&enhancement_tokens)?;
        let direct = pack_direct_residual_tokens(&enhancement_tokens);
        let decoded = decode_residual_tokens(
            &super::predict::denormalize_residual_tokens(&enhancement_tokens, scale)?,
            width,
            PREDICTOR_PREVIOUS_LOD,
            PlaneModel::default(),
            Some(&decoded_base),
        )?;
        (PREDICTOR_PREVIOUS_LOD, scale, layer, decoded, direct)
    } else {
        (predictor_id, 1, Vec::new(), decoded_base.clone(), None)
    };
    let base_direct_layer = pack_direct_residual_tokens(&base_tokens)
        .as_deref()
        .map(encode_packed_layer)
        .transpose()?;
    let enhancement_direct_layer = enhancement_direct
        .as_deref()
        .map(encode_packed_layer)
        .transpose()?;
    let gpu_direct = gpu_fast
        && base_direct_layer
            .as_ref()
            .is_some_and(|direct| direct.len() <= base_layer.len())
        && (!progressive
            || enhancement_direct_layer
                .as_ref()
                .is_some_and(|direct| direct.len() <= enhancement_layer.len()));
    if gpu_direct {
        base_layer = base_direct_layer.expect("direct base layer was proven available");
        apply_if!(let Some(layer) = enhancement_direct_layer => enhancement_layer = layer)
    }
    let reconstructed = reconstruct_values(&refined_quantized, fine_step);
    let max_abs_err = checked_max_error(source, &reconstructed, epsilon)?;
    let mut payload = vec![0u8; PAGE_HEADER_LEN];
    payload[0..4].copy_from_slice(&PAGE_MAGIC);
    put_u16(&mut payload, 4, VERSION);
    let page_flags = (if progressive {
        PAGE_FLAG_PROGRESSIVE
    } else {
        0
    }) | if gpu_fast { PAGE_FLAG_GPU_FAST } else { 0 }
        | if gpu_direct { PAGE_FLAG_GPU_DIRECT } else { 0 };
    put_u16(&mut payload, 6, u16::from(page_flags));
    payload[8] = predictor_id;
    payload[9] = enhancement_predictor;
    put_i32(&mut payload, 12, selected_plane.x_slope);
    put_i32(&mut payload, 16, selected_plane.y_slope);
    put_i32(&mut payload, 20, selected_plane.intercept);
    repeat_calls! { run [function put_len_u32; before (&mut payload) then (?)];
        (24, base_layer.len(), "base rANS layer too large"),
        (28, enhancement_layer.len(), "enhancement rANS layer too large"),
    };
    put_u32(&mut payload, 32, source.len() as u32);
    put_u32(&mut payload, 36, fine_step.to_bits());
    put_u32(&mut payload, 40, base_step.to_bits());
    put_u32(&mut payload, 44, base_scale);
    put_u32(&mut payload, 48, enhancement_scale);
    payload.extend_from_slice(&base_layer);
    let base_layer_len = u32::try_from(payload.len())
        .map_err(|_| F3dzError::argument("base page prefix too large"))?;
    payload.extend_from_slice(&enhancement_layer);
    Ok(EncodedPage {
        predictor_id,
        flags: page_flags,
        base_layer_len,
        max_abs_err,
        base_max_abs_err,
        payload,
    })
}

fn select_predictor_layer(
    quantized: &[QuantizedSample],
    width: usize,
    height: usize,
    force_order_zero: bool,
) -> F3dzResult<(u8, PlaneModel, u32, Vec<u32>, Vec<u8>)> {
    if force_order_zero {
        let tokens = encode_residual_tokens(
            quantized,
            width,
            super::format::PREDICTOR_ORDER_ZERO,
            PlaneModel::default(),
            None,
        )?;
        let (scale, tokens) = normalize_residual_tokens(&tokens)?;
        let layer = encode_token_layer(&tokens)?;
        return Ok((
            super::format::PREDICTOR_ORDER_ZERO,
            PlaneModel::default(),
            scale,
            tokens,
            layer,
        ));
    }
    let plane = fit_least_squares_plane(quantized, width, height);
    repeat_calls! { bind [function encode_residual_tokens; then (?)];
        lorenzo_tokens => (quantized, width, PREDICTOR_LORENZO, PlaneModel::default(), None),
        plane_tokens => (quantized, width, PREDICTOR_PLANE, plane, None),
    };
    let (lorenzo_scale, lorenzo_tokens) = normalize_residual_tokens(&lorenzo_tokens)?;
    let (plane_scale, plane_tokens) = normalize_residual_tokens(&plane_tokens)?;
    let lorenzo_layer = encode_token_layer(&lorenzo_tokens)?;
    let plane_layer = encode_token_layer(&plane_tokens)?;
    Ok(if plane_layer.len() < lorenzo_layer.len() {
        (
            PREDICTOR_PLANE,
            plane,
            plane_scale,
            plane_tokens,
            plane_layer,
        )
    } else {
        (
            PREDICTOR_LORENZO,
            PlaneModel::default(),
            lorenzo_scale,
            lorenzo_tokens,
            lorenzo_layer,
        )
    })
}

/// Rewrite a progressive stream into a canonical, independently valid
/// base-only stream. This models a truncated range fetch without returning a
/// byte-truncated corrupt container.
pub fn base_only_stream(data: &[u8]) -> F3dzResult<Vec<u8>> {
    // Validate every source page, entropy layer, predictor stream, CRC, and
    // canonical range before copying a single byte into the rewritten file.
    super::decode::decode_dem(data, None)?;
    let (mut header, mut entries) = parse_prefix(data)?;
    reject_if!(!header.progressive() || header.base_only() =>
        F3dzError::argument("base-only rewrite requires a refined progressive stream"));
    header.flags |= FLAG_BASE_ONLY;
    let mut payloads = Vec::with_capacity(entries.len());
    let mut payload_offset = header.payload_offset;
    for (page, entry) in entries.iter_mut().enumerate() {
        let (start, full_end) = entry.payload_bounds(page)?;
        let base_end = start
            .checked_add(entry.base_layer_len as usize)
            .ok_or_else(|| F3dzError::CorruptPage {
                page,
                reason: "base payload range overflow".to_string(),
            })?;
        reject_if!(full_end > data.len() || base_end > full_end =>
            F3dzError::Truncated { needed: full_end, available: data.len() });
        let full_payload = &data[start..full_end];
        reject_if!(crc32(full_payload) != entry.crc32 =>
            F3dzError::CorruptPage {
                page,
                reason: "CRC mismatch before base-only rewrite".to_string(),
            });
        let mut payload = data[start..base_end].to_vec();
        entry.flags = PAGE_FLAG_PROGRESSIVE
            | PAGE_FLAG_BASE_ONLY
            | (entry.flags & (PAGE_FLAG_GPU_FAST | PAGE_FLAG_GPU_DIRECT));
        put_u16(&mut payload, 6, u16::from(entry.flags));
        put_u32(&mut payload, 28, 0);
        entry.payload_offset = payload_offset;
        entry.payload_len = u32::try_from(payload.len())
            .or_message(F3dzError::InvalidArgument, "base-only payload exceeds u32 length")?;
        entry.base_layer_len = entry.payload_len;
        entry.crc32 = crc32(&payload);
        payload_offset = payload_offset.checked_add(u64::from(entry.payload_len))
            .or_message(F3dzError::InvalidArgument, "base-only container overflow")?;
        payloads.push(payload);
    }
    let mut out = write_prefix(&header, &entries)?;
    extend_slices!(out, for payload in payloads => &payload);
    Ok(out)
}

pub(crate) fn encode_token_layer(tokens: &[u32]) -> F3dzResult<Vec<u8>> {
    let bytes = pack_residual_tokens(tokens)?;
    encode_packed_layer(&bytes)
}

fn encode_packed_layer(bytes: &[u8]) -> F3dzResult<Vec<u8>> {
    RansEncoded::encode(&bytes)?.to_bytes()
}

pub(crate) fn checked_max_error(
    source: &[f32],
    reconstructed: &[f32],
    bound: f32,
) -> F3dzResult<f32> {
    reject_if!(source.len() != reconstructed.len() =>
        F3dzError::argument("source/reconstruction length mismatch"));
    let mut max_error = 0.0f32;
    for (index, (&source, &reconstructed)) in source.iter().zip(reconstructed).enumerate() {
        if source.is_nan() {
            reject_if!(!reconstructed.is_nan() =>
                F3dzError::InvalidArgument(format!("nodata did not round-trip at sample {index}")));
            continue;
        }
        let error = (source - reconstructed).abs();
        reject_if!(!error.is_finite() || error > bound =>
            F3dzError::InvalidArgument(format!(
                "error bound violated at sample {index}: error={error} bound={bound}"
            )));
        max_error = max_error.max(error);
    }
    Ok(max_error)
}

fn put_i32(data: &mut [u8], offset: usize, value: i32) {
    data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::f3dz::decode::decode_dem;
    use crate::core::degradation::{clear_degradations, degradations_snapshot};

    fn terrain(width: usize, height: usize) -> Vec<f32> {
        (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| {
                    if x == 7 && y == 9 {
                        f32::NAN
                    } else {
                        1200.0 + x as f32 * 1.75 - y as f32 * 0.625
                            + ((x * y) % 17) as f32 * 0.03125
                    }
                })
            })
            .collect()
    }

    #[test]
    fn cpu_codec_is_deterministic_and_error_bounded() {
        let source = terrain(131, 70);
        let options = EncodeOptions::new(0.05);
        let first = encode_dem(&source, 131, 70, &options).unwrap();
        let second = encode_dem(&source, 131, 70, &options).unwrap();
        assert_eq!(first, second);
        let decoded = decode_dem(&first, Some(0.05)).unwrap();
        assert_eq!((decoded.width, decoded.height), (131, 70));
        assert_eq!(decoded.values.len(), source.len());
        checked_max_error(&source, &decoded.values, 0.05).unwrap();
        assert!(decoded.values[9 * 131 + 7].is_nan());
    }

    #[test]
    fn demanded_epsilon_must_match_stream_bits() {
        let source = terrain(8, 8);
        let encoded = encode_dem(&source, 8, 8, &EncodeOptions::new(0.1)).unwrap();
        assert!(matches!(
            decode_dem(&encoded, Some(0.2)),
            Err(F3dzError::EpsilonMismatch { .. })
        ));
    }

    #[test]
    fn corrupt_page_crc_fails_closed() {
        let source = terrain(8, 8);
        let mut encoded = encode_dem(&source, 8, 8, &EncodeOptions::new(0.1)).unwrap();
        let last = encoded.len() - 1;
        encoded[last] ^= 1;
        assert!(matches!(
            decode_dem(&encoded, None),
            Err(F3dzError::CorruptPage { reason, .. }) if reason.contains("CRC mismatch")
        ));
    }

    #[test]
    fn progressive_base_only_stream_is_valid_bounded_and_marked() {
        clear_degradations();
        let source = terrain(129, 67);
        let refined = encode_dem(&source, 129, 67, &EncodeOptions::new(0.1)).unwrap();
        let refined_decoded = decode_dem(&refined, Some(0.1)).unwrap();
        assert!(!refined_decoded.base_quality);
        checked_max_error(&source, &refined_decoded.values, 0.1).unwrap();
        assert!(!degradations_snapshot()
            .iter()
            .any(|entry| entry.name == "f3dz_unrefined_pages"));

        let base = base_only_stream(&refined).unwrap();
        let base_decoded = decode_dem(&base, Some(0.1)).unwrap();
        assert!(base_decoded.base_quality);
        checked_max_error(&source, &base_decoded.values, 0.4).unwrap();
        assert!(degradations_snapshot()
            .iter()
            .any(|entry| entry.kind == "base_quality" && entry.name == "f3dz_unrefined_pages"));
        clear_degradations();
    }

    #[test]
    fn non_progressive_stream_remains_a_single_error_bounded_layer() {
        let source = terrain(65, 65);
        let mut options = EncodeOptions::new(0.5);
        options.progressive = false;
        let encoded = encode_dem(&source, 65, 65, &options).unwrap();
        let decoded = decode_dem(&encoded, Some(0.5)).unwrap();
        assert!(!decoded.base_quality);
        checked_max_error(&source, &decoded.values, 0.5).unwrap();
        assert!(base_only_stream(&encoded).is_err());
    }

    #[test]
    fn finite_benchmark_pages_are_marked_for_fast_gpu_reconstruction() {
        let side = 512usize;
        let source: Vec<f32> = (0..side * side)
            .map(|index| {
                let x = (index % side) % 64;
                let y = (index / side) % 64;
                let wave = ((x * 17 + y * 31 + (x ^ y) * 3) % 97) as f32 * 0.03125;
                x as f32 * 0.125 + y as f32 * 0.0625 + wave
            })
            .collect();
        let mut options = EncodeOptions::new(0.125);
        options.progressive = false;
        let encoded = encode_dem(&source, side as u32, side as u32, &options).unwrap();
        let (_, entries) = parse_prefix(&encoded).unwrap();
        assert_eq!(entries.len(), 64);
        assert!(entries.iter().all(PageIndexEntry::gpu_fast));
        let direct_pages = entries.iter().filter(|entry| entry.gpu_direct()).count();
        assert_eq!(
            direct_pages,
            entries.len(),
            "direct pages={direct_pages}, predictors={:?}",
            entries
                .iter()
                .map(|entry| entry.predictor_id)
                .collect::<Vec<_>>()
        );
    }
}
