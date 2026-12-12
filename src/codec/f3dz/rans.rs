//! Integer-only, byte-aligned, two-lane rANS.

use crate::core::error::OrError as _;
use super::format::{get_u16, get_u32, put_len_u32, put_u16, put_u32, require_len};
use super::{F3dzError, F3dzResult};

pub const SCALE_BITS: u32 = 12;
pub const SCALE: u32 = 1 << SCALE_BITS;
pub(crate) const RANS_L: u32 = 1 << 23;
const LAYER_MAGIC: [u8; 4] = *b"RAN2";
const LAYER_VERSION: u16 = 1;
const LAYER_HEADER_LEN: usize = 32;
const TABLE_SPARSE: u8 = 0;
const TABLE_BITMAP_12: u8 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RansEncoded {
    pub decoded_len: u32,
    pub states: [u32; 2],
    pub frequencies: [u16; 256],
    pub lanes: [Vec<u8>; 2],
}

impl RansEncoded {
    pub fn encode(data: &[u8]) -> F3dzResult<Self> {
        reject_if!(
            data.is_empty() => F3dzError::argument("rANS layer cannot be empty")
        );
        let frequencies = normalize_frequencies(data)?;
        let cumulative = cumulative(&frequencies)?;
        let mut states = [RANS_L; 2];
        let mut reversed = [Vec::new(), Vec::new()];
        for index in (0..data.len()).rev() {
            let lane = index & 1;
            let symbol = data[index] as usize;
            let frequency = u32::from(frequencies[symbol]);
            let start = cumulative[symbol];
            let threshold = ((RANS_L >> SCALE_BITS) << 8)
                .checked_mul(frequency)
                .or_message(F3dzError::InvalidArgument, "rANS renormalization overflow")?;
            while states[lane] >= threshold {
                reversed[lane].push(states[lane] as u8);
                states[lane] >>= 8;
            }
            states[lane] =
                ((states[lane] / frequency) << SCALE_BITS) + (states[lane] % frequency) + start;
        }
        reversed[0].reverse();
        reversed[1].reverse();
        Ok(Self {
            decoded_len: u32::try_from(data.len())
                .or_message(F3dzError::InvalidArgument, "rANS layer exceeds u32 length")?,
            states,
            frequencies,
            lanes: reversed,
        })
    }

    pub fn decode(&self) -> F3dzResult<Vec<u8>> {
        validate_frequencies(&self.frequencies)?;
        reject_if!(self.states.iter().any(|&state| state < RANS_L) =>
            F3dzError::argument("rANS initial state is below normalization lower bound"));
        let cumulative = cumulative(&self.frequencies)?;
        let mut lookup = [0u8; SCALE as usize];
        for symbol in 0..256 {
            let start = cumulative[symbol] as usize;
            let end = start + usize::from(self.frequencies[symbol]);
            for slot in &mut lookup[start..end] {
                *slot = symbol as u8;
            }
        }
        let mut states = self.states;
        let mut positions = [0usize; 2];
        let mut out = Vec::with_capacity(self.decoded_len as usize);
        for index in 0..self.decoded_len as usize {
            let lane = index & 1;
            let slot = states[lane] & (SCALE - 1);
            let symbol = lookup[slot as usize] as usize;
            let frequency = u32::from(self.frequencies[symbol]);
            reject_if!(frequency == 0 =>
                F3dzError::argument("rANS state selected a zero-frequency symbol"));
            states[lane] = frequency
                .checked_mul(states[lane] >> SCALE_BITS)
                .and_then(|value| value.checked_add(slot))
                .and_then(|value| value.checked_sub(cumulative[symbol]))
                .ok_or_else(|| {
                    F3dzError::argument(format_args!("rANS state arithmetic overflow in lane {lane}"))
                })?;
            while states[lane] < RANS_L {
                let byte = *self.lanes[lane].get(positions[lane]).ok_or_else(|| {
                    F3dzError::InvalidArgument(format!(
                        "rANS lane {lane} ended before normalization completed"
                    ))
                })?;
                positions[lane] += 1;
                states[lane] = (states[lane] << 8) | u32::from(byte);
            }
            out.push(symbol as u8);
        }
        reject_if! {
            via F3dzError::InvalidArgument;
            positions[0] != self.lanes[0].len() || positions[1] != self.lanes[1].len() =>
                "rANS layer contains trailing renormalization bytes".to_string(),
            states != [RANS_L; 2] =>
                "rANS terminal states do not match the canonical lower bound".to_string(),
        }
        Ok(out)
    }

    pub fn to_bytes(&self) -> F3dzResult<Vec<u8>> {
        validate_frequencies(&self.frequencies)?;
        let nonzero = self.frequencies.iter().filter(|&&value| value != 0).count();
        let mut out = vec![0u8; LAYER_HEADER_LEN];
        out[0..4].copy_from_slice(&LAYER_MAGIC);
        put_u16(&mut out, 4, LAYER_VERSION);
        out[6] = SCALE_BITS as u8;
        let table_mode = canonical_table_mode(nonzero);
        out[7] = table_mode;
        put_u16(
            &mut out,
            8,
            u16::try_from(nonzero).expect("frequency alphabet has at most 256 symbols"),
        );
        put_u32(&mut out, 12, self.decoded_len);
        put_u32(&mut out, 16, self.states[0]);
        put_u32(&mut out, 20, self.states[1]);
        repeat_calls! { run [function put_len_u32; before (&mut out) then (?)];
            (24, self.lanes[0].len(), "rANS lane 0 exceeds u32 length"),
            (28, self.lanes[1].len(), "rANS lane 1 exceeds u32 length"),
        };
        if table_mode == TABLE_SPARSE {
            for (symbol, &frequency) in self.frequencies.iter().enumerate() {
                if frequency != 0 {
                    out.push(symbol as u8);
                    out.extend_from_slice(&frequency.to_le_bytes());
                }
            }
        } else {
            let mut bitmap = [0u8; 32];
            let mut packed_frequencies = Vec::with_capacity((nonzero * 12).div_ceil(8));
            for (symbol, &frequency) in self.frequencies.iter().enumerate() {
                apply_if!(frequency != 0 => bitmap[symbol / 8] |= 1 << (symbol % 8))
            }
            pack_12bit_frequencies(&self.frequencies, &mut packed_frequencies);
            extend_slices!(out; &bitmap, &packed_frequencies);
        }
        extend_slices!(out; &self.lanes[0], &self.lanes[1]);
        Ok(out)
    }

    pub fn from_bytes(data: &[u8]) -> F3dzResult<(Self, usize)> {
        require_len(data, LAYER_HEADER_LEN)?;
        reject_if!(data[0..4] != LAYER_MAGIC =>
            F3dzError::argument("rANS layer magic must be RAN2"));
        let version = get_u16(data, 4);
        reject_if! {
            via F3dzError::InvalidArgument;
            version != LAYER_VERSION => format!("unsupported rANS layer version {version}"),
            data[6] != SCALE_BITS as u8
                || !matches!(data[7], TABLE_SPARSE | TABLE_BITMAP_12)
                || get_u16(data, 10) != 0 =>
                "invalid rANS scale/reserved fields".to_string(),
        }
        let nonzero = usize::from(get_u16(data, 8));
        reject_if! {
            via F3dzError::InvalidArgument;
            !(1..=256).contains(&nonzero) => "rANS table must contain 1..=256 symbols".to_string(),
            get_u32(data, 12) == 0 => "rANS decoded length must be non-zero".to_string(),
        }
        let table_mode = data[7];
        reject_if!(table_mode != canonical_table_mode(nonzero) =>
            F3dzError::argument("rANS frequency table is not in its canonical compact mode"));
        let mut frequencies = [0u16; 256];
        let mut offset = LAYER_HEADER_LEN;
        if table_mode == TABLE_SPARSE {
            let table_end = LAYER_HEADER_LEN
                .checked_add(nonzero * 3)
                .ok_or_else(|| F3dzError::argument("rANS table overflow"))?;
            require_len(data, table_end)?;
            let mut previous = None;
            for _ in 0..nonzero {
                let symbol = data[offset];
                reject_if!(previous.is_some_and(|previous| symbol <= previous) =>
                    F3dzError::argument("rANS sparse symbols must be strictly increasing"));
                let frequency = get_u16(data, offset + 1);
                reject_if!(frequency == 0 =>
                    F3dzError::argument("rANS sparse table contains a zero frequency"));
                frequencies[symbol as usize] = frequency;
                previous = Some(symbol);
                offset += 3;
            }
        } else {
            let bitmap_end = offset + 32;
            let packed_len = (nonzero * 12).div_ceil(8);
            let table_end = bitmap_end.checked_add(packed_len)
                .or_message(F3dzError::InvalidArgument, "rANS table overflow")?;
            require_len(data, table_end)?;
            let bitmap = &data[offset..bitmap_end];
            reject_if! {
                bitmap
                    .iter()
                    .map(|byte| byte.count_ones() as usize)
                    .sum::<usize>()
                    != nonzero =>
                        F3dzError::argument("rANS bitmap symbol count disagrees with its header"),
            }
            let decoded = unpack_12bit_frequencies(&data[bitmap_end..table_end], nonzero)?;
            let mut frequency_index = 0usize;
            for symbol in 0..256 {
                if bitmap[symbol / 8] & (1 << (symbol % 8)) != 0 {
                    frequencies[symbol] = decoded[frequency_index];
                    frequency_index += 1;
                }
            }
            offset = table_end;
        }
        validate_frequencies(&frequencies)?;
        let lane0_len = get_u32(data, 24) as usize;
        let lane1_len = get_u32(data, 28) as usize;
        let lane0_end = offset.checked_add(lane0_len)
            .or_message(F3dzError::InvalidArgument, "rANS lane 0 overflow")?;
        let end = lane0_end.checked_add(lane1_len)
            .or_message(F3dzError::InvalidArgument, "rANS lane 1 overflow")?;
        require_len(data, end)?;
        Ok((
            Self {
                decoded_len: get_u32(data, 12),
                states: [get_u32(data, 16), get_u32(data, 20)],
                frequencies,
                lanes: [
                    data[offset..lane0_end].to_vec(),
                    data[lane0_end..end].to_vec(),
                ],
            },
            end,
        ))
    }
}

fn canonical_table_mode(nonzero: usize) -> u8 {
    let sparse_bytes = nonzero * 3;
    let bitmap_bytes = 32 + (nonzero * 12).div_ceil(8);
    select_value!(bitmap_bytes < sparse_bytes => TABLE_BITMAP_12; otherwise TABLE_SPARSE)
}

fn pack_12bit_frequencies(frequencies: &[u16; 256], out: &mut Vec<u8>) {
    let mut bits = 0u32;
    let mut bit_count = 0u32;
    for &frequency in frequencies.iter().filter(|&&frequency| frequency != 0) {
        bits |= u32::from(frequency - 1) << bit_count;
        bit_count += 12;
        while bit_count >= 8 {
            out.push(bits as u8);
            bits >>= 8;
            bit_count -= 8;
        }
    }
    apply_if!(bit_count != 0 => out.push(bits as u8))
}

fn unpack_12bit_frequencies(data: &[u8], count: usize) -> F3dzResult<Vec<u16>> {
    let mut frequencies = Vec::with_capacity(count);
    let mut bits = 0u32;
    let mut bit_count = 0u32;
    let mut cursor = 0usize;
    for _ in 0..count {
        while bit_count < 12 {
            bits |= u32::from(data[cursor]) << bit_count;
            cursor += 1;
            bit_count += 8;
        }
        frequencies.push(((bits & 0x0fff) + 1) as u16);
        bits >>= 12;
        bit_count -= 12;
    }
    reject_if!(cursor != data.len() || bits != 0 =>
        F3dzError::argument("rANS 12-bit frequency table has non-zero padding"));
    Ok(frequencies)
}

fn normalize_frequencies(data: &[u8]) -> F3dzResult<[u16; 256]> {
    let mut counts = [0u64; 256];
    for &symbol in data {
        counts[symbol as usize] += 1;
    }
    let total = data.len() as u64;
    let mut frequencies = [0u16; 256];
    let mut remainders = [0u64; 256];
    let mut sum = 0u32;
    for symbol in 0..256 {
        continue_if!(counts[symbol] == 0);
        let scaled = counts[symbol] * u64::from(SCALE);
        let frequency = (scaled / total).max(1);
        frequencies[symbol] = u16::try_from(frequency)
            .or_message(F3dzError::InvalidArgument, "normalized frequency exceeds u16")?;
        remainders[symbol] = scaled % total;
        sum += frequency as u32;
    }
    while sum < SCALE {
        let symbol = (0..256)
            .filter(|&symbol| counts[symbol] != 0)
            .max_by_key(|&symbol| (remainders[symbol], counts[symbol], 255 - symbol))
            .expect("non-empty data has at least one symbol");
        frequencies[symbol] += 1;
        remainders[symbol] = 0;
        sum += 1;
    }
    while sum > SCALE {
        let symbol = (0..256)
            .filter(|&symbol| frequencies[symbol] > 1)
            .max_by_key(|&symbol| (frequencies[symbol], counts[symbol], 255 - symbol))
            .or_message(
                F3dzError::InvalidArgument,
                "too many nonzero symbols for 12-bit rANS table",
            )?;
        frequencies[symbol] -= 1;
        sum -= 1;
    }
    validate_frequencies(&frequencies)?;
    Ok(frequencies)
}

fn cumulative(frequencies: &[u16; 256]) -> F3dzResult<[u32; 256]> {
    validate_frequencies(frequencies)?;
    let mut cumulative = [0u32; 256];
    let mut sum = 0u32;
    for symbol in 0..256 {
        cumulative[symbol] = sum;
        sum += u32::from(frequencies[symbol]);
    }
    Ok(cumulative)
}

fn validate_frequencies(frequencies: &[u16; 256]) -> F3dzResult<()> {
    let sum: u32 = frequencies.iter().map(|&value| u32::from(value)).sum();
    reject_if!(sum != SCALE =>
        F3dzError::InvalidArgument(format!("rANS frequencies sum to {sum}, expected {SCALE}")));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_bytes(length: usize) -> Vec<u8> {
        let mut state = 0x1234_5678u32;
        (0..length)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                match state % 100 {
                    0..=69 => 0,
                    70..=89 => 1,
                    90..=96 => 2,
                    _ => 3,
                }
            })
            .collect()
    }

    #[test]
    fn two_lane_rans_round_trips_one_million_symbols() {
        let source = synthetic_bytes(1_000_000);
        let encoded = RansEncoded::encode(&source).unwrap();
        assert_eq!(encoded.decode().unwrap(), source);
        let serialized = encoded.to_bytes().unwrap();
        let (parsed, consumed) = RansEncoded::from_bytes(&serialized).unwrap();
        assert_eq!(consumed, serialized.len());
        assert_eq!(parsed.decode().unwrap(), source);
    }

    #[test]
    fn payload_bitrate_is_within_one_percent_of_normalized_entropy() {
        let source = synthetic_bytes(1_000_000);
        let encoded = RansEncoded::encode(&source).unwrap();
        let entropy: f64 = encoded
            .frequencies
            .iter()
            .filter(|&&frequency| frequency != 0)
            .map(|&frequency| {
                let probability = f64::from(frequency) / f64::from(SCALE);
                -probability * probability.log2()
            })
            .sum();
        let payload_bits = ((encoded.lanes[0].len() + encoded.lanes[1].len() + 8) * 8) as f64;
        let bitrate = payload_bits / source.len() as f64;
        assert!(
            (bitrate - entropy).abs() / entropy <= 0.01,
            "bitrate={bitrate} entropy={entropy}"
        );
    }

    #[test]
    fn corrupt_lane_fails_closed() {
        let source = synthetic_bytes(4096);
        let mut encoded = RansEncoded::encode(&source).unwrap();
        encoded.lanes[0].pop();
        assert!(encoded.decode().is_err());
    }

    #[test]
    fn compact_bitmap_frequency_table_round_trips_large_alphabet() {
        let source: Vec<u8> = (0..65_536).map(|index| (index % 97) as u8).collect();
        let encoded = RansEncoded::encode(&source).unwrap();
        let serialized = encoded.to_bytes().unwrap();
        assert_eq!(serialized[7], TABLE_BITMAP_12);
        let (parsed, consumed) = RansEncoded::from_bytes(&serialized).unwrap();
        assert_eq!(consumed, serialized.len());
        assert_eq!(parsed.decode().unwrap(), source);
    }
}
