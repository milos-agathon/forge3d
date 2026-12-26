//! Plan small edits against a parsed v2 index. Other layouts keep the full
//! publication path. No new index format or offset table is persisted.

use super::{json_bytes, ContentStore, PackedIndex, PackedRecord, PACKED_INDEX_SCHEMA};
use std::fs::OpenOptions;
use std::io::{Error, ErrorKind, Read, Result, Seek, SeekFrom, Write};
use std::ops::Range;

#[derive(Default)]
pub(super) struct Snapshot {
    pub(super) index: PackedIndex,
    pub(super) raw: Vec<u8>,
}

impl Snapshot {
    fn can_append(&self) -> bool {
        // The normal parser has already validated the full index. Check
        // that the entries object consumes the entire tail as well. Two
        // closing braces could instead belong to an unknown trailing field.
        let prefix = format!(r#"{{"schema":"{PACKED_INDEX_SCHEMA}","entries":"#);
        self.raw
            .strip_prefix(prefix.as_bytes())
            .and_then(|tail| tail.strip_suffix(b"}"))
            .is_some_and(|map| {
                map.starts_with(b"{")
                    && map.ends_with(b"}")
                    && serde_json::from_slice::<serde::de::IgnoredAny>(map).is_ok()
            })
    }

    pub(super) fn insert(mut self, name: String, record: PackedRecord, room: u64) -> Result<Edit> {
        if !self.index.entries.contains_key(&name) && self.can_append() {
            let at = self.raw.len() - 2;
            let mut next = Vec::new();
            if !self.index.entries.is_empty() {
                next.push(b',');
            }
            next.extend(json_bytes(&name)?);
            next.push(b':');
            next.extend(json_bytes(&record)?);
            next.extend_from_slice(b"}}");
            // A full serialization can shrink whitespace or old optional
            // fields. Give it a chance before evicting any resident entry.
            if (next.len() - 2) as u64 <= room {
                return Ok(Edit::patch(&self.raw, at..at + 2, next));
            }
        }
        self.index.entries.insert(name, record);
        Ok(Edit::Replace {
            old_len: self.raw.len() as u64,
            next: json_bytes(&self.index)?,
        })
    }

    pub(super) fn touch(self) -> Result<Edit> {
        let next = json_bytes(&self.index)?;
        if let Some(range) = changed_clock(&self.raw, &next) {
            if range.is_empty() {
                return Ok(Edit::Unchanged);
            }
            let digits = next[range.clone()].to_vec();
            return Ok(Edit::patch(&self.raw, range, digits));
        }
        Ok(Edit::Replace {
            old_len: self.raw.len() as u64,
            next,
        })
    }
}

// Compare every byte outside the access clock, including bytes after the
// last changed digit. A noncanonical order or a wider clock forces a rewrite.
fn changed_clock(old: &[u8], new: &[u8]) -> Option<Range<usize>> {
    if old.len() != new.len() {
        return None;
    }
    const CHUNK: usize = 4096;
    let Some(block) = old
        .chunks(CHUNK)
        .zip(new.chunks(CHUNK))
        .position(|(a, b)| a != b)
    else {
        return Some(0..0);
    };
    let base = block * CHUNK;
    let first = base
        + old[base..]
            .iter()
            .zip(&new[base..])
            .position(|(a, b)| a != b)?;
    let start = old[..first].iter().rposition(|b| !b.is_ascii_digit())? + 1;
    let end = first + old[first..].iter().position(|b| !b.is_ascii_digit())?;
    (end > first
        && old[..start].ends_with(br#""last_access_unix_ms":"#)
        && new[start..end].iter().all(u8::is_ascii_digit)
        && old[end..] == new[end..])
        .then_some(start..end)
}

pub(super) enum Edit {
    Unchanged,
    Replace {
        old_len: u64,
        next: Vec<u8>,
    },
    Patch {
        old_len: u64,
        offset: u64,
        expected: Vec<u8>,
        next: Vec<u8>,
    },
}

impl Edit {
    fn patch(raw: &[u8], range: Range<usize>, next: Vec<u8>) -> Self {
        Self::Patch {
            old_len: raw.len() as u64,
            offset: range.start as u64,
            expected: raw[range].to_vec(),
            next,
        }
    }

    pub(super) fn growth(&self) -> u64 {
        match self {
            Self::Unchanged => 0,
            Self::Replace { old_len, next } => (next.len() as u64).saturating_sub(*old_len),
            Self::Patch { expected, next, .. } => next.len().saturating_sub(expected.len()) as u64,
        }
    }

    pub(super) fn publish(self, store: &ContentStore, operation: &'static str) -> Result<()> {
        let path = store.root.join(ContentStore::INDEX);
        let growth = self.growth();
        match self {
            Self::Unchanged => Ok(()),
            Self::Replace { next, .. } => store.write_file(&path, &next, operation),
            Self::Patch {
                old_len,
                offset,
                expected,
                next,
            } => {
                store.checkpoint(operation, true, growth)?;
                let mut file = OpenOptions::new().read(true).write(true).open(path)?;
                let mut actual = vec![0; expected.len()];
                file.seek(SeekFrom::Start(offset))?;
                file.read_exact(&mut actual)?;
                if actual != expected || file.metadata()?.len() != old_len {
                    return Err(Error::new(
                        ErrorKind::InvalidData,
                        "packed index changed during update",
                    ));
                }
                file.seek(SeekFrom::Start(offset))?;
                file.write_all(&next)?;
                drop(file);
                store.checkpoint(operation, false, 0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_single_equal_width_clock_can_be_patched() {
        let marker = br#""last_access_unix_ms":"#;
        for start in [32, 4092, 4096, 8_191] {
            let mut old = vec![b' '; start - marker.len()];
            old.extend_from_slice(marker);
            old.extend_from_slice(b"1700000000000,\"other\":42}");
            let mut new = old.clone();
            assert_eq!(changed_clock(&old, &new), Some(0..0));
            new[start + 12] = b'9';
            assert_eq!(changed_clock(&old, &new), Some(start..start + 13));
            new[start] = b'2';
            assert_eq!(changed_clock(&old, &new), Some(start..start + 13));
            new[start + 2] = b'.';
            assert!(changed_clock(&old, &new).is_none());
            new[start + 2] = b'0';
            new[start + 15] = b'X';
            assert!(changed_clock(&old, &new).is_none());
            assert!(changed_clock(&old, &old[..old.len() - 1]).is_none());
        }
    }
}
