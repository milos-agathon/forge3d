//! Bounded, self-verifying filesystem content store.

mod index_edit;
mod lock;

use super::key::{
    reconstruct_pass_key, sha256, EngineFingerprint, InputKey, PassKey, PassKeyMaterial,
};
use index_edit::Snapshot;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    io::{Error, ErrorKind, Read, Result, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};
use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{SystemTime, UNIX_EPOCH},
};

const ACCESS_LOG: &str = "access.log";
const PACKED_INDEX_SCHEMA: &str = "forge3d.anamnesis.packed-index/2";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum KeyDerivation {
    Pass { material: PassKeyMaterial },
    Leaf { content_sha256: PassKey },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoreMetadata {
    pub schema: String,
    pub key: PassKey,
    pub pass_label: String,
    pub input_keys: Vec<InputKey>,
    pub byte_length: u64,
    pub creation_engine_fingerprint: EngineFingerprint,
    pub self_hash: PassKey,
    pub created_unix_ms: u64,
    pub last_access_unix_ms: u64,
    pub derivation: KeyDerivation,
    #[serde(default)]
    pub frame: Option<i64>,
    #[serde(default)]
    pub measured_wall_ms: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VerifyReport {
    pub valid: usize,
    pub quarantined: usize,
    pub bytes_checked: u64,
}

#[derive(Clone, Debug)]
pub struct ContentStore {
    root: PathBuf,
    max_bytes: u64,
    verify_reads: bool,
    admission_cleanup_bytes: Arc<AtomicU64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PackedRecord {
    offset: u64,
    length: u64,
    metadata: StoreMetadata,
}

settings_with_defaults! {
    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct PackedIndex {
        schema: String = PACKED_INDEX_SCHEMA.into(),
        entries: BTreeMap<String, PackedRecord> = BTreeMap::new(),
    }
}

impl PackedIndex {
    fn parse(bytes: &[u8]) -> Result<Self> {
        let index: Self = serde_json::from_slice(bytes)
            .map_err(|error| Error::new(ErrorKind::InvalidData, error))?;
        reject_if!(index.schema != PACKED_INDEX_SCHEMA =>
            Error::new(ErrorKind::InvalidData, "unsupported packed index"));
        Ok(index)
    }
}

/// Immutable packed bytes parsed ahead of a frozen read set. Construction
/// performs no entry verification; required keys are verified on demand.
#[derive(Debug)]
pub(crate) struct PackedReadSnapshot {
    index: PackedIndex,
}

impl PackedReadSnapshot {
    pub(crate) fn from_index(index: &[u8]) -> Result<Self> {
        Ok(Self {
            index: PackedIndex::parse(index)?,
        })
    }

    pub(crate) fn verify<'a>(
        &self,
        keys: &[PassKey],
        data: &'a [u8],
    ) -> Vec<(String, Option<&'a [u8]>)> {
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(4);
        return_if!(keys.len() < 256 || workers == 1 => self.verify_chunk(keys, data));
        // The caller has frozen this read set. Every chunk uses the same
        // integrity predicate over immutable owned bytes, and all workers
        // join before returning. Keep small reads and thread-spawn failures
        // on the serial path, without dropping or trusting any requested key.
        std::thread::scope(|scope| {
            let chunks: Vec<_> = keys.chunks(keys.len().div_ceil(workers)).collect();
            let pending: Vec<_> =
                crate::util::map_collect(chunks[..chunks.len() - 1].iter(), |chunk| {
                    let chunk = *chunk;
                    let handle = std::thread::Builder::new()
                        .spawn_scoped(scope, move || self.verify_chunk(chunk, data))
                        .ok();
                    (handle, chunk)
                });
            let last = self.verify_chunk(chunks[chunks.len() - 1], data);
            let mut verified = Vec::with_capacity(keys.len());
            for (handle, chunk) in pending {
                verified.extend(match handle {
                    Some(handle) => handle.join().expect("packed verification worker panicked"),
                    None => self.verify_chunk(chunk, data),
                });
            }
            verified.extend(last);
            verified
        })
    }

    fn verify_chunk<'a>(
        &self,
        keys: &[PassKey],
        data: &'a [u8],
    ) -> Vec<(String, Option<&'a [u8]>)> {
        crate::util::filter_map_collect(keys.iter(), |key| {
            let name = key.to_hex();
            self.index.entries.get(&name).map(|record| {
                let blob = ContentStore::slice(record, data)
                    .filter(|blob| metadata_is_valid(&record.metadata, *key, blob));
                (name, blob)
            })
        })
    }
}

impl ContentStore {
    const DATA: &'static str = "data.v2.bin";
    const INDEX: &'static str = "index.v2.json";

    pub fn new(root: impl Into<PathBuf>, max_bytes: u64, verify_reads: bool) -> Result<Self> {
        reject_if!(max_bytes == 0 => bound_error());
        let store = Self {
            root: root.into(),
            max_bytes,
            verify_reads,
            admission_cleanup_bytes: Arc::new(AtomicU64::new(0)),
        };
        if !store.root.try_exists()? {
            reject_if! {
                directory_bytes(store.root.parent().unwrap_or(Path::new(".")))?.saturating_mul(2)
                    > max_bytes => bound_error(),
            }
            fs::create_dir_all(&store.root)?;
        }
        let _guard = lock::acquire(&store.root)?;
        store.admit()?;
        let quarantine = store.root.join("quarantine");
        if !quarantine.try_exists()? {
            let growth = select_value!(cfg!(windows) && tree_bytes(&store.root)? == 0 =>
                0; otherwise directory_bytes(&store.root)? + index_bytes(&store.root)?);
            store.reserve(growth, None)?;
            store.checkpoint("quarantine directory", true, 0)?;
            fs::create_dir(quarantine)?;
            store.checkpoint("quarantine directory", false, 0)?;
        }
        Ok(store)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn admission_cleanup_bytes(&self) -> u64 {
        self.admission_cleanup_bytes.load(Ordering::Relaxed)
    }

    fn read_index(&self, quarantine_invalid: bool) -> Result<Option<PackedIndex>> {
        Ok(self.read_snapshot(quarantine_invalid)?.map(|s| s.index))
    }

    // Missing both files is an empty store. A partial pair or invalid schema
    // is a miss, with quarantine on mutating lookups only.
    fn read_snapshot(&self, quarantine_invalid: bool) -> Result<Option<Snapshot>> {
        let data_path = self.root.join(Self::DATA);
        let bytes = match fs::read(self.root.join(Self::INDEX)) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                if !data_path.try_exists()? {
                    return Ok(Some(Snapshot::default()));
                }
                Vec::new()
            }
            Err(error) => return Err(error),
        };
        if let Ok(index) = PackedIndex::parse(&bytes) {
            if data_path.try_exists()? {
                return Ok(Some(Snapshot { index, raw: bytes }));
            }
        }
        if quarantine_invalid {
            self.quarantine_index(&bytes)?;
        }
        Ok(None)
    }

    fn quarantine_index(&self, raw: &[u8]) -> Result<()> {
        self.invalidate_manifest()?;
        for name in [Self::INDEX, Self::DATA] {
            match fs::remove_file(self.root.join(name)) {
                Ok(()) => (),
                Err(error) if error.kind() == ErrorKind::NotFound => (),
                Err(error) => return Err(error),
            }
        }
        let mut packet = b"ANAMNESIS invalid packed index\n".to_vec();
        packet.extend_from_slice(raw);
        self.write_quarantine_packet(&packet, None)
    }

    fn read_payload(&self) -> Result<Vec<u8>> {
        let data = fs::read(self.root.join(Self::DATA))?;
        #[cfg(test)]
        PAYLOAD_READ_BYTES.with(|count| count.set(count.get() + data.len()));
        Ok(data)
    }

    fn load(&self) -> Result<(PackedIndex, Vec<u8>)> {
        let index = self.read_index(false)?.unwrap_or_default();
        let data = match self.read_payload() {
            Err(error) if error.kind() == ErrorKind::NotFound && index.entries.is_empty() => {
                Vec::new()
            }
            other => other?,
        };
        Ok((index, data))
    }

    fn read_verified(&self, key: PassKey, record: &PackedRecord) -> Result<Option<Vec<u8>>> {
        let mut file = fs::File::open(self.root.join(Self::DATA))?;
        let file_len = file.metadata()?.len();
        // Check the untrusted index against this open file before allocating,
        // including zero-length records whose offset lies beyond EOF.
        if record.length != record.metadata.byte_length
            || record.offset > file_len
            || record.length > file_len - record.offset
        {
            return Ok(None);
        }
        let length = usize::try_from(record.length).map_err(Error::other)?;
        file.seek(SeekFrom::Start(record.offset))?;
        let mut blob = Vec::new();
        blob.try_reserve_exact(length).map_err(Error::other)?;
        blob.resize(length, 0);
        file.read_exact(&mut blob)?;
        #[cfg(test)]
        PAYLOAD_READ_BYTES.with(|count| count.set(count.get() + blob.len()));
        // Integrity is unconditional, including when verify_reads=false.
        let _ = self.verify_reads;
        Ok(metadata_is_valid(&record.metadata, key, &blob).then_some(blob))
    }

    fn slice<'a>(record: &PackedRecord, data: &'a [u8]) -> Option<&'a [u8]> {
        let start = usize::try_from(record.offset).ok()?;
        let end = usize::try_from(record.offset.checked_add(record.length)?).ok()?;
        data.get(start..end)
    }

    fn compact_layout(index: &PackedIndex, data: &[u8]) -> (PackedIndex, usize) {
        let mut size = 0;
        let mut rewritten = index.clone();
        for record in rewritten.entries.values_mut() {
            let blob = Self::slice(record, data).unwrap_or_default();
            record.offset = size as u64;
            record.length = blob.len() as u64;
            size += blob.len();
        }
        (rewritten, size)
    }

    fn compact(index: &PackedIndex, data: &[u8]) -> (PackedIndex, Vec<u8>) {
        let (rewritten, size) = Self::compact_layout(index, data);
        let mut packed = Vec::with_capacity(size);
        for record in index.entries.values() {
            packed.extend_from_slice(Self::slice(record, data).unwrap_or_default());
        }
        #[cfg(test)]
        COMPACTED_BYTES.with(|count| count.set(count.get() + packed.len()));
        (rewritten, packed)
    }

    fn publish(&self, index: &PackedIndex, data: &[u8]) -> Result<()> {
        let encoded = json_bytes(index)?;
        let mut base = tree_bytes(&self.root)?;
        let mut creation = 0u64;
        for name in [Self::DATA, Self::INDEX] {
            match self.root.join(name).metadata() {
                Ok(meta) => base = base.saturating_sub(meta.len()),
                Err(error) if error.kind() == ErrorKind::NotFound => {
                    creation += index_bytes(&self.root)?
                }
                Err(error) => return Err(error),
            }
        }
        reject_if! {
            base
                .saturating_add(creation)
                .saturating_add(data.len() as u64)
                .saturating_add(encoded.len() as u64)
                > self.max_bytes => bound_error(),
        }
        // Invalidate the index before relocating bytes. A torn publication is
        // a miss, never an entry whose unverified bytes can be served. Shrink
        // first so admission cleanup has removed its excess before any write.
        for name in [Self::INDEX, Self::DATA] {
            let path = self.root.join(name);
            apply_if!(path.try_exists()? =>
                fs::OpenOptions::new().write(true).open(path)?.set_len(0)?);
        }
        self.write_file(&self.root.join(Self::DATA), data, "payload")?;
        self.write_file(&self.root.join(Self::INDEX), &encoded, "packed index")
    }

    pub fn put(
        &self,
        key: PassKey,
        blob: &[u8],
        derivation: PassKeyMaterial,
    ) -> Result<StoreMetadata> {
        self.put_measured(key, blob, derivation, None, 0.0)
    }

    pub fn put_measured(
        &self,
        key: PassKey,
        blob: &[u8],
        derivation: PassKeyMaterial,
        frame: Option<i64>,
        measured_wall_ms: f64,
    ) -> Result<StoreMetadata> {
        self.put_derivation(
            key,
            blob,
            derivation.label.clone(),
            derivation.input_keys.clone(),
            KeyDerivation::Pass {
                material: derivation,
            },
            frame,
            measured_wall_ms,
        )
    }

    pub fn put_leaf(
        &self,
        key: PassKey,
        blob: &[u8],
        label: impl Into<String>,
    ) -> Result<StoreMetadata> {
        reject_if!(super::key::leaf_key(blob) != key =>
            Error::new(ErrorKind::InvalidInput, "ANAMNESIS leaf key does not match leaf content"));
        self.put_derivation(
            key,
            blob,
            label.into(),
            Vec::new(),
            KeyDerivation::Leaf {
                content_sha256: sha256(blob),
            },
            None,
            0.0,
        )
    }

    fn put_derivation(
        &self,
        key: PassKey,
        blob: &[u8],
        pass_label: String,
        input_keys: Vec<InputKey>,
        derivation: KeyDerivation,
        frame: Option<i64>,
        measured_wall_ms: f64,
    ) -> Result<StoreMetadata> {
        // Admission can evict records. Keep one lock from there through
        // offset selection, append and publication, including existing hits.
        let _guard = lock::acquire(&self.root)?;
        self.admit()?;
        let name = key.to_hex();
        let mut current = self.read_snapshot(true)?.unwrap_or_default();
        if current.index.entries.contains_key(&name) {
            if let Some((_, meta)) = self.get_entry(key, current)? {
                return Ok(meta);
            }
            // A corrupt entry was quarantined and the surviving bytes moved.
            current = self.read_snapshot(true)?.unwrap_or_default();
        }
        let now = now_ms();
        let self_hash = match &derivation {
            KeyDerivation::Leaf { content_sha256 } => *content_sha256,
            KeyDerivation::Pass { .. } => sha256(blob),
        };
        let metadata = StoreMetadata {
            schema: "forge3d.anamnesis.store/2".into(),
            key,
            pass_label,
            input_keys,
            byte_length: blob.len() as u64,
            creation_engine_fingerprint: EngineFingerprint::current(),
            self_hash,
            created_unix_ms: now,
            last_access_unix_ms: now,
            derivation,
            frame,
            measured_wall_ms: measured_wall_ms.max(0.0),
        };
        loop {
            let data_path = self.root.join(Self::DATA);
            let offset = match data_path.metadata() {
                Ok(meta) => meta.len(),
                Err(err)
                    if err.kind() == ErrorKind::NotFound && current.index.entries.is_empty() =>
                {
                    0
                }
                Err(err) => return Err(err),
            };
            let before = tree_bytes(&self.root)?;
            let room = self
                .max_bytes
                .saturating_sub(before)
                .saturating_sub(blob.len() as u64);
            let edit = current.insert(
                name.clone(),
                PackedRecord {
                    offset,
                    length: blob.len() as u64,
                    metadata: metadata.clone(),
                },
                room,
            )?;
            let mut growth = (blob.len() as u64).saturating_add(edit.growth());
            for name in [Self::DATA, Self::INDEX] {
                apply_if!(!self.root.join(name).try_exists()? => growth += index_bytes(&self.root)?)
            }
            if before.saturating_add(growth) <= self.max_bytes {
                // This append never relocates an existing record. Keep the
                // old index valid until all the new payload bytes exist.
                self.checkpoint("payload", true, blob.len() as u64)?;
                let mut file = fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&data_path)?;
                reject_if!(file.metadata()?.len() != offset =>
                    Error::new(ErrorKind::InvalidData, "packed data changed during append"));
                file.write_all(blob)?;
                drop(file);
                self.checkpoint("payload", false, 0)?;
                edit.publish(self, "packed index")?;
                return Ok(metadata);
            }
            drop(edit);
            self.gc_packed(self.max_bytes.saturating_sub(growth), None, true)?;
            reject_if!(tree_bytes(&self.root)? >= before => bound_error());
            current = self.read_snapshot(true)?.unwrap_or_default();
        }
    }

    pub fn get(&self, key: PassKey) -> Result<Option<(Vec<u8>, StoreMetadata)>> {
        let _guard = lock::acquire(&self.root)?;
        self.admit()?;
        let_or!(Some(index) = self.read_snapshot(true)? => return Ok(None));
        self.get_entry(key, index)
    }

    fn get_entry(
        &self,
        key: PassKey,
        mut current: Snapshot,
    ) -> Result<Option<(Vec<u8>, StoreMetadata)>> {
        let name = key.to_hex();
        let_or!(Some(record) = current.index.entries.get_mut(&name) => return Ok(None));
        let Some(blob) = self.read_verified(key, record)? else {
            drop(current.raw);
            self.quarantine(key, &current.index, &self.read_payload()?)?;
            return Ok(None);
        };
        record.metadata.last_access_unix_ms = now_ms();
        let meta = record.metadata.clone();
        let mut edit = current.touch()?;
        let growth = edit.growth();
        if growth > 0 {
            drop(edit);
            self.reserve(growth, Some(key))?;
            // A wider clock may have forced compaction and relocated the data.
            let_or!(Some(mut latest) = self.read_snapshot(false)? => return Ok(None));
            let_or!(Some(record) = latest.index.entries.get_mut(&name) => return Ok(None));
            record.metadata.last_access_unix_ms = meta.last_access_unix_ms;
            edit = latest.touch()?;
        }
        edit.publish(self, "access metadata")?;
        Ok(Some((blob, meta)))
    }

    pub fn explain(&self, key: PassKey) -> Result<Option<StoreMetadata>> {
        let _guard = lock::acquire(&self.root)?;
        let_or!(Some(index) = self.read_index(false)? => return Ok(None));
        let_or!(Some(record) = index.entries.get(&key.to_hex()) => return Ok(None));
        Ok(self
            .read_verified(key, record)?
            .map(|_| record.metadata.clone()))
    }

    pub fn verify(&self) -> Result<VerifyReport> {
        let _guard = lock::acquire(&self.root)?;
        self.admit()?;
        let Some(index) = self.read_index(true)? else {
            return Ok(VerifyReport {
                quarantined: 1,
                ..VerifyReport::default()
            });
        };
        let mut report = VerifyReport::default();
        return_if!(index.entries.is_empty() => Ok(report));
        let data = self.read_payload()?;
        for (name, record) in &index.entries {
            let_or!(Ok(key) = PassKey::from_hex(name) => continue);
            let blob = Self::slice(record, &data);
            report.bytes_checked += blob.map_or(0, |bytes| bytes.len()) as u64;
            if blob
                .map(|bytes| metadata_is_valid(&record.metadata, key, bytes))
                .unwrap_or(false)
            {
                report.valid += 1;
            } else {
                let (current, bytes) = self.load()?;
                self.quarantine(key, &current, &bytes)?;
                report.quarantined += 1;
            }
        }
        Ok(report)
    }

    pub fn gc(&self, max_bytes: u64) -> Result<u64> {
        let _guard = lock::acquire(&self.root)?;
        self.admit()?;
        self.gc_packed(max_bytes, None, false)
    }

    fn gc_packed(&self, target: u64, protected: Option<PassKey>, keep_files: bool) -> Result<u64> {
        let before = tree_bytes(&self.root)?;
        return_if!(before <= target => Ok(0));
        let (mut index, data) = self.load()?;
        let clocks = self.access_times()?;
        let mut order: Vec<_> = crate::util::map_collect(index.entries.iter(), |(name, record)| {
            (
                record.metadata.last_access_unix_ms.max(
                    clocks
                        .get(&record.metadata.key)
                        .copied()
                        .unwrap_or_default(),
                ),
                name.clone(),
            )
        });
        order.sort();
        let file_size = |name| {
            self.root
                .join(name)
                .metadata()
                .map(|m| m.len())
                .unwrap_or(0)
        };
        let mut base = before
            .saturating_sub(file_size(Self::DATA))
            .saturating_sub(file_size(Self::INDEX));
        // A payload that cannot fit needs no index serialization. Near the
        // limit, account for the exact size of the rebased JSON offsets.
        // Only materialize the surviving payload once, after planning.
        let payload_len =
            |record: &PackedRecord| Self::slice(record, &data).unwrap_or_default().len() as u64;
        let mut remaining = index.entries.values().map(payload_len).sum::<u64>();
        let protected = protected.map(|key| key.to_hex());
        for (_, name) in order {
            if base + remaining <= target {
                let (layout, _) = Self::compact_layout(&index, &data);
                break_if!(base + remaining + json_bytes(&layout)?.len() as u64 <= target);
            }
            continue_if!(protected.as_ref() == Some(&name));
            if let Some(record) = index.entries.remove(&name) {
                remaining -= payload_len(&record);
            }
        }
        // Old schemas, quarantine and staging remain part of the complete bound.
        let mut extras = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            apply_if!(entry.path().is_dir() && entry.file_name().len() == 2 =>
                extras.push(entry.path()));
        }
        if self.root.join("quarantine").try_exists()? {
            extras.extend(
                fs::read_dir(self.root.join("quarantine"))?
                    .map(|e| e.map(|e| e.path()))
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        extras.sort_by_key(|path| path.metadata().and_then(|m| m.modified()).ok());
        let (compacted, packed) = Self::compact(&index, &data);
        let packed_size = packed.len() as u64 + json_bytes(&compacted)?.len() as u64;
        for path in extras {
            break_if!(base + packed_size <= target);
            let size = tree_bytes(&path)?;
            self.invalidate_manifest()?;
            apply_if!(path.is_dir() => fs::remove_dir_all(path)?; otherwise fs::remove_file(path)?);
            base = base.saturating_sub(size);
        }
        self.invalidate_manifest()?;
        if index.entries.is_empty() && !keep_files {
            for name in [Self::INDEX, Self::DATA] {
                match fs::remove_file(self.root.join(name)) {
                    Ok(()) => (),
                    Err(e) if e.kind() == ErrorKind::NotFound => (),
                    Err(e) => return Err(e),
                }
            }
        } else {
            self.publish(&compacted, &packed)?;
        }
        Ok(before.saturating_sub(tree_bytes(&self.root)?))
    }

    fn admit(&self) -> Result<()> {
        let actual = tree_bytes(&self.root)?;
        if actual > self.max_bytes {
            let excess = actual - self.max_bytes;
            self.admission_cleanup_bytes
                .fetch_add(excess, Ordering::Relaxed);
            eprintln!("ANAMNESIS admission_cleanup starting_excess_bytes={excess}");
            self.gc_packed(self.max_bytes, None, false)?;
        }
        reject_if!(tree_bytes(&self.root)? > self.max_bytes => bound_error());
        Ok(())
    }

    fn reserve(&self, additional: u64, protected: Option<PassKey>) -> Result<()> {
        self.admit()?;
        apply_if!(tree_bytes(&self.root)?.saturating_add(additional) > self.max_bytes =>
            self.gc_packed(self.max_bytes.saturating_sub(additional), protected, true)?);
        reject_if!(tree_bytes(&self.root)?.saturating_add(additional) > self.max_bytes => bound_error());
        Ok(())
    }

    fn quarantine(&self, key: PassKey, index: &PackedIndex, data: &[u8]) -> Result<()> {
        let_or!(Some(record) = index.entries.get(&key.to_hex()) => return Ok(()));
        let mut packet = json_bytes(record)?;
        packet.push(b'\n');
        packet.extend_from_slice(Self::slice(record, data).unwrap_or_default());
        let mut retained = index.clone();
        retained.entries.remove(&key.to_hex());
        let (retained, bytes) = Self::compact(&retained, data);
        self.invalidate_manifest()?;
        self.publish(&retained, &bytes)?;
        self.write_quarantine_packet(&packet, Some(key))
    }

    fn write_quarantine_packet(&self, packet: &[u8], key: Option<PassKey>) -> Result<()> {
        let quarantine = self.root.join("quarantine");
        let growth = if cfg!(windows)
            && quarantine.metadata()?.len() == 0
            && fs::read_dir(&quarantine)?.next().is_none()
        {
            0
        } else {
            2 * index_bytes(&self.root)?
        };
        self.reserve(packet.len() as u64 + growth, None)?;
        let (name, operation) = match key {
            Some(key) => (format!("{}-{}", key, now_ms()), "quarantine"),
            None => (format!("index-{}.invalid", now_ms()), "quarantine index"),
        };
        self.write_file(&quarantine.join(name), packet, operation)
    }

    fn invalidate_manifest(&self) -> Result<()> {
        match fs::remove_file(self.root.join("last_manifest.json")) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn checkpoint(&self, operation: &'static str, before: bool, growth: u64) -> Result<()> {
        let actual = tree_bytes(&self.root)?;
        #[cfg(test)]
        WRITE_OBSERVATIONS.with(|rows| {
            rows.borrow_mut().push((
                self.root.clone(),
                operation,
                before,
                actual,
                growth,
                self.max_bytes,
            ))
        });
        #[cfg(not(test))]
        let _ = (operation, before);
        reject_if!(actual.saturating_add(growth) > self.max_bytes => bound_error());
        Ok(())
    }

    fn write_file(&self, path: &Path, bytes: &[u8], operation: &'static str) -> Result<()> {
        let old = path.metadata().map(|m| m.len()).unwrap_or(0);
        self.checkpoint(operation, true, (bytes.len() as u64).saturating_sub(old))?;
        fs::write(path, bytes)?;
        self.checkpoint(operation, false, 0)
    }

    fn access_times(&self) -> Result<BTreeMap<PassKey, u64>> {
        let mut result = BTreeMap::new();
        let value = fs::read_to_string(self.root.join(ACCESS_LOG)).unwrap_or_default();
        for line in value.lines() {
            let_or!(Some((timestamp, key)) = line.split_once('\t') => continue);
            if let (Ok(timestamp), Ok(key)) = (timestamp.parse::<u64>(), PassKey::from_hex(key)) {
                result
                    .entry(key)
                    .and_modify(|current: &mut u64| *current = (*current).max(timestamp))
                    .or_insert(timestamp);
            }
        }
        Ok(result)
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn json_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    serde_json::to_vec(value).map_err(|e| Error::new(ErrorKind::InvalidData, e))
}

fn metadata_is_valid(meta: &StoreMetadata, key: PassKey, blob: &[u8]) -> bool {
    if meta.schema != "forge3d.anamnesis.store/2"
        || meta.key != key
        || meta.byte_length != blob.len() as u64
        || meta.self_hash != sha256(blob)
    {
        return false;
    }
    match &meta.derivation {
        KeyDerivation::Pass { material } => reconstruct_pass_key(material).ok() == Some(key),
        KeyDerivation::Leaf { content_sha256 } => {
            // The self-hash is already verified. The domain-separated leaf
            // key still needs to be reconstructed from the original bytes.
            *content_sha256 == meta.self_hash && super::key::leaf_key(blob) == key
        }
    }
}

fn tree_bytes(path: &Path) -> Result<u64> {
    let metadata = path.metadata()?;
    let mut total = metadata.len();
    if metadata.is_dir() {
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            // Query a directory handle, as Python os.stat does: Windows
            // enumeration attributes can omit allocated NTFS index bytes.
            total = fs::OpenOptions::new()
                .read(true)
                .custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_BACKUP_SEMANTICS)
                .open(path)?
                .metadata()?
                .len();
        }
        for entry in fs::read_dir(path)? {
            total = total.saturating_add(tree_bytes(&entry?.path())?);
        }
    }
    Ok(total)
}

fn bound_error() -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "ANAMNESIS complete on-disk footprint exceeds max_bytes",
    )
}

fn index_bytes(path: &Path) -> Result<u64> {
    #[cfg(windows)]
    {
        let _ = path;
        // Measured NTFS directory-index allocation in the reviewed store.
        Ok(4096)
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let ancestor = path
            .ancestors()
            .find(|path| path.is_dir())
            .unwrap_or(Path::new("."));
        Ok(ancestor.metadata()?.blksize())
    }
    #[cfg(not(any(windows, unix)))]
    {
        Ok(path.metadata()?.len())
    }
}

fn directory_bytes(path: &Path) -> Result<u64> {
    select_value!(cfg!(windows) => Ok(0); otherwise index_bytes(path))
}

#[cfg(test)]
type WriteObservation = (PathBuf, &'static str, bool, u64, u64, u64);

#[cfg(test)]
thread_local! {
    static WRITE_OBSERVATIONS: std::cell::RefCell<Vec<WriteObservation>> = const { std::cell::RefCell::new(Vec::new()) };
    static PAYLOAD_READ_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static COMPACTED_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("forge3d-anamnesis-{name}-{}", now_ms()))
    }

    fn derivation(label: &str, blob: &[u8]) -> (PassKey, PassKeyMaterial) {
        super::super::key::pass_key(
            label,
            b"pipeline",
            b"uniform",
            &[InputKey::new(
                "fixture@0",
                super::super::key::leaf_key(blob),
            )],
            b"caps",
            b"engine",
        )
    }

    #[test]
    fn independent_stores_keep_hits_and_concurrent_appends() {
        use super::super::key::leaf_key;
        const WORKERS: u8 = 4;
        const ROUNDS: u8 = 8;
        let root = scratch("concurrent");
        let store = ContentStore::new(&root, u64::MAX, true).unwrap();
        let shared = leaf_key(b"shared");
        store.put_leaf(shared, b"shared", "seed").unwrap();
        let others: Vec<_> = (0..WORKERS)
            .map(|_| ContentStore::new(&root, u64::MAX, true).unwrap())
            .collect();
        let start = std::sync::Barrier::new(others.len());
        std::thread::scope(|scope| {
            for (worker, other) in (0..WORKERS).zip(others) {
                let start = &start;
                scope.spawn(move || {
                    start.wait();
                    for turn in 0..ROUNDS {
                        assert_eq!(other.get(shared).unwrap().unwrap().0, b"shared");
                        let bytes = [worker, turn];
                        other.put_leaf(leaf_key(&bytes), &bytes, "worker").unwrap();
                    }
                });
            }
        });
        for worker in 0..WORKERS {
            for turn in 0..ROUNDS {
                let bytes = [worker, turn];
                assert_eq!(store.get(leaf_key(&bytes)).unwrap().unwrap().0, bytes);
            }
        }
        assert_eq!(
            store.verify().unwrap().valid,
            1 + usize::from(WORKERS * ROUNDS)
        );
        assert_eq!(fs::read_dir(root.join("quarantine")).unwrap().count(), 0);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn corruption_is_quarantined_and_becomes_a_miss() {
        let root = scratch("corrupt");
        let store = ContentStore::new(&root, 64 * 1024, true).unwrap();
        let (key, material) = derivation("pass", b"good");
        store.put(key, b"good", material).unwrap();
        fs::write(root.join(ContentStore::DATA), b"hood").unwrap();
        let report = store.verify().unwrap();
        assert_eq!(report.quarantined, 1);
        assert!(store.get(key).unwrap().is_none());
        assert_eq!(fs::read_dir(root.join("quarantine")).unwrap().count(), 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn new_records_append_only_their_own_bytes() {
        let root = scratch("append");
        let store = ContentStore::new(&root, u64::MAX, false).unwrap();
        let first = vec![3; 128 * 1024];
        let first_key = super::super::key::leaf_key(&first);
        store.put_leaf(first_key, &first, "first").unwrap();
        let second = b"next";
        let second_key = super::super::key::leaf_key(second);
        WRITE_OBSERVATIONS.with(|rows| rows.borrow_mut().clear());
        PAYLOAD_READ_BYTES.with(|count| {
            count.set(0);
            store.put_leaf(second_key, second, "second").unwrap();
            assert_eq!(count.get(), 0);
        });
        WRITE_OBSERVATIONS.with(|rows| {
            let writes: Vec<_> = rows
                .borrow()
                .iter()
                .filter(|row| row.1 == "payload" && row.2)
                .map(|row| row.4)
                .collect();
            assert_eq!(writes, [second.len() as u64]);
        });
        let reopened = ContentStore::new(&root, u64::MAX, true).unwrap();
        assert_eq!(reopened.get(first_key).unwrap().unwrap().0, first);
        assert_eq!(reopened.get(second_key).unwrap().unwrap().0, second);
        assert_eq!(reopened.verify().unwrap().valid, 2);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn interrupted_append_never_publishes_an_unindexed_tail() {
        let root = scratch("interrupted-append");
        let store = ContentStore::new(&root, u64::MAX, true).unwrap();
        let first = super::super::key::leaf_key(b"first");
        store.put_leaf(first, b"first", "first").unwrap();

        // A writer stopped after appending the payload, before publication.
        let orphan = vec![7; 16 * 1024];
        let data = root.join(ContentStore::DATA);
        fs::OpenOptions::new()
            .append(true)
            .open(&data)
            .unwrap()
            .write_all(&orphan)
            .unwrap();
        let reopened = ContentStore::new(&root, u64::MAX, true).unwrap();
        let missing = super::super::key::leaf_key(&orphan);
        assert!(reopened.get(missing).unwrap().is_none());
        assert_eq!(reopened.get(first).unwrap().unwrap().0, b"first");
        let last = super::super::key::leaf_key(b"last");
        reopened.put_leaf(last, b"last", "last").unwrap();
        let before = tree_bytes(&root).unwrap();
        reopened.gc(before - 8192).unwrap();
        assert_eq!(fs::metadata(&data).unwrap().len(), 9);
        assert_eq!(reopened.get(last).unwrap().unwrap().0, b"last");
        assert_eq!(reopened.verify().unwrap().valid, 2);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn direct_reads_only_fetch_verified_requested_bytes() {
        let root = scratch("range-reads");
        let store = ContentStore::new(&root, u64::MAX, false).unwrap();
        let unrelated = vec![47; 128 * 1024];
        let wanted = b"selected";
        for blob in [unrelated.as_slice(), wanted, b""] {
            store
                .put_leaf(super::super::key::leaf_key(blob), blob, "range")
                .unwrap();
        }
        let absent = super::super::key::leaf_key(b"missing");
        let key = super::super::key::leaf_key(wanted);
        PAYLOAD_READ_BYTES.with(|count| {
            count.set(0);
            assert!(store.get(absent).unwrap().is_none());
            assert!(store.explain(absent).unwrap().is_none());
            assert_eq!(store.gc(u64::MAX).unwrap(), 0);
            assert_eq!(count.get(), 0);
            assert_eq!(store.get(key).unwrap().unwrap().0, wanted);
            assert_eq!(count.get(), wanted.len());
            assert_eq!(store.explain(key).unwrap().unwrap().key, key);
            assert_eq!(count.get(), 2 * wanted.len());
            let empty = super::super::key::leaf_key(b"");
            assert!(store.get(empty).unwrap().unwrap().0.is_empty());
        });
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn bad_ranges_and_hashes_quarantine_only_the_corrupt_record() {
        for damage in [
            "overflow",
            "empty-past-end",
            "hash",
            "short-file",
            "self-hash",
            "derivation",
        ] {
            let root = scratch(damage);
            let store = ContentStore::new(&root, u64::MAX, false).unwrap();
            let good = super::super::key::leaf_key(b"keep");
            store.put_leaf(good, b"keep", "good").unwrap();
            let blob: &[u8] = if damage == "empty-past-end" {
                b""
            } else {
                b"bad"
            };
            let bad = super::super::key::leaf_key(blob);
            store.put_leaf(bad, blob, "bad").unwrap();
            let (mut index, mut data) = store.load().unwrap();
            let record = index.entries.get_mut(&bad.to_hex()).unwrap();
            match damage {
                "overflow" => record.offset = u64::MAX,
                "empty-past-end" => record.offset = data.len() as u64 + 1,
                "hash" => data[record.offset as usize] ^= 1,
                "short-file" => data.truncate(data.len() - 1),
                "self-hash" => record.metadata.self_hash = good,
                "derivation" => {
                    record.metadata.derivation = KeyDerivation::Leaf {
                        content_sha256: good,
                    };
                }
                _ => unreachable!(),
            }
            store.publish(&index, &data).unwrap();
            assert!(store.explain(bad).unwrap().is_none());
            assert_eq!(fs::read_dir(root.join("quarantine")).unwrap().count(), 0);
            assert!(store.get(bad).unwrap().is_none());
            assert_eq!(fs::read_dir(root.join("quarantine")).unwrap().count(), 1);
            assert_eq!(store.get(good).unwrap().unwrap().0, b"keep");
            assert_eq!(store.verify().unwrap().valid, 1);
            fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn index_appends_preserve_the_prefix_and_recover_from_a_torn_tail() {
        let root = scratch("index-tail");
        let store = ContentStore::new(&root, u64::MAX, false).unwrap();
        let path = root.join(ContentStore::INDEX);
        store.publish(&PackedIndex::default(), &[]).unwrap();
        let key = super::super::key::leaf_key;
        // Descending names force a full sorted serialization to differ.
        let mut blobs = [b"a", b"b", b"c"];
        blobs.sort_by_key(|blob| std::cmp::Reverse(key(blob.as_slice()).to_hex()));
        for blob in blobs {
            let raw = fs::read(&path).unwrap();
            store.put_leaf(key(blob), blob, "index").unwrap();
            let next = fs::read(&path).unwrap();
            assert!(next.starts_with(&raw[..raw.len() - 2]));
        }
        assert_eq!(store.verify().unwrap().valid, 3);

        let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_len(file.metadata().unwrap().len() - 1).unwrap();
        drop(file);
        assert!(store.get(key(b"a")).unwrap().is_none());
        store.put_leaf(key(b"d"), b"d", "new").unwrap();
        assert_eq!(store.get(key(b"d")).unwrap().unwrap().0, b"d");
        assert_eq!(store.verify().unwrap().valid, 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn index_edits_preserve_entries_with_noncanonical_layouts_or_little_room() {
        for mode in ["extension", "whitespace", "reordered"] {
            let root = scratch(mode);
            let mut store = ContentStore::new(&root, u64::MAX, true).unwrap();
            let path = root.join(ContentStore::INDEX);
            let key = super::super::key::leaf_key;
            store.put_leaf(key(b"one"), b"one", "first").unwrap();
            let mut raw = fs::read_to_string(&path).unwrap();
            match mode {
                "extension" => {
                    raw.pop();
                    raw.push_str(r#","trailing":{}}"#);
                }
                "whitespace" => raw.insert_str(raw.len() - 2, &" ".repeat(8192)),
                _ => {
                    let parsed = PackedIndex::parse(raw.as_bytes()).unwrap();
                    raw = format!(
                        r#"{{"entries":{},"schema":"{PACKED_INDEX_SCHEMA}"}}"#,
                        serde_json::to_string(&parsed.entries).unwrap()
                    );
                }
            }
            fs::write(&path, raw).unwrap();
            if mode == "whitespace" {
                store.max_bytes = tree_bytes(&root).unwrap() + 3;
            }
            store.put_leaf(key(b"two"), b"two", "second").unwrap();
            assert_eq!(store.verify().unwrap().valid, 2, "{mode}");
            for blob in [b"one", b"two"] {
                assert_eq!(store.get(key(blob)).unwrap().unwrap().0, blob);
            }
            assert!(tree_bytes(&root).unwrap() <= store.max_bytes);
            fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn access_edit_checks_the_previous_digits_and_file_length() {
        for mode in ["different-clock", "different-length"] {
            let root = scratch(mode);
            let store = ContentStore::new(&root, u64::MAX, true).unwrap();
            let path = root.join(ContentStore::INDEX);
            let key = super::super::key::leaf_key(b"keep");
            store.put_leaf(key, b"keep", "clock").unwrap();
            let mut snapshot = store.read_snapshot(true).unwrap().unwrap();
            snapshot
                .index
                .entries
                .get_mut(&key.to_hex())
                .unwrap()
                .metadata
                .last_access_unix_ms = 9_000_000_000_000;
            let edit = snapshot.touch().unwrap();
            let index_edit::Edit::Patch {
                offset,
                expected,
                next,
                ..
            } = &edit
            else {
                panic!("expected an in-place access update");
            };
            assert_eq!(expected.len(), 13);
            assert_eq!(next, b"9000000000000");
            assert_eq!(edit.growth(), 0);
            let mut bytes = fs::read(&path).unwrap();
            if mode == "different-clock" {
                bytes[*offset as usize] = b'6';
            } else {
                bytes.push(b' ');
            }
            fs::write(&path, &bytes).unwrap();
            assert!(edit.publish(&store, "access metadata").is_err());
            assert_eq!(fs::read(&path).unwrap(), bytes);
            let (_, meta) = store.get(key).unwrap().unwrap();
            assert_eq!(
                store.explain(key).unwrap().unwrap().last_access_unix_ms,
                meta.last_access_unix_ms
            );
            fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn replacing_a_corrupt_entry_reloads_the_relocated_survivors() {
        let root = scratch("replace-bad");
        let store = ContentStore::new(&root, u64::MAX, false).unwrap();
        let key = super::super::key::leaf_key;
        for blob in [b"bad", b"yes"] {
            store.put_leaf(key(blob), blob, "original").unwrap();
        }
        fs::write(root.join(ContentStore::DATA), b"Xadyes").unwrap();
        store.put_leaf(key(b"bad"), b"bad", "repaired").unwrap();
        for blob in [b"bad", b"yes"] {
            assert_eq!(store.get(key(blob)).unwrap().unwrap().0, blob);
        }
        assert_eq!(store.verify().unwrap().valid, 2);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn access_clock_growth_retains_relocated_record_and_compacts_once() {
        let root = scratch("touch-gc");
        let mut store = ContentStore::new(&root, u64::MAX, false).unwrap();
        let keep = super::super::key::leaf_key(b"keep");
        for blob in [b"drop", b"keep"] {
            store
                .put_leaf(super::super::key::leaf_key(blob), blob, "clock")
                .unwrap();
        }
        let (mut index, data) = store.load().unwrap();
        index
            .entries
            .get_mut(&keep.to_hex())
            .unwrap()
            .metadata
            .last_access_unix_ms = 0;
        store.publish(&index, &data).unwrap();
        store.max_bytes = tree_bytes(&root).unwrap();
        COMPACTED_BYTES.with(|count| {
            count.set(0);
            let (blob, meta) = store.get(keep).unwrap().unwrap();
            assert_eq!(blob, b"keep");
            assert!(meta.last_access_unix_ms > 0);
            assert_eq!(count.get(), blob.len());
        });
        let (index, data) = store.load().unwrap();
        assert_eq!(data, b"keep");
        assert_eq!(index.entries[&keep.to_hex()].offset, 0);
        assert_eq!(store.verify().unwrap().valid, 1);
        assert!(tree_bytes(&root).unwrap() <= store.max_bytes);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn multi_entry_gc_copies_only_the_final_survivors() {
        let root = scratch("batch-gc");
        let store = ContentStore::new(&root, u64::MAX, false).unwrap();
        const SIZE: usize = 32 * 1024;
        let mut keys = Vec::new();
        for value in 0..6 {
            let blob = vec![value; SIZE];
            let key = super::super::key::leaf_key(&blob);
            store.put_leaf(key, &blob, "batch").unwrap();
            keys.push(key);
        }
        let (mut index, data) = store.load().unwrap();
        for (i, key) in keys.iter().enumerate() {
            let record = index.entries.get_mut(&key.to_hex()).unwrap();
            record.metadata.last_access_unix_ms = i as u64;
        }
        store.publish(&index, &data).unwrap();
        let target = tree_bytes(&root).unwrap() - 4 * SIZE as u64;
        COMPACTED_BYTES.with(|count| {
            count.set(0);
            store.gc(target).unwrap();
            assert_eq!(count.get(), 2 * SIZE);
        });
        assert!(tree_bytes(&root).unwrap() <= target);
        assert_eq!(store.verify().unwrap().valid, 2);
        for (i, key) in keys.iter().enumerate() {
            assert_eq!(store.explain(*key).unwrap().is_some(), i >= 4);
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn lru_eviction_respects_bound() {
        let root = scratch("lru");
        let store = ContentStore::new(&root, 64 * 1024, false).unwrap();
        let (a, da) = derivation("a", b"aaaa");
        store.put(a, b"aaaa", da).unwrap();
        std::thread::sleep(Duration::from_millis(2));
        let (b, db) = derivation("b", b"bbbb");
        store.put(b, b"bbbb", db).unwrap();
        std::thread::sleep(Duration::from_millis(2));
        let (c, dc) = derivation("c", b"cccc");
        store.put(c, b"cccc", dc).unwrap();
        fs::write(
            root.join("last_manifest.json"),
            format!("{{\"entries\":{{\"0:a\":\"{a}\"}}}}"),
        )
        .unwrap();
        store
            .gc({
                let (mut index, data) = store.load().unwrap();
                index.entries.remove(&a.to_hex());
                let (index, data) = ContentStore::compact(&index, &data);
                tree_bytes(&root).unwrap()
                    - root.join(ContentStore::DATA).metadata().unwrap().len()
                    - root.join(ContentStore::INDEX).metadata().unwrap().len()
                    + data.len() as u64
                    + json_bytes(&index).unwrap().len() as u64
            })
            .unwrap();
        assert!(store.get(a).unwrap().is_none());
        assert!(!root.join("last_manifest.json").exists());
        assert!(store.get(b).unwrap().is_some());
        assert!(store.get(c).unwrap().is_some());
        assert!(tree_bytes(&root).unwrap() <= store.max_bytes);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rust_gc_honors_python_batched_access_journal() {
        let root = scratch("shared-lru-journal");
        let store = ContentStore::new(&root, 64 * 1024, false).unwrap();
        let (a, da) = derivation("a", b"aaaa");
        store.put(a, b"aaaa", da).unwrap();
        std::thread::sleep(Duration::from_millis(2));
        let (b, db) = derivation("b", b"bbbb");
        store.put(b, b"bbbb", db).unwrap();
        fs::write(
            root.join(ACCESS_LOG),
            format!("{}\t{}\n", now_ms() + 1_000, a),
        )
        .unwrap();

        store
            .gc({
                let (mut index, data) = store.load().unwrap();
                index.entries.remove(&b.to_hex());
                let (index, data) = ContentStore::compact(&index, &data);
                tree_bytes(&root).unwrap()
                    - root.join(ContentStore::DATA).metadata().unwrap().len()
                    - root.join(ContentStore::INDEX).metadata().unwrap().len()
                    + data.len() as u64
                    + json_bytes(&index).unwrap().len() as u64
            })
            .unwrap();

        assert!(store.get(a).unwrap().is_some());
        assert!(store.get(b).unwrap().is_none());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn complete_footprint_never_exceeds_bound() {
        let root = scratch("hard-bound");
        let max_bytes = 64 * 1024;
        let store = ContentStore::new(&root, max_bytes, false).unwrap();
        for index in 0..8 {
            let blob = vec![index; 256];
            let (key, material) = derivation(&format!("pass-{index}"), &blob);
            store.put(key, &blob, material).unwrap();
            assert!(tree_bytes(&root).unwrap() <= max_bytes);
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn writes_reserve_before_payload_at_exact_capacity_and_after_admission() {
        for mode in ["exact-capacity", "reopened", "first-use"] {
            let root = scratch(mode);
            let mut store = ContentStore::new(&root, u64::MAX, false).unwrap();
            for byte in [1, 2] {
                let blob = vec![byte; 4096];
                store
                    .put_leaf(
                        super::super::key::leaf_key(&blob),
                        &blob,
                        "admission-fixture",
                    )
                    .unwrap();
            }
            let filled = tree_bytes(&root).unwrap();
            let lowered = if mode == "exact-capacity" {
                filled
            } else {
                filled - 4096
            };
            WRITE_OBSERVATIONS.with(|rows| rows.borrow_mut().clear());
            if mode == "reopened" {
                store = ContentStore::new(&root, lowered, false).unwrap();
                assert!(tree_bytes(&root).unwrap() <= lowered);
                assert_eq!(store.admission_cleanup_bytes(), 4096);
            } else {
                store.max_bytes = lowered;
                assert_eq!(tree_bytes(&root).unwrap(), filled);
            }
            let free = lowered.saturating_sub(tree_bytes(&root).unwrap());
            let blob = vec![3; 4096usize.max(usize::try_from(free + 1).unwrap())];
            assert!(blob.len() as u64 > free);
            store
                .put_leaf(
                    super::super::key::leaf_key(&blob),
                    &blob,
                    "admission-fixture",
                )
                .unwrap();
            assert!(tree_bytes(&root).unwrap() <= lowered);
            assert_eq!(
                store.admission_cleanup_bytes(),
                if mode == "exact-capacity" { 0 } else { 4096 }
            );
            WRITE_OBSERVATIONS.with(|rows| {
                let rows = rows.borrow();
                let observed: Vec<_> = rows.iter().filter(|row| row.0 == root).collect();
                assert!(!observed.is_empty());
                assert!(observed.iter().all(|row| row.3 + row.4 <= row.5), "{observed:?}");
                let before_payload = observed.iter().find(|row| row.1 == "payload" && row.2).unwrap();
                assert_eq!(before_payload.4, blob.len() as u64);
                eprintln!("ANAMNESIS {mode}: starting_tree={filled} max_bytes={lowered} free_before_put={free} admission_excess={} before_payload={} payload_growth={} peak_write_tree={}",
                    store.admission_cleanup_bytes(), before_payload.3, before_payload.4,
                    observed.iter().map(|row| row.3).max().unwrap());
            });
            fs::remove_dir_all(root).unwrap();
        }
    }

    #[test]
    fn admission_raises_before_writing_when_control_footprint_cannot_fit() {
        let root = scratch("unreclaimable-admission");
        fs::create_dir_all(root.join("quarantine")).unwrap();
        fs::write(root.join("unmanaged-control"), vec![0; 4096 + 1]).unwrap();
        let bound = tree_bytes(&root).unwrap() - 4096;
        WRITE_OBSERVATIONS.with(|rows| rows.borrow_mut().clear());
        assert_eq!(
            ContentStore::new(&root, bound, false).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        WRITE_OBSERVATIONS.with(|rows| assert!(rows.borrow().iter().all(|row| row.0 != root)));
        assert_eq!(
            fs::read(root.join("unmanaged-control")).unwrap(),
            vec![0; 4096 + 1]
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn packed_snapshot_defers_integrity_until_the_requested_read_set() {
        let root = scratch("snapshot-reads");
        let store = ContentStore::new(&root, u64::MAX, true).unwrap();
        let key = super::super::key::leaf_key(b"snapshot");
        store.put_leaf(key, b"snapshot", "snapshot.test").unwrap();
        let index = fs::read(root.join(ContentStore::INDEX)).unwrap();
        let data = fs::read(root.join(ContentStore::DATA)).unwrap();
        let snapshot = PackedReadSnapshot::from_index(&index).unwrap();
        let absent = super::super::key::leaf_key(b"absent");
        assert_eq!(
            snapshot.verify(&[key, absent], &data),
            vec![(key.to_hex(), Some(b"snapshot".as_slice()))]
        );
        let mut damaged = data;
        damaged[0] ^= 1;
        // Parsing succeeds without hashing or serving any entry.
        let snapshot = PackedReadSnapshot::from_index(&index).unwrap();
        assert_eq!(
            snapshot.verify(&[key], &damaged),
            vec![(key.to_hex(), None)]
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn packed_snapshot_rejects_old_schema_and_invalid_empty_ranges() {
        let root = scratch("snapshot-bounds");
        let store = ContentStore::new(&root, u64::MAX, true).unwrap();
        let key = super::super::key::leaf_key(b"");
        store.put_leaf(key, b"", "snapshot.empty").unwrap();
        let raw = fs::read(root.join(ContentStore::INDEX)).unwrap();
        let mut index: PackedIndex = serde_json::from_slice(&raw).unwrap();
        index.entries.get_mut(&key.to_hex()).unwrap().length = 1;
        let snapshot =
            PackedReadSnapshot::from_index(&serde_json::to_vec(&index).unwrap()).unwrap();
        assert_eq!(snapshot.verify(&[key], b""), vec![(key.to_hex(), None)]);
        index.schema = "forge3d.anamnesis.packed-index/1".into();
        assert!(PackedReadSnapshot::from_index(&serde_json::to_vec(&index).unwrap()).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn packed_large_read_sets_preserve_order_and_reject_corrupt_entries() {
        let root = scratch("snapshot-large-reads");
        let store = ContentStore::new(&root, u64::MAX, true).unwrap();
        let (valid, valid_material) = derivation("valid", b"valid bytes");
        let (damaged_blob, blob_material) = derivation("blob", b"bad blob");
        let (damaged_derivation, bad_material) = derivation("derivation", b"bad derivation");
        store.put(valid, b"valid bytes", valid_material).unwrap();
        store.put(damaged_blob, b"bad blob", blob_material).unwrap();
        store
            .put(damaged_derivation, b"bad derivation", bad_material)
            .unwrap();
        let (mut index, mut data) = store.load().unwrap();
        data[index.entries[&damaged_blob.to_hex()].offset as usize] ^= 1;
        let KeyDerivation::Pass { material } = &mut index
            .entries
            .get_mut(&damaged_derivation.to_hex())
            .unwrap()
            .metadata
            .derivation
        else {
            panic!("expected a pass derivation");
        };
        material.uniform_sha256.0[0] ^= 1;
        let snapshot =
            PackedReadSnapshot::from_index(&serde_json::to_vec(&index).unwrap()).unwrap();
        let absent = super::super::key::leaf_key(b"absent");
        let pattern = [valid, damaged_blob, absent, damaged_derivation, valid];
        for length in [0, 1, 255, 256, 600, 601] {
            let keys: Vec<_> = pattern.into_iter().cycle().take(length).collect();
            let expected: Vec<_> = keys
                .iter()
                .filter(|key| **key != absent)
                .map(|key| {
                    (
                        key.to_hex(),
                        (*key == valid).then_some(b"valid bytes".as_slice()),
                    )
                })
                .collect();
            assert_eq!(snapshot.verify(&keys, &data), expected);
        }
        fs::remove_dir_all(root).unwrap();
    }
}
