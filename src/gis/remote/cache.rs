//! File publication for remote datasets and Terrarium tiles. Readers only open
//! completed files. Each writer owns its staging file until the final rename.
use std::{
    fs::{self, File},
    hash::{BuildHasher, RandomState},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime},
};

use super::{cache_key, extension_for};

const INTERNAL: &str = ".forge3d-geodata";
const SUFFIXES: [&str; 4] = ["geojson", "json", "tif", "png"];

// A user who can replace one representation in a sticky shared directory
// may not be able to replace a different user's record. Keep the sequence
// number beside the representation that the same writer owns.
fn record(dir: &Path, key: &str, suffix: &str) -> PathBuf {
    dir.join(format!(".{key}.{suffix}.generation"))
}

fn generation(dir: &Path, key: &str, suffix: &str) -> Option<u64> {
    let path = record(dir, key, suffix);
    let meta = fs::metadata(&path).ok()?;
    if !meta.is_file() || meta.len() != 8 {
        return None;
    }
    let mut bytes = [0; 8];
    File::open(path).ok()?.read_exact(&mut bytes).ok()?;
    Some(u64::from_le_bytes(bytes))
}

pub(super) fn lookup(dir: &Path, url: &str) -> Option<PathBuf> {
    let key = cache_key(url);
    let stem = dir.join(&key);
    if let Some(suffix) = extension_for(url, None) {
        let preferred = stem.with_extension(suffix);
        if preferred.exists() {
            return Some(preferred);
        }
    }

    // Content negotiation can give a URL without a suffix different formats
    // over time. Probe only the names the writer can emit, even on old caches.
    let mut candidates = SUFFIXES.iter().filter_map(|suffix| {
        let path = stem.with_extension(suffix);
        let meta = fs::metadata(&path).ok()?;
        meta.is_file()
            .then_some((*suffix, meta.modified().ok(), path))
    });
    if let Some(first) = candidates.next() {
        let Some(second) = candidates.next() else {
            return Some(first.2);
        };
        // Only legacy data needs a time-based fallback. A copy, touch or
        // clock change must not reorder completed publications. Concurrent
        // writers can choose the same number. Break ties in suffix order.
        return [first, second]
            .into_iter()
            .chain(candidates)
            .max_by_key(|(ext, time, _)| {
                let version = generation(dir, &key, ext);
                (version, if version.is_some() { None } else { *time })
            })
            .map(|(_, _, path)| path);
    }
    // Preserve legacy names, including mixed-case extensions on Unix. Reject
    // unrelated stems before making any more filesystem metadata requests.
    fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .filter(|entry| Path::new(&entry.file_name()).file_stem() == Some(key.as_ref()))
        .map(|entry| entry.path())
        .find(|path| path.is_file())
}

pub(super) fn publish(
    dir: &Path,
    url: &str,
    content_type: Option<&str>,
    bytes: &[u8],
) -> io::Result<PathBuf> {
    let key = cache_key(url);
    let suffix = extension_for(url, content_type).unwrap_or("bin");
    let path = dir.join(&key).with_extension(suffix);
    replace(&path, bytes)?;
    if extension_for(url, None).is_none()
        && SUFFIXES
            .into_iter()
            .any(|ext| ext != suffix && path.with_extension(ext).is_file())
    {
        // Publish the body first. An interruption before the format switch
        // leaves the last committed generation usable. Single-format hits
        // and writes need no record I/O.
        let next = SUFFIXES
            .into_iter()
            .filter_map(|ext| generation(dir, &key, ext))
            .max()
            .unwrap_or_default()
            .checked_add(1)
            .ok_or_else(|| io::Error::other("cache generation exhausted"))?;
        replace(&record(dir, &key, suffix), &next.to_le_bytes())?;
    }
    Ok(path)
}

#[cfg(feature = "extension-module")]
pub(in crate::gis) fn publish_tile(path: &Path, bytes: &[u8]) -> io::Result<()> {
    replace(path, bytes)
}

fn replace(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let dir = path
        .parent()
        .ok_or_else(|| io::Error::other("expected a cache directory"))?;
    fs::create_dir_all(dir)?;
    let (stage, mut file) = stage_file(dir)?;
    // This optional lock only helps a future cleanup skip a suspended writer.
    // Publication needs exclusive creation and atomic rename, never flock.
    let _ = file.try_lock();
    let result = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    result
        .and_then(|()| fs::rename(&stage, path))
        .inspect_err(|_| {
            let _ = fs::remove_file(&stage);
        })?;
    let _ = File::open(dir).and_then(|file| file.sync_all());
    Ok(())
}

fn stage_file(dir: &Path) -> io::Result<(PathBuf, File)> {
    // Keep recovery work independent of the number of cached datasets. On a
    // shared cache the staging directory may belong to a different user.
    let internal = dir.join(INTERNAL);
    if fs::create_dir(&internal).is_ok()
        || internal.symlink_metadata().is_ok_and(|meta| meta.is_dir())
    {
        if let Ok(staged) = create_unique(&internal) {
            reap_abandoned(&internal);
            return Ok(staged);
        }
    }
    create_unique(dir)
}

fn create_unique(dir: &Path) -> io::Result<(PathBuf, File)> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nonce = RandomState::new().hash_one((std::process::id(), SystemTime::now()));
    // Even identical PIDs and clocks on different hosts must not overwrite
    // anyone else's temporary file. Only a successful create_new owns a name.
    loop {
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!(".forge3d-{nonce:016x}{seq:016x}.tmp"));
        match File::create_new(&path) {
            Ok(file) => return Ok((path, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
}

// A process killed mid-write can leave a body behind. Limit cleanup to our
// reserved names, after a grace period, with a nonblocking lock. Skip cleanup
// entirely if locking is unavailable or the file may still be in use.
fn reap_abandoned(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(id) = name
            .to_str()
            .and_then(|s| s.strip_prefix(".forge3d-"))
            .and_then(|s| s.strip_suffix(".tmp"))
        else {
            continue;
        };
        if id.len() != 32 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let age = meta.modified().ok().and_then(|t| t.elapsed().ok());
        if !meta.is_file() || !age.is_some_and(|d| d >= Duration::from_secs(86_400)) {
            continue;
        }
        if let Ok(file) = File::options().write(true).open(entry.path()) {
            if file.try_lock().is_ok() {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}
