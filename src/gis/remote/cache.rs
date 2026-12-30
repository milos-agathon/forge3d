//! File publication for remote datasets and Terrarium tiles. Readers only open
//! completed files. Each writer owns its staging file until the final rename.
use std::{
    ffi::OsStr,
    fs::{self, File},
    hash::{BuildHasher, RandomState},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime},
};

use super::{cache_key, extension_for};

#[cfg(test)]
mod tests;
#[cfg(windows)]
mod windows;

const INTERNAL: &str = ".forge3d-geodata";
const SUFFIXES: [&str; 4] = ["geojson", "json", "tif", "png"];

#[derive(PartialEq, Eq)]
struct Generation {
    suffix: &'static str,
    sequence: u64,
    path: PathBuf,
}

// Only needed when a URL has more than one representation. The sequence
// lives in the filename so other writers need neither read nor write access
// to the file. Only empty files in this reserved namespace are ours.
fn parse_generation(dir: &Path, prefix: &str, name: &OsStr) -> Option<Generation> {
    let (ext, number) = name
        .to_str()?
        .strip_prefix(prefix)?
        .strip_suffix(".generation")?
        .split_once('.')?;
    let suffix = SUFFIXES.into_iter().find(|&s| s == ext)?;
    let sequence = u64::from_str_radix(number, 16).ok()?;
    (number == format!("{sequence:016x}")).then(|| Generation {
        suffix,
        sequence,
        path: dir.join(name),
    })
}

fn scan(dir: &Path, key: &str) -> io::Result<Vec<Generation>> {
    let prefix = format!(".{key}.");
    let mut records = list_generations(dir, &prefix)?;
    records.sort_unstable_by_key(|r| (r.suffix, r.sequence));
    Ok(records)
}

fn list_generations(dir: &Path, prefix: &str) -> io::Result<Vec<Generation>> {
    // Avoid returning every unrelated name in a large cache. If the filtered
    // search is unavailable, the full listing below decides the result.
    #[cfg(windows)]
    if let Some(names) = windows::empty_files(dir, &format!("{prefix}*.generation")) {
        return Ok(names
            .iter()
            .filter_map(|name| parse_generation(dir, prefix, name))
            .collect());
    }
    list_directory(dir, prefix)
}

fn list_directory(dir: &Path, prefix: &str) -> io::Result<Vec<Generation>> {
    let mut records = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let Some(record) = parse_generation(dir, prefix, &entry.file_name()) else {
            continue;
        };
        let meta = entry.metadata()?;
        if meta.is_file() && meta.len() == 0 {
            records.push(record);
        }
    }
    Ok(records)
}

fn generations(dir: &Path, key: &str) -> io::Result<Vec<Generation>> {
    let stem = dir.join(key);
    // Two buffered listings can both miss the active format if several
    // refreshes retire its markers mid-scan. Check the bodies for this key
    // as well. Timestamps detect changes but never order publications.
    let (records, _) = stable_read(|| {
        let records = scan(dir, key)?;
        let bodies = SUFFIXES.map(|ext| {
            let meta = fs::metadata(stem.with_extension(ext)).ok()?;
            #[cfg(unix)]
            use std::os::unix::fs::MetadataExt;
            Some((
                meta.len(),
                meta.modified().ok(),
                meta.created().ok(),
                #[cfg(unix)]
                (meta.ino(), meta.ctime(), meta.ctime_nsec()),
            ))
        });
        Ok((records, bodies))
    })?;
    Ok(records)
}

// Retirement can also race metadata(). Discard both samples in that
// case and report sustained churn rather than guessing an active format.
fn stable_read<T: PartialEq>(mut read: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    let mut previous = None;
    for _ in 0..32 {
        previous = match read() {
            Ok(records) if previous.as_ref() == Some(&records) => return Ok(records),
            Ok(records) => Some(records),
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => return Err(error),
        };
    }
    Err(io::Error::new(
        io::ErrorKind::WouldBlock,
        "cache formats keep changing",
    ))
}

fn activate(
    dir: &Path,
    key: &str,
    suffix: &str,
    previous: Option<Vec<Generation>>,
) -> io::Result<()> {
    // Reserve zero for simultaneous first arrivals. A writer that started
    // before a second format appeared cannot tie a later explicit switch.
    let next = match &previous {
        None => 0,
        Some(records) => records
            .iter()
            .map(|r| r.sequence)
            .max()
            .unwrap_or_default()
            .checked_add(1)
            .ok_or_else(|| io::Error::other("cache generation exhausted"))?,
    };
    let marker = dir.join(format!(".{key}.{suffix}.{next:016x}.generation"));
    // A delayed writer can never replace a newer record. Concurrent writers
    // choosing the same format and number need just one empty file.
    if let Err(error) = File::create_new(&marker) {
        if error.kind() != io::ErrorKind::AlreadyExists {
            return Err(error);
        }
        match marker.symlink_metadata() {
            Ok(m) if m.is_file() && m.len() == 0 => {}
            // Another writer may already have retired the shared record.
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            _ => return Err(error),
        }
    }
    // Keep the preceding generation when refreshing the active format.
    // A reader may already have passed the new name in a buffered listing
    // but not reached the old one. Only retire names we actually observed.
    let keep = next.saturating_sub(1);
    for record in previous
        .into_iter()
        .flatten()
        .filter(|r| r.suffix == suffix && r.sequence != keep)
    {
        let _ = fs::remove_file(record.path);
    }
    let _ = File::open(dir).and_then(|file| file.sync_all());
    Ok(())
}

pub(super) fn lookup(dir: &Path, url: &str) -> io::Result<Option<PathBuf>> {
    let key = cache_key(url);
    let stem = dir.join(&key);
    if let Some(suffix) = extension_for(url, None) {
        let preferred = stem.with_extension(suffix);
        if preferred.exists() {
            return Ok(Some(preferred));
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
            return Ok(Some(first.2));
        };
        // Only legacy data needs a time-based fallback. A copy, touch or
        // clock change must not reorder completed publications. Concurrent
        // writers can choose the same number. Break ties in suffix order.
        let records = generations(dir, &key)?;
        return Ok([first, second]
            .into_iter()
            .chain(candidates)
            .max_by_key(|(ext, time, _)| {
                let version = records
                    .iter()
                    .filter(|r| r.suffix == *ext)
                    .map(|r| r.sequence)
                    .max();
                (version, if version.is_some() { None } else { *time })
            })
            .map(|(_, _, path)| path));
    }
    // Preserve legacy names, including mixed-case extensions on Unix. Reject
    // unrelated stems before making any more filesystem metadata requests.
    Ok(fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|entry| Path::new(&entry.file_name()).file_stem() == Some(key.as_ref()))
        .map(|entry| entry.path())
        .find(|path| path.is_file()))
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
    let has_other_format = || {
        extension_for(url, None).is_none()
            && SUFFIXES
                .into_iter()
                .any(|ext| ext != suffix && path.with_extension(ext).is_file())
    };
    // Take the snapshot before replacing the body. A suspended writer must
    // not pick a number higher than later refreshes of that very body.
    let previous = has_other_format()
        .then(|| generations(dir, &key))
        .transpose()?;
    replace(&path, bytes)?;
    if previous.is_some() || has_other_format() {
        activate(dir, &key, suffix, previous)?;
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
        .and_then(|()| install(|| fs::rename(&stage, path)))
        .inspect_err(|_| {
            let _ = fs::remove_file(&stage);
        })?;
    let _ = File::open(dir).and_then(|file| file.sync_all());
    Ok(())
}

// Windows can briefly deny delete access during a concurrent replacement
// (ERROR_ACCESS_DENIED). Retry the atomic rename, never unlink the live file.
fn install(mut rename: impl FnMut() -> io::Result<()>) -> io::Result<()> {
    #[cfg(windows)]
    for ms in [1, 2, 4] {
        match rename() {
            Err(e) if e.raw_os_error() == Some(5) => std::thread::sleep(Duration::from_millis(ms)),
            result => return result,
        }
    }
    rename()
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
