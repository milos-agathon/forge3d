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
        meta.is_file().then_some((meta.modified().ok(), path))
    });
    if let Some(first) = candidates.next() {
        let Some(second) = candidates.next() else {
            return Some(first.1);
        };
        // A record breaks ties, but a body written after it overrides it.
        // The writer may have stopped between the two renames, or may not
        // own the previous record in a shared sticky directory.
        let record = dir.join(format!(".{key}.format"));
        let mut selected = String::new();
        let mut recorded = None;
        if let Ok(file) = File::open(record) {
            recorded = file.metadata().and_then(|meta| meta.modified()).ok();
            // The longest supported suffix is seven bytes.
            if file.take(8).read_to_string(&mut selected).is_err() {
                selected.clear();
            }
        }
        return [first, second]
            .into_iter()
            .chain(candidates)
            .max_by_key(|(time, path)| {
                let active = path.extension().is_some_and(|ext| ext == selected.as_str());
                let published = if active { recorded.max(*time) } else { *time };
                (published, active)
            })
            .map(|(_, path)| path);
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
    replace(&path, bytes, None)?;
    if extension_for(url, None).is_some() {
        return Ok(path);
    }
    let other = SUFFIXES
        .into_iter()
        .filter(|ext| *ext != suffix)
        .filter_map(|ext| fs::metadata(path.with_extension(ext)).ok())
        .filter(fs::Metadata::is_file)
        .map(|meta| meta.modified().ok())
        .max();
    if let Some(latest) = other {
        let record = dir.join(format!(".{key}.format"));
        if let Err(error) = replace(&record, suffix.as_bytes(), latest) {
            // A record is optional if the new body already wins. Don't
            // claim success if a subsequent lookup would serve another file.
            if lookup(dir, url).as_ref() != Some(&path) {
                return Err(error);
            }
        }
    }
    Ok(path)
}

#[cfg(feature = "extension-module")]
pub(in crate::gis) fn publish_tile(path: &Path, bytes: &[u8]) -> io::Result<()> {
    replace(path, bytes, None)
}

fn replace(path: &Path, bytes: &[u8], earliest: Option<SystemTime>) -> io::Result<()> {
    let dir = path
        .parent()
        .ok_or_else(|| io::Error::other("expected a cache directory"))?;
    fs::create_dir_all(dir)?;
    let (stage, mut file) = stage_file(dir)?;
    // This optional lock only helps a future cleanup skip a suspended writer.
    // Publication needs exclusive creation and atomic rename, never flock.
    let _ = file.try_lock();
    let result = file.write_all(bytes).and_then(|()| {
        // A clock adjustment can leave an older representation dated in
        // the future. Only the format record needs to catch up with it.
        if let Some(time) = earliest.filter(|t| *t > SystemTime::now()) {
            file.set_modified(time)?;
        }
        file.sync_all()
    });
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
