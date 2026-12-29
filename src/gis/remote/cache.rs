//! File publication for remote datasets and Terrarium tiles. Readers only open
//! completed files. The writer lock covers local publication, never the download.
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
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
        // A successful refresh records the winner when more than one file
        // exists. Compare only to known suffixes, never construct a path from
        // the contents. Older caches only have modification times.
        let record = dir.join(INTERNAL).join(&key);
        let mut selected = String::new();
        if let Ok(file) = File::open(record) {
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
                (active, *time)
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
    let writer = Writer::acquire(dir)?;
    writer.replace(&path, bytes)?;
    if extension_for(url, None).is_none()
        && SUFFIXES
            .iter()
            .any(|ext| *ext != suffix && path.with_extension(ext).is_file())
    {
        writer.replace(&dir.join(INTERNAL).join(key), suffix.as_bytes())?;
    }
    Ok(path)
}

#[cfg(feature = "extension-module")]
pub(in crate::gis) fn publish_tile(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let dir = path.parent().expect("tile paths include zoom and column");
    Writer::acquire(dir)?.replace(path, bytes)
}

// Never rename or unlink the lock file. One fixed slot per directory bounds
// the residue of an abrupt process exit to one body. The next lock holder
// recovers that slot without guessing which PID or old file is still active.
struct Writer {
    lock: File,
    slot: PathBuf,
}

impl Writer {
    fn acquire(dir: &Path) -> io::Result<Self> {
        let control = dir.join(INTERNAL);
        fs::create_dir_all(&control)?;
        if !control.symlink_metadata()?.is_dir() {
            return Err(io::Error::other("expected a geodata control directory"));
        }
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(control.join("writer.lock"))?;
        lock.lock()?;
        let writer = Self {
            lock,
            slot: control.join("pending.tmp"),
        };
        match fs::remove_file(&writer.slot) {
            Ok(()) => (),
            Err(err) if err.kind() == io::ErrorKind::NotFound => (),
            Err(err) => return Err(err),
        }
        Ok(writer)
    }

    fn replace(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        let mut file = File::create_new(&self.slot)?;
        let result = file.write_all(bytes).and_then(|()| file.sync_all());
        drop(file);
        result
            .and_then(|()| fs::rename(&self.slot, path))
            .inspect_err(|_| {
                let _ = fs::remove_file(&self.slot);
            })?;
        if let Some(parent) = path.parent() {
            let _ = File::open(parent).and_then(|file| file.sync_all());
        }
        Ok(())
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        // Release explicitly even if a concurrent fork inherited a descriptor.
        let _ = self.lock.unlock();
    }
}
