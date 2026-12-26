//! Coordinate with Python's _anamnesis_lock using a stable directory handle.
//! It survives compaction and quarantine, needs no space before admission, and
//! releases the lock before closing a potentially inherited Unix descriptor.
//! Never lock a replaceable index or payload, or hold the lock across rendering.

use std::{fs::File, io, path::Path, time::Duration};

#[cfg(windows)]
pub(super) type Guard = File;

#[cfg(not(windows))]
pub(super) struct Guard(File);

#[cfg(not(windows))]
impl Drop for Guard {
    fn drop(&mut self) {
        // flock is shared with any child forked by another thread. Closing
        // our handle alone would leave the store locked until the child exits.
        let _ = self.0.unlock();
    }
}

pub(super) fn acquire(root: &Path) -> io::Result<Guard> {
    let mut delay = Duration::from_millis(1);
    loop {
        if let Some(guard) = try_acquire(root)? {
            return Ok(guard);
        }
        wait(delay);
        delay = (delay * 2).min(Duration::from_millis(16));
    }
}

#[cfg(windows)]
fn try_acquire(root: &Path) -> io::Result<Option<File>> {
    // Denying write opens on the root would prevent atomic control-file
    // renames there. GC clears quarantine entries but keeps the directory.
    // Before its first creation serialize initialization on the root, and
    // recheck after opening in case another initializer just finished.
    let anchor = root.join("quarantine");
    match try_directory(&anchor) {
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            let Some(guard) = try_directory(root)? else {
                return Ok(None);
            };
            Ok((!anchor.try_exists()?).then_some(guard))
        }
        other => other,
    }
}

#[cfg(windows)]
fn try_directory(root: &Path) -> io::Result<Option<File>> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ADD_FILE, FILE_FLAG_BACKUP_SEMANTICS, FILE_SHARE_DELETE, FILE_SHARE_READ,
    };
    // LockFileEx does not accept directories. Every participant requests
    // write access to the directory handle and denies other such opens.
    // Normal directory enumeration and child file I/O remain available.
    match File::options()
        .access_mode(FILE_ADD_FILE)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(root)
    {
        Ok(file) => Ok(Some(file)),
        Err(err) if err.raw_os_error() == Some(32) => Ok(None), // ERROR_SHARING_VIOLATION
        Err(err) => Err(err),
    }
}

#[cfg(not(windows))]
fn try_acquire(root: &Path) -> io::Result<Option<Guard>> {
    let file = File::open(root)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(Guard(file))),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(err)) => Err(err),
    }
}

fn wait(delay: Duration) {
    // A competing Python store may need the GIL to close its directory.
    // Only attach on Python threads, never initialize Python for Rust callers.
    #[cfg(feature = "extension-module")]
    // SAFETY: Both queries can be made without the GIL. The thread-state
    // pointer is only checked for null, never dereferenced.
    if unsafe {
        pyo3::ffi::Py_IsInitialized() != 0 && !pyo3::ffi::PyGILState_GetThisThreadState().is_null()
    } {
        return pyo3::Python::with_gil(|py| py.allow_threads(|| std::thread::sleep(delay)));
    }
    std::thread::sleep(delay);
}

#[cfg(all(test, unix))]
#[test]
fn releases_lock_while_a_duplicate_descriptor_survives() {
    let root = std::env::temp_dir().join(format!("forge3d-flock-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let guard = acquire(&root).unwrap();
    // dup and fork both retain the same open file description.
    let inherited = guard.0.try_clone().unwrap();
    assert!(try_acquire(&root).unwrap().is_none());
    drop(guard);
    let next = try_acquire(&root).unwrap();
    drop(inherited);
    drop(next.expect("a child must not keep the parent locked"));
    std::fs::remove_dir(&root).unwrap();
}
