//! Let the filesystem select names instead of returning a whole directory.
use std::{
    ffi::OsString,
    io,
    os::windows::ffi::{OsStrExt, OsStringExt},
    path::Path,
};

use windows_sys::Win32::{
    Foundation::{ERROR_FILE_NOT_FOUND, ERROR_NO_MORE_FILES, HANDLE, INVALID_HANDLE_VALUE},
    Storage::FileSystem::{
        FindClose, FindFirstFileW, FindNextFileW, FILE_ATTRIBUTE_DIRECTORY,
        FILE_ATTRIBUTE_REPARSE_POINT, WIN32_FIND_DATAW,
    },
};

struct Search(HANDLE);

impl Drop for Search {
    fn drop(&mut self) {
        // SAFETY: Only constructed from a successful FindFirstFileW, and this
        // is the sole owner, so the handle is open and closed exactly once.
        unsafe { FindClose(self.0) };
    }
}

/// Names of empty regular files matching `pattern`, or `None` if the caller
/// must list the directory itself, which also reports the appropriate error.
///
/// Matches ignore case and include 8.3 aliases, but the returned names are the
/// real ones. Callers must still validate them.
pub(super) fn empty_files(dir: &Path, pattern: &str) -> Option<Vec<OsString>> {
    // Only the internally generated filename can contain wildcards. Let
    // std handle verbatim prefixes, embedded NULs and an empty directory.
    if dir.as_os_str().is_empty()
        || dir
            .as_os_str()
            .encode_wide()
            .any(|c| matches!(c, 0 | 42 | 63))
    {
        return None;
    }
    let mut query: Vec<u16> = dir.join(pattern).as_os_str().encode_wide().collect();
    // Let std handle long paths.
    if query.len() >= 260 || query.contains(&0) {
        return None;
    }
    query.push(0);

    let mut data = WIN32_FIND_DATAW::default();
    // SAFETY: `query` is NUL-terminated and `data` is writable. Both outlive
    // the call, which does not retain either pointer.
    let handle = unsafe { FindFirstFileW(query.as_ptr(), &mut data) };
    if handle == INVALID_HANDLE_VALUE {
        // No match. A missing directory is ERROR_PATH_NOT_FOUND instead.
        return last_error_is(ERROR_FILE_NOT_FOUND).then(Vec::new);
    }
    let search = Search(handle);
    let mut names = Vec::new();
    loop {
        // For reparse points, defer to DirEntry's file-type rules.
        if data.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return None;
        }
        if data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY == 0
            && data.nFileSizeHigh == 0
            && data.nFileSizeLow == 0
        {
            let name = &data.cFileName;
            let len = name.iter().position(|&c| c == 0).unwrap_or(name.len());
            names.push(OsString::from_wide(&name[..len]));
        }
        // SAFETY: `search` keeps the handle open and `data` is writable.
        if unsafe { FindNextFileW(search.0, &mut data) } == 0 {
            // Never return a partial listing after any other error.
            return last_error_is(ERROR_NO_MORE_FILES).then_some(names);
        }
    }
}

fn last_error_is(code: u32) -> bool {
    io::Error::last_os_error().raw_os_error() == Some(code as i32)
}
