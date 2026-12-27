"""One directory lock per packed-store operation, shared with Rust store/lock.rs."""

from contextlib import contextmanager
import os

if os.name == "nt":
    import _winapi
    import time

    _FILE_ADD_FILE = 2
    _FILE_SHARE_READ = 1
    _FILE_SHARE_DELETE = 4
    _FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
    _ERROR_SHARING_VIOLATION = 32

    def _open_directory(path):
        return _winapi.CreateFile(
            os.fspath(path), _FILE_ADD_FILE, _FILE_SHARE_READ | _FILE_SHARE_DELETE,
            0, _winapi.OPEN_EXISTING, _FILE_FLAG_BACKUP_SEMANTICS, 0,
        )

    def _try_directory(root):
        # GC keeps this directory. Denying write opens on the root itself
        # would interfere with atomic control-file renames after admission.
        anchor = root / "quarantine"
        try:
            return _open_directory(anchor)
        except FileNotFoundError:
            handle = _open_directory(root)
            # Another initializer may have completed before our root open.
            try:
                if not anchor.exists():
                    return handle
            except BaseException:
                _winapi.CloseHandle(handle)
                raise
            _winapi.CloseHandle(handle)
            return None

    @contextmanager
    def lock_store(root):
        delay = 0.001
        while True:
            try:
                handle = _try_directory(root)
                if handle is not None:
                    break
            except OSError as exc:
                if exc.winerror != _ERROR_SHARING_VIOLATION:
                    raise
            time.sleep(delay)
            delay = min(0.016, delay * 2)
        try:
            yield
        finally:
            _winapi.CloseHandle(handle)

else:
    import fcntl

    @contextmanager
    def lock_store(root):
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            owner = os.getpid()
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                # Another thread can fork even while flock is waiting. The
                # child shares our open file description, so close alone
                # would leave the lock in place until the child exits.
                if os.getpid() == owner:
                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
