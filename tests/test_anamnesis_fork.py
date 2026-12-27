"""Packed-store locking across Unix fork boundaries."""

import multiprocessing
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from forge3d import anamnesis as an


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires inherited Unix descriptors")
def test_forked_child_does_not_keep_another_threads_lock(tmp_path):
    import fcntl

    acquired, release = threading.Event(), threading.Event()

    def owner():
        with an.lock_store(tmp_path):
            acquired.set()
            assert release.wait(30)

    ctx = multiprocessing.get_context("fork")
    stop = ctx.Event()
    child = ctx.Process(target=stop.wait, args=(30,))
    with ThreadPoolExecutor(1) as pool:
        held = pool.submit(owner)
        try:
            assert acquired.wait(10)
            child.start()
            release.set()
            held.result(10)
            # A second open description must acquire immediately while the
            # child still has its copy of the first one. Never block CI here.
            fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                assert child.is_alive()
            finally:
                os.close(fd)
        finally:
            release.set()
            stop.set()
            if child.pid is not None:
                child.join(10)
                if child.is_alive():
                    child.terminate()
                    child.join(10)
    assert child.exitcode == 0
