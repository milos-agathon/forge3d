"""pytest plugin: force a full garbage collection after every test."""
import gc


def pytest_runtest_teardown(item, nextitem):
    gc.collect()
