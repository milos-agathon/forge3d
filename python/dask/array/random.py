# Minimal submodule stub providing `random` for tests to patch.
# Exists so import path `dask.array.random.random` resolves.

"""
Random utilities placeholder for dask.array.
"""

import numpy as _np

def random(shape, chunks=None, dtype=None):
    del chunks
    return _np.empty(shape, dtype=dtype)
