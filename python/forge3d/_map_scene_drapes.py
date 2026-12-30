"""Pack consecutive, spatially separate terrain drapes for the native overlay pass."""
from __future__ import annotations

import numpy as np

from ._rgba_composite import RgbaLayer


class DrapeCanvas:
    """Track clipped writes to a reusable, initially transparent working layer.

    All precise drawing primitives request a clipped region before blending.
    Keep the global coordinates, including when a stroke crosses a viewport
    edge. Only the touched rectangle needs clearing and scanning for coverage.
    """

    def __init__(self, canvas):
        self.canvas = canvas
        self.linear = isinstance(canvas, RgbaLayer)
        self.pixels = canvas.data if self.linear else canvas
        self.shape = self.pixels.shape
        self.bounds = None
        self.batch = None
        self.occupied = np.zeros(self.shape[:2], dtype=bool)

    def __getitem__(self, region):
        rows, cols = region
        bounds = (rows.start, rows.stop, cols.start, cols.stop)
        if self.bounds is None:
            self.bounds = bounds
        else:
            top, bottom, left, right = self.bounds
            self.bounds = (min(top, rows.start), max(bottom, rows.stop),
                           min(left, cols.start), max(right, cols.stop))
        return self.canvas.region(rows, cols) if self.linear else self.pixels[region]

    def clear(self):
        if self.bounds is not None:
            top, bottom, left, right = self.bounds
            self.pixels[top:bottom, left:right] = 0
            self.bounds = None

    def coverage(self):
        top, bottom, left, right = self.bounds or (0, 0, 0, 0)
        yy, xx = np.nonzero(self.pixels[top:bottom, left:right, 3])
        return yy + top, xx + left

    def prepare(self, batches, layer_id, terrain_depth):
        """Return the destination depth plane before applying per-feature occlusion."""
        top, bottom, left, right = self.bounds
        # The overlay texture uses a linear sampler. Never share a batch if a
        # filter footprint could reach two features. Check before occlusion so
        # hidden coverage cannot overwrite another feature's authored depth.
        nearby = self.occupied[max(0, top-2):bottom+2, max(0, left-2):right+2]
        if self.batch is None or nearby.any():
            self.occupied.fill(False)
            self.batch = {
                'rgba': np.zeros(self.shape, dtype=np.float32 if self.linear else np.uint8),
                'depth': terrain_depth.copy(), 'linear_light': self.linear,
                'depth_test': True, 'layer': str(layer_id), 'terrain_draped': True,
            }
            batches.append(self.batch)
        self.occupied[top:bottom, left:right] = True
        return self.batch['depth']

    def publish(self):
        top, bottom, left, right = self.bounds
        self.batch['rgba'][top:bottom, left:right] = self.pixels[top:bottom, left:right]
        self.clear()
