"""A normal-free pixel is sky, not a black denoising sample."""
import numpy as np
import pytest
from forge3d.denoise import atrous_denoise


@pytest.mark.parametrize("sky_rows", [4, 8], ids=["mixed-guidance", "all-sky"])
def test_atrous_preserves_every_unguided_sky_pixel(sky_rows):
    rows, cols = np.mgrid[:8, :12]
    color = np.stack((rows / 8, cols / 12, (rows + cols) / 20), axis=-1).astype(np.float32)
    normal = np.zeros_like(color)
    normal[sky_rows:, :, 2] = 1
    result = atrous_denoise(color, normal=normal)
    np.testing.assert_array_equal(result[:sky_rows], color[:sky_rows])
    assert np.isfinite(result).all()
