import numpy as np
import pytest

from forge3d import thematic


def test_equal_interval_classify_returns_bins_and_classes():
    result = thematic.classify([0, 5, 10, 15], scheme="equal_interval", k=3)

    np.testing.assert_allclose(result["bins"], np.array([5.0, 10.0], dtype=np.float64))
    np.testing.assert_array_equal(result["classes"], np.array([1, 2, 3, 3], dtype=np.uint16))
    assert result["scheme"] == "equal_interval"
    assert result["valid_count"] == 4


def test_quantile_classify_uses_distribution_breaks():
    result = thematic.classify([1, 2, 3, 100], scheme="quantile", k=2)

    np.testing.assert_allclose(result["bins"], np.array([2.5], dtype=np.float64))
    np.testing.assert_array_equal(result["classes"], np.array([1, 1, 2, 2], dtype=np.uint16))


def test_jenks_classify_finds_natural_gap():
    result = thematic.classify([1, 2, 2, 3, 4, 10, 11, 12, 12], scheme="jenks", k=2)

    np.testing.assert_allclose(result["bins"], np.array([4.0], dtype=np.float64))
    np.testing.assert_array_equal(result["classes"], np.array([1, 1, 1, 1, 1, 2, 2, 2, 2]))


def test_classify_preserves_shape_and_nodata_zero_class():
    values = np.array([[1.0, -9999.0], [np.nan, 9.0]], dtype=np.float32)

    result = thematic.classify(values, scheme="equal_interval", k=2, nodata=-9999.0)

    assert result["classes"].shape == values.shape
    np.testing.assert_array_equal(result["classes"], np.array([[1, 0], [0, 2]], dtype=np.uint16))
    assert result["nodata_count"] == 2


def test_apply_palette_binds_class_ids_to_rgba():
    classes = np.array([[0, 1, 2]], dtype=np.uint16)
    colors = [(255, 0, 0), (0, 255, 0, 128)]

    rgba = thematic.apply_palette(classes, colors)

    np.testing.assert_array_equal(
        rgba,
        np.array([[[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 128]]], dtype=np.uint8),
    )


def test_classify_rejects_bad_inputs():
    with pytest.raises(ValueError, match="k"):
        thematic.classify([1, 2, 3], k=1)
    with pytest.raises(ValueError, match="scheme"):
        thematic.classify([1, 2, 3], scheme="bad", k=2)
    with pytest.raises(ValueError, match="empty"):
        thematic.classify([np.nan], k=2)


@pytest.mark.parametrize("dtype", [np.int8, np.int64, np.uint16, np.uint64])
def test_palette_distinguishes_unknown_ids_from_custom_nodata(dtype):
    low = -1 if np.issubdtype(dtype, np.signedinteger) else 3
    classes = np.array([[0, 1, 2], [low, 3, np.iinfo(dtype).max]], dtype=dtype).T
    classes.flags.writeable = False
    rgba = thematic.apply_palette(
        classes, [(10, 20, 30), (40, 50, 60, 70)], nodata_color=(1, 2, 3, 4)
    )
    assert rgba.dtype == np.uint8
    assert rgba.flags.c_contiguous
    assert rgba.shape == (3, 2, 4)
    np.testing.assert_array_equal(rgba[:, 0], [[1, 2, 3, 4], [10, 20, 30, 255], [40, 50, 60, 70]])
    np.testing.assert_array_equal(rgba[:, 1], 0)


def test_palette_supports_scalar_and_empty_classes_and_validates_unused_colors():
    np.testing.assert_array_equal(thematic.apply_palette(0, [], nodata_color=(1, 2, 3)), [1, 2, 3, 255])
    np.testing.assert_array_equal(thematic.apply_palette(8, []), [0, 0, 0, 0])
    empty = np.empty((0, 4), dtype=np.int16)
    assert thematic.apply_palette(empty, []).shape == (0, 4, 4)
    with pytest.raises(ValueError, match="RGB or RGBA"):
        thematic.apply_palette(empty, [(1, 2)])


def test_palette_does_not_round_non_integer_classes():
    rgba = thematic.apply_palette([1.0, 1.5, np.nan], [(5, 6, 7)])
    np.testing.assert_array_equal(rgba, [[5, 6, 7, 255], [0, 0, 0, 0], [0, 0, 0, 0]])


@pytest.mark.parametrize("dtype", [">u2", "<u2"])
def test_palette_preserves_channels_for_reversed_multibyte_indices(dtype):
    colors = [(i % 256, i // 256, 91, 13) for i in range(1, 258)]
    classes = np.array([0, 1, 256, 257, 258], dtype=dtype)[::-1]
    original = classes.copy()
    rgba = thematic.apply_palette(classes, colors, nodata_color=(3, 5, 7, 11))
    np.testing.assert_array_equal(rgba, [
        (0, 0, 0, 0), (1, 1, 91, 13), (0, 1, 91, 13),
        (1, 0, 91, 13), (3, 5, 7, 11),
    ])
    assert rgba.flags.c_contiguous
    np.testing.assert_array_equal(classes, original)
