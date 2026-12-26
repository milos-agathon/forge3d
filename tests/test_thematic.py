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


@pytest.mark.parametrize(
    "values, expected",
    [
        ([0, 1, 2], [0]),  # two equally good splits, earliest one wins
        ([1, 2, 3, 4, 5], [1, 3]),  # ties across more than one group
        ([10, 11, 12, 13], [10, 11, 12]),  # one value per class
        # Preserve the scalar right-to-left accumulation order even when
        # subtracting large nearly equal sums loses precision.
        (1e8 + np.arange(8), [100000001, 100000004]),
    ],
)
def test_jenks_breaks_preserve_ties_and_rounding(values, expected):
    result = thematic.classify(values[::-1], scheme="natural-breaks", k=len(expected) + 1)
    np.testing.assert_array_equal(result["bins"], expected)
    assert result["scheme"] == "jenks"


def test_jenks_skips_nodata_and_keeps_right_closed_groups():
    values = np.array([[12, np.nan, 2, 1], [-9999, 10, 2, np.inf]])
    result = thematic.classify(values, scheme="jenks", k=2, nodata=-9999)
    np.testing.assert_array_equal(result["bins"], [2])
    np.testing.assert_array_equal(result["classes"], [[2, 0, 1, 1], [0, 2, 1, 0]])
    assert [row["count"] for row in result["class_table"]] == [3, 2]
    assert result["nodata_count"] == 3


def test_jenks_duplicate_breaks_still_raise():
    with pytest.raises(ValueError, match="jenks produced duplicate bins"):
        thematic.classify([1, 1, 1, 1], scheme="jenks", k=3)


@pytest.mark.parametrize(
    "values, expected",
    [
        ([-1e160, 1, 1, 2], -1e160),  # a finite split remains
        ([1, 2, 3, 1e180], 3.0),  # all candidate variances overflow
    ],
)
def test_jenks_keeps_scalar_split_when_squared_values_overflow(values, expected):
    with np.errstate(over="ignore", invalid="ignore"):
        result = thematic.classify(values, scheme="jenks", k=2)
    np.testing.assert_array_equal(result["bins"], [expected])
    assert result["valid_count"] == 4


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
