"""Tests for Task 9.1.15 scale-wise robust normalization."""

import numpy as np
import pytest

from analysis.unit.boundary_region import (
    RobustScaleNormalization,
    normalize_scale_magnitude_robustly,
)


def test_basic_scale_normalization() -> None:
    """A simple scale must have median 3 and raw MAD 1."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
        ],
        dtype=np.float64,
    )

    result = normalize_scale_magnitude_robustly(
        magnitude
    )

    assert isinstance(
        result,
        RobustScaleNormalization,
    )

    np.testing.assert_array_equal(
        result.magnitude_median,
        np.asarray(
            [3.0],
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.magnitude_mad,
        np.asarray(
            [1.0],
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.normalized_magnitude,
        np.asarray(
            [
                [-2.0, -1.0, 0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.valid_scale_mask,
        np.asarray(
            [True],
            dtype=np.bool_,
        ),
    )

    np.testing.assert_array_equal(
        result.zero_mad_mask,
        np.asarray(
            [False],
            dtype=np.bool_,
        ),
    )


def test_scales_are_normalized_independently() -> None:
    """Normalization must operate along each scale's time axis."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [10.0, 20.0, 30.0, 40.0, 50.0],
        ],
        dtype=np.float64,
    )

    result = normalize_scale_magnitude_robustly(
        magnitude
    )

    np.testing.assert_array_equal(
        result.magnitude_median,
        np.asarray(
            [3.0, 30.0],
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.magnitude_mad,
        np.asarray(
            [1.0, 10.0],
            dtype=np.float64,
        ),
    )

    expected_normalized = np.asarray(
        [
            [-2.0, -1.0, 0.0, 1.0, 2.0],
            [-2.0, -1.0, 0.0, 1.0, 2.0],
        ],
        dtype=np.float64,
    )

    np.testing.assert_array_equal(
        result.normalized_magnitude,
        expected_normalized,
    )


def test_even_frame_count_uses_numpy_median() -> None:
    """Even-length sequences must use the midpoint median."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 3.0, 4.0],
        ],
        dtype=np.float64,
    )

    result = normalize_scale_magnitude_robustly(
        magnitude
    )

    np.testing.assert_array_equal(
        result.magnitude_median,
        np.asarray(
            [2.5],
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.magnitude_mad,
        np.asarray(
            [1.0],
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.normalized_magnitude,
        np.asarray(
            [
                [-1.5, -0.5, 0.5, 1.5],
            ],
            dtype=np.float64,
        ),
    )


def test_constant_scale_uses_zero_activity_policy() -> None:
    """A constant scale must have zero MAD and zero output."""
    magnitude = np.asarray(
        [
            [3.0, 3.0, 3.0, 3.0],
        ],
        dtype=np.float64,
    )

    result = normalize_scale_magnitude_robustly(
        magnitude
    )

    np.testing.assert_array_equal(
        result.magnitude_median,
        np.asarray(
            [3.0],
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.magnitude_mad,
        np.asarray(
            [0.0],
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.normalized_magnitude,
        np.zeros(
            (1, 4),
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.valid_scale_mask,
        np.asarray(
            [False],
            dtype=np.bool_,
        ),
    )

    np.testing.assert_array_equal(
        result.zero_mad_mask,
        np.asarray(
            [True],
            dtype=np.bool_,
        ),
    )


def test_nonconstant_zero_mad_scale_uses_zero_activity() -> None:
    """A nonconstant scale may still have raw MAD equal to zero."""
    magnitude = np.asarray(
        [
            [1.0, 1.0, 1.0, 1.0, 2.0, 20.0],
        ],
        dtype=np.float64,
    )

    result = normalize_scale_magnitude_robustly(
        magnitude
    )

    np.testing.assert_array_equal(
        result.magnitude_median,
        np.asarray(
            [1.0],
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.magnitude_mad,
        np.asarray(
            [0.0],
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.normalized_magnitude,
        np.zeros(
            (1, 6),
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.valid_scale_mask,
        np.asarray(
            [False],
            dtype=np.bool_,
        ),
    )

    np.testing.assert_array_equal(
        result.zero_mad_mask,
        np.asarray(
            [True],
            dtype=np.bool_,
        ),
    )


def test_mixed_valid_and_zero_mad_scales() -> None:
    """Valid, constant and nonconstant-zero-MAD scales may coexist."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [3.0, 3.0, 3.0, 3.0, 3.0],
            [1.0, 1.0, 1.0, 2.0, 20.0],
        ],
        dtype=np.float64,
    )

    result = normalize_scale_magnitude_robustly(
        magnitude
    )

    np.testing.assert_array_equal(
        result.magnitude_median,
        np.asarray(
            [3.0, 3.0, 1.0],
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.magnitude_mad,
        np.asarray(
            [1.0, 0.0, 0.0],
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.normalized_magnitude,
        np.asarray(
            [
                [-2.0, -1.0, 0.0, 1.0, 2.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )

    np.testing.assert_array_equal(
        result.valid_scale_mask,
        np.asarray(
            [True, False, False],
            dtype=np.bool_,
        ),
    )

    np.testing.assert_array_equal(
        result.zero_mad_mask,
        np.asarray(
            [False, True, True],
            dtype=np.bool_,
        ),
    )


def test_valid_normalized_scales_have_zero_median() -> None:
    """Every valid normalized scale must have median near zero."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 4.0, 8.0, 16.0],
            [2.0, 3.0, 7.0, 15.0, 31.0],
            [10.0, 20.0, 30.0, 50.0, 90.0],
        ],
        dtype=np.float64,
    )

    result = normalize_scale_magnitude_robustly(
        magnitude
    )

    valid_values = result.normalized_magnitude[
        result.valid_scale_mask,
        :,
    ]

    normalized_medians = np.median(
        valid_values,
        axis=1,
    )

    np.testing.assert_allclose(
        normalized_medians,
        np.zeros(
            normalized_medians.shape,
            dtype=np.float64,
        ),
        rtol=1.0e-10,
        atol=1.0e-12,
    )


def test_valid_normalized_scales_have_unit_raw_mad() -> None:
    """Every valid normalized scale must have raw MAD near one."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 4.0, 8.0, 16.0],
            [2.0, 3.0, 7.0, 15.0, 31.0],
            [10.0, 20.0, 30.0, 50.0, 90.0],
        ],
        dtype=np.float64,
    )

    result = normalize_scale_magnitude_robustly(
        magnitude
    )

    valid_values = result.normalized_magnitude[
        result.valid_scale_mask,
        :,
    ]

    normalized_medians = np.median(
        valid_values,
        axis=1,
    )

    normalized_mads = np.median(
        np.abs(
            valid_values
            - normalized_medians[:, None]
        ),
        axis=1,
    )

    np.testing.assert_allclose(
        normalized_mads,
        np.ones(
            normalized_mads.shape,
            dtype=np.float64,
        ),
        rtol=1.0e-10,
        atol=1.0e-12,
    )


def test_raw_mad_is_not_multiplied_by_consistency_factor() -> None:
    """Task 9.1.15 must use raw MAD without a 1.4826 factor."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
        ],
        dtype=np.float64,
    )

    result = normalize_scale_magnitude_robustly(
        magnitude
    )

    assert result.magnitude_mad[0] == 1.0

    assert not np.isclose(
        result.magnitude_mad[0],
        1.4826,
        rtol=0.0,
        atol=1.0e-12,
    )


def test_normalized_values_preserve_sign() -> None:
    """Values below the temporal median must remain negative."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
        ],
        dtype=np.float64,
    )

    result = normalize_scale_magnitude_robustly(
        magnitude
    )

    assert np.any(
        result.normalized_magnitude < 0.0
    )
    assert np.any(
        result.normalized_magnitude == 0.0
    )
    assert np.any(
        result.normalized_magnitude > 0.0
    )


def test_result_shapes_and_dtypes() -> None:
    """All arrays must have the fixed Task 9.1.15 layout."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 3.0, 4.0],
            [10.0, 20.0, 30.0, 40.0],
        ],
        dtype=np.float64,
    )

    result = normalize_scale_magnitude_robustly(
        magnitude
    )

    assert result.magnitude_median.shape == (2,)
    assert result.magnitude_mad.shape == (2,)
    assert result.normalized_magnitude.shape == (2, 4)
    assert result.valid_scale_mask.shape == (2,)
    assert result.zero_mad_mask.shape == (2,)

    assert result.magnitude_median.dtype == np.float64
    assert result.magnitude_mad.dtype == np.float64
    assert result.normalized_magnitude.dtype == np.float64
    assert result.valid_scale_mask.dtype == np.bool_
    assert result.zero_mad_mask.dtype == np.bool_


def test_all_outputs_are_finite() -> None:
    """Zero-MAD handling must not produce NaN or infinity."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [3.0, 3.0, 3.0, 3.0, 3.0],
            [1.0, 1.0, 1.0, 2.0, 20.0],
        ],
        dtype=np.float64,
    )

    result = normalize_scale_magnitude_robustly(
        magnitude
    )

    assert np.all(
        np.isfinite(result.magnitude_median)
    )
    assert np.all(
        np.isfinite(result.magnitude_mad)
    )
    assert np.all(
        np.isfinite(result.normalized_magnitude)
    )


def test_valid_mask_is_inverse_of_zero_mad_mask() -> None:
    """The two scale masks must be exact logical inverses."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [3.0, 3.0, 3.0, 3.0, 3.0],
            [1.0, 1.0, 1.0, 2.0, 20.0],
        ],
        dtype=np.float64,
    )

    result = normalize_scale_magnitude_robustly(
        magnitude
    )

    np.testing.assert_array_equal(
        result.valid_scale_mask,
        np.logical_not(
            result.zero_mad_mask
        ),
    )


def test_input_array_is_not_modified() -> None:
    """Normalization must not mutate the source magnitude."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [10.0, 20.0, 30.0, 40.0, 50.0],
        ],
        dtype=np.float64,
    )

    original = magnitude.copy()

    normalize_scale_magnitude_robustly(
        magnitude
    )

    np.testing.assert_array_equal(
        magnitude,
        original,
    )


def test_deterministic_repeated_call() -> None:
    """Repeated calls with the same input must be identical."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 4.0, 8.0, 16.0],
            [3.0, 3.0, 3.0, 3.0, 3.0],
        ],
        dtype=np.float64,
    )

    first = normalize_scale_magnitude_robustly(
        magnitude
    )
    second = normalize_scale_magnitude_robustly(
        magnitude
    )

    np.testing.assert_array_equal(
        first.magnitude_median,
        second.magnitude_median,
    )
    np.testing.assert_array_equal(
        first.magnitude_mad,
        second.magnitude_mad,
    )
    np.testing.assert_array_equal(
        first.normalized_magnitude,
        second.normalized_magnitude,
    )
    np.testing.assert_array_equal(
        first.valid_scale_mask,
        second.valid_scale_mask,
    )
    np.testing.assert_array_equal(
        first.zero_mad_mask,
        second.zero_mad_mask,
    )


def test_non_array_input_is_rejected() -> None:
    """Python lists must not be silently converted."""
    magnitude = [
        [1.0, 2.0, 3.0],
    ]

    with pytest.raises(
        TypeError,
        match="numpy.ndarray",
    ):
        normalize_scale_magnitude_robustly(
            magnitude  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "dtype",
    [
        np.int32,
        np.int64,
        np.float16,
        np.float32,
    ],
)
def test_non_float64_dtype_is_rejected(
    dtype: np.dtype,
) -> None:
    """The public contract requires an exact float64 input."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 3.0],
        ],
        dtype=dtype,
    )

    with pytest.raises(
        TypeError,
        match="float64",
    ):
        normalize_scale_magnitude_robustly(
            magnitude
        )


@pytest.mark.parametrize(
    "magnitude",
    [
        np.asarray(
            [1.0, 2.0, 3.0],
            dtype=np.float64,
        ),
        np.zeros(
            (1, 2, 3),
            dtype=np.float64,
        ),
        np.zeros(
            (1, 1, 1, 1),
            dtype=np.float64,
        ),
    ],
)
def test_non_two_dimensional_input_is_rejected(
    magnitude: np.ndarray,
) -> None:
    """Only scale x frame arrays are accepted."""
    with pytest.raises(
        ValueError,
        match="scale_count, frame_count",
    ):
        normalize_scale_magnitude_robustly(
            magnitude
        )


def test_empty_scale_axis_is_rejected() -> None:
    """At least one scale is required."""
    magnitude = np.empty(
        (0, 5),
        dtype=np.float64,
    )

    with pytest.raises(
        ValueError,
        match="at least one scale",
    ):
        normalize_scale_magnitude_robustly(
            magnitude
        )


def test_empty_frame_axis_is_rejected() -> None:
    """At least one frame is required."""
    magnitude = np.empty(
        (3, 0),
        dtype=np.float64,
    )

    with pytest.raises(
        ValueError,
        match="at least one frame",
    ):
        normalize_scale_magnitude_robustly(
            magnitude
        )


def test_negative_magnitude_is_rejected() -> None:
    """Absolute CWT magnitude must not contain negative values."""
    magnitude = np.asarray(
        [
            [0.0, 1.0, -0.5],
        ],
        dtype=np.float64,
    )

    with pytest.raises(
        ValueError,
        match="non-negative",
    ):
        normalize_scale_magnitude_robustly(
            magnitude
        )


@pytest.mark.parametrize(
    "non_finite_value",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_non_finite_magnitude_is_rejected(
    non_finite_value: float,
) -> None:
    """NaN and positive or negative infinity are invalid."""
    magnitude = np.asarray(
        [
            [0.0, 1.0, non_finite_value],
        ],
        dtype=np.float64,
    )

    with pytest.raises(
        ValueError,
        match="finite",
    ):
        normalize_scale_magnitude_robustly(
            magnitude
        )


def test_unsupported_normalization_is_rejected() -> None:
    """Task 9.1.15 supports only median_mad."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 3.0],
        ],
        dtype=np.float64,
    )

    with pytest.raises(
        ValueError,
        match="normalization must be 'median_mad'",
    ):
        normalize_scale_magnitude_robustly(
            magnitude,
            normalization="zscore",
        )


def test_unsupported_zero_mad_policy_is_rejected() -> None:
    """Task 9.1.15 supports only zero_activity."""
    magnitude = np.asarray(
        [
            [1.0, 2.0, 3.0],
        ],
        dtype=np.float64,
    )

    with pytest.raises(
        ValueError,
        match="zero_mad_policy must be 'zero_activity'",
    ):
        normalize_scale_magnitude_robustly(
            magnitude,
            zero_mad_policy="epsilon",
        )