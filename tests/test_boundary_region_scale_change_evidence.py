"""Tests for Task 9.1.16 scale-wise temporal change evidence."""

from dataclasses import replace

import numpy as np
import pytest

from analysis.unit.boundary_region import (
    RobustScaleNormalization,
    ScaleChangeEvidence,
    calculate_scale_change_evidence,
)


def make_normalization(
    normalized_magnitude: np.ndarray,
    magnitude_mad: np.ndarray | None = None,
) -> RobustScaleNormalization:
    """Construct a consistent Task 9.1.15 result for testing."""
    normalized_magnitude = np.asarray(
        normalized_magnitude,
        dtype=np.float64,
    )

    if normalized_magnitude.ndim != 2:
        raise ValueError(
            "test normalized_magnitude must be two-dimensional"
        )

    scale_count = normalized_magnitude.shape[0]

    if magnitude_mad is None:
        magnitude_mad = np.ones(
            scale_count,
            dtype=np.float64,
        )
    else:
        magnitude_mad = np.asarray(
            magnitude_mad,
            dtype=np.float64,
        )

    zero_mad_mask = np.asarray(
        magnitude_mad == 0.0,
        dtype=np.bool_,
    )
    valid_scale_mask = np.asarray(
        np.logical_not(zero_mad_mask),
        dtype=np.bool_,
    )

    return RobustScaleNormalization(
        magnitude_median=np.zeros(
            scale_count,
            dtype=np.float64,
        ),
        magnitude_mad=magnitude_mad,
        normalized_magnitude=normalized_magnitude,
        valid_scale_mask=valid_scale_mask,
        zero_mad_mask=zero_mad_mask,
    )


def test_basic_backward_absolute_difference() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [-2.0, -1.0, 0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
    )

    result = calculate_scale_change_evidence(
        normalization
    )

    assert isinstance(
        result,
        ScaleChangeEvidence,
    )

    np.testing.assert_array_equal(
        result.change_evidence,
        np.asarray(
            [
                [0.0, 1.0, 1.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        ),
    )


def test_unchanged_sequence_has_zero_change() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [3.0, 3.0, 3.0, 3.0],
            ],
            dtype=np.float64,
        )
    )

    result = calculate_scale_change_evidence(
        normalization
    )

    np.testing.assert_array_equal(
        result.change_evidence,
        np.zeros(
            (1, 4),
            dtype=np.float64,
        ),
    )


def test_sign_reversal_uses_absolute_difference() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [-2.0, 2.0, -2.0],
            ],
            dtype=np.float64,
        )
    )

    result = calculate_scale_change_evidence(
        normalization
    )

    np.testing.assert_array_equal(
        result.change_evidence,
        np.asarray(
            [
                [0.0, 4.0, 4.0],
            ],
            dtype=np.float64,
        ),
    )


def test_scales_are_processed_independently() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [0.0, 1.0, 3.0],
                [5.0, 2.0, 2.0],
            ],
            dtype=np.float64,
        )
    )

    result = calculate_scale_change_evidence(
        normalization
    )

    np.testing.assert_array_equal(
        result.change_evidence,
        np.asarray(
            [
                [0.0, 1.0, 2.0],
                [0.0, 3.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )


def test_frame_zero_is_always_zero() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [100.0, -50.0, 20.0],
                [-100.0, 50.0, -20.0],
            ],
            dtype=np.float64,
        )
    )

    result = calculate_scale_change_evidence(
        normalization
    )

    np.testing.assert_array_equal(
        result.change_evidence[:, 0],
        np.zeros(
            2,
            dtype=np.float64,
        ),
    )


def test_single_frame_input_produces_zero_change() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [10.0],
                [-3.0],
                [0.0],
            ],
            dtype=np.float64,
        )
    )

    result = calculate_scale_change_evidence(
        normalization
    )

    assert result.change_evidence.shape == (3, 1)

    np.testing.assert_array_equal(
        result.change_evidence,
        np.zeros(
            (3, 1),
            dtype=np.float64,
        ),
    )


def test_zero_mad_scale_produces_zero_change() -> None:
    normalization = make_normalization(
        normalized_magnitude=np.asarray(
            [
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        magnitude_mad=np.asarray(
            [0.0],
            dtype=np.float64,
        ),
    )

    result = calculate_scale_change_evidence(
        normalization
    )

    np.testing.assert_array_equal(
        result.change_evidence,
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


def test_valid_and_zero_mad_scales_may_coexist() -> None:
    normalization = make_normalization(
        normalized_magnitude=np.asarray(
            [
                [-2.0, -1.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0],
                [5.0, 2.0, 2.0, -1.0],
            ],
            dtype=np.float64,
        ),
        magnitude_mad=np.asarray(
            [1.0, 0.0, 2.0],
            dtype=np.float64,
        ),
    )

    result = calculate_scale_change_evidence(
        normalization
    )

    np.testing.assert_array_equal(
        result.change_evidence,
        np.asarray(
            [
                [0.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 3.0, 0.0, 3.0],
            ],
            dtype=np.float64,
        ),
    )
    np.testing.assert_array_equal(
        result.valid_scale_mask,
        np.asarray(
            [True, False, True],
            dtype=np.bool_,
        ),
    )
    np.testing.assert_array_equal(
        result.zero_mad_mask,
        np.asarray(
            [False, True, False],
            dtype=np.bool_,
        ),
    )


def test_output_shape_matches_normalized_magnitude() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [0.0, 1.0, 2.0, 3.0],
                [3.0, 2.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
    )

    result = calculate_scale_change_evidence(
        normalization
    )

    assert (
        result.change_evidence.shape
        == normalization.normalized_magnitude.shape
    )
    assert result.valid_scale_mask.shape == (2,)
    assert result.zero_mad_mask.shape == (2,)


def test_output_dtypes_are_fixed() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [0.0, 1.0, 2.0],
                [2.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
    )

    result = calculate_scale_change_evidence(
        normalization
    )

    assert result.change_evidence.dtype == np.float64
    assert result.valid_scale_mask.dtype == np.bool_
    assert result.zero_mad_mask.dtype == np.bool_


def test_change_evidence_is_finite() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [-10.0, 5.0, 20.0],
                [100.0, 0.0, -100.0],
            ],
            dtype=np.float64,
        )
    )

    result = calculate_scale_change_evidence(
        normalization
    )

    assert np.all(
        np.isfinite(result.change_evidence)
    )


def test_change_evidence_is_non_negative() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [5.0, 2.0, -3.0, 4.0],
                [-5.0, -2.0, 3.0, -4.0],
            ],
            dtype=np.float64,
        )
    )

    result = calculate_scale_change_evidence(
        normalization
    )

    assert np.all(
        result.change_evidence >= 0.0
    )


def test_result_masks_match_normalization_masks() -> None:
    normalization = make_normalization(
        normalized_magnitude=np.asarray(
            [
                [0.0, 1.0, 2.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        magnitude_mad=np.asarray(
            [1.0, 0.0],
            dtype=np.float64,
        ),
    )

    result = calculate_scale_change_evidence(
        normalization
    )

    np.testing.assert_array_equal(
        result.valid_scale_mask,
        normalization.valid_scale_mask,
    )
    np.testing.assert_array_equal(
        result.zero_mad_mask,
        normalization.zero_mad_mask,
    )


def test_result_masks_do_not_share_memory_with_input() -> None:
    normalization = make_normalization(
        normalized_magnitude=np.asarray(
            [
                [0.0, 1.0, 2.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        magnitude_mad=np.asarray(
            [1.0, 0.0],
            dtype=np.float64,
        ),
    )

    result = calculate_scale_change_evidence(
        normalization
    )

    assert not np.shares_memory(
        result.valid_scale_mask,
        normalization.valid_scale_mask,
    )
    assert not np.shares_memory(
        result.zero_mad_mask,
        normalization.zero_mad_mask,
    )


def test_input_arrays_are_not_modified() -> None:
    normalization = make_normalization(
        normalized_magnitude=np.asarray(
            [
                [-2.0, -1.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        magnitude_mad=np.asarray(
            [1.0, 0.0],
            dtype=np.float64,
        ),
    )

    original_median = (
        normalization.magnitude_median.copy()
    )
    original_mad = normalization.magnitude_mad.copy()
    original_normalized = (
        normalization.normalized_magnitude.copy()
    )
    original_valid = (
        normalization.valid_scale_mask.copy()
    )
    original_zero_mad = (
        normalization.zero_mad_mask.copy()
    )

    calculate_scale_change_evidence(
        normalization
    )

    np.testing.assert_array_equal(
        normalization.magnitude_median,
        original_median,
    )
    np.testing.assert_array_equal(
        normalization.magnitude_mad,
        original_mad,
    )
    np.testing.assert_array_equal(
        normalization.normalized_magnitude,
        original_normalized,
    )
    np.testing.assert_array_equal(
        normalization.valid_scale_mask,
        original_valid,
    )
    np.testing.assert_array_equal(
        normalization.zero_mad_mask,
        original_zero_mad,
    )


def test_repeated_call_is_deterministic() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [-2.0, -1.0, 0.0, 1.0],
                [3.0, 1.0, 4.0, -2.0],
            ],
            dtype=np.float64,
        )
    )

    first = calculate_scale_change_evidence(
        normalization
    )
    second = calculate_scale_change_evidence(
        normalization
    )

    np.testing.assert_array_equal(
        first.change_evidence,
        second.change_evidence,
    )
    np.testing.assert_array_equal(
        first.valid_scale_mask,
        second.valid_scale_mask,
    )
    np.testing.assert_array_equal(
        first.zero_mad_mask,
        second.zero_mad_mask,
    )


def test_input_must_be_robust_scale_normalization() -> None:
    with pytest.raises(
        TypeError,
        match="RobustScaleNormalization",
    ):
        calculate_scale_change_evidence(
            np.zeros(
                (2, 3),
                dtype=np.float64,
            )
        )


def test_non_float64_normalized_magnitude_is_rejected() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        normalization,
        normalized_magnitude=np.asarray(
            [
                [0.0, 1.0, 2.0],
            ],
            dtype=np.float32,
        ),
    )

    with pytest.raises(
        ValueError,
        match="normalized_magnitude dtype must be float64",
    ):
        calculate_scale_change_evidence(
            invalid
        )


@pytest.mark.parametrize(
    "normalized_magnitude",
    [
        np.asarray(
            [0.0, 1.0, 2.0],
            dtype=np.float64,
        ),
        np.zeros(
            (1, 2, 3),
            dtype=np.float64,
        ),
    ],
)
def test_non_two_dimensional_normalized_magnitude_is_rejected(
    normalized_magnitude: np.ndarray,
) -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        normalization,
        normalized_magnitude=normalized_magnitude,
    )

    with pytest.raises(
        ValueError,
        match="scale_count, frame_count",
    ):
        calculate_scale_change_evidence(
            invalid
        )


def test_empty_scale_axis_is_rejected() -> None:
    normalization = RobustScaleNormalization(
        magnitude_median=np.empty(
            (0,),
            dtype=np.float64,
        ),
        magnitude_mad=np.empty(
            (0,),
            dtype=np.float64,
        ),
        normalized_magnitude=np.empty(
            (0, 3),
            dtype=np.float64,
        ),
        valid_scale_mask=np.empty(
            (0,),
            dtype=np.bool_,
        ),
        zero_mad_mask=np.empty(
            (0,),
            dtype=np.bool_,
        ),
    )

    with pytest.raises(
        ValueError,
        match="at least one scale",
    ):
        calculate_scale_change_evidence(
            normalization
        )


def test_empty_frame_axis_is_rejected() -> None:
    normalization = RobustScaleNormalization(
        magnitude_median=np.asarray(
            [0.0],
            dtype=np.float64,
        ),
        magnitude_mad=np.asarray(
            [1.0],
            dtype=np.float64,
        ),
        normalized_magnitude=np.empty(
            (1, 0),
            dtype=np.float64,
        ),
        valid_scale_mask=np.asarray(
            [True],
            dtype=np.bool_,
        ),
        zero_mad_mask=np.asarray(
            [False],
            dtype=np.bool_,
        ),
    )

    with pytest.raises(
        ValueError,
        match="at least one frame",
    ):
        calculate_scale_change_evidence(
            normalization
        )


@pytest.mark.parametrize(
    (
        "field_name",
        "invalid_value",
        "message",
    ),
    [
        (
            "magnitude_median",
            np.asarray(
                [0.0, 0.0],
                dtype=np.float64,
            ),
            "magnitude_median has invalid shape",
        ),
        (
            "magnitude_mad",
            np.asarray(
                [1.0, 1.0],
                dtype=np.float64,
            ),
            "magnitude_mad has invalid shape",
        ),
        (
            "valid_scale_mask",
            np.asarray(
                [True, True],
                dtype=np.bool_,
            ),
            "valid_scale_mask has invalid shape",
        ),
        (
            "zero_mad_mask",
            np.asarray(
                [False, False],
                dtype=np.bool_,
            ),
            "zero_mad_mask has invalid shape",
        ),
    ],
)
def test_scale_vector_shape_mismatch_is_rejected(
    field_name: str,
    invalid_value: np.ndarray,
    message: str,
) -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        normalization,
        **{
            field_name: invalid_value,
        },
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        calculate_scale_change_evidence(
            invalid
        )


def test_non_float64_magnitude_median_is_rejected() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        normalization,
        magnitude_median=np.asarray(
            [0.0],
            dtype=np.float32,
        ),
    )

    with pytest.raises(
        ValueError,
        match="magnitude_median dtype must be float64",
    ):
        calculate_scale_change_evidence(
            invalid
        )


def test_non_float64_magnitude_mad_is_rejected() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        normalization,
        magnitude_mad=np.asarray(
            [1.0],
            dtype=np.float32,
        ),
    )

    with pytest.raises(
        ValueError,
        match="magnitude_mad dtype must be float64",
    ):
        calculate_scale_change_evidence(
            invalid
        )


def test_non_boolean_valid_scale_mask_is_rejected() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        normalization,
        valid_scale_mask=np.asarray(
            [1],
            dtype=np.int64,
        ),
    )

    with pytest.raises(
        ValueError,
        match="valid_scale_mask dtype must be bool",
    ):
        calculate_scale_change_evidence(
            invalid
        )


def test_non_boolean_zero_mad_mask_is_rejected() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        normalization,
        zero_mad_mask=np.asarray(
            [0],
            dtype=np.int64,
        ),
    )

    with pytest.raises(
        ValueError,
        match="zero_mad_mask dtype must be bool",
    ):
        calculate_scale_change_evidence(
            invalid
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "magnitude_median",
        "magnitude_mad",
        "normalized_magnitude",
    ],
)
@pytest.mark.parametrize(
    "non_finite_value",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_non_finite_input_array_is_rejected(
    field_name: str,
    non_finite_value: float,
) -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
    )

    if field_name == "normalized_magnitude":
        invalid_value = (
            normalization.normalized_magnitude.copy()
        )
        invalid_value[0, 1] = non_finite_value
    else:
        invalid_value = np.asarray(
            [non_finite_value],
            dtype=np.float64,
        )

    invalid = replace(
        normalization,
        **{
            field_name: invalid_value,
        },
    )

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        calculate_scale_change_evidence(
            invalid
        )


def test_negative_magnitude_mad_is_rejected() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        normalization,
        magnitude_mad=np.asarray(
            [-1.0],
            dtype=np.float64,
        ),
    )

    with pytest.raises(
        ValueError,
        match="negative",
    ):
        calculate_scale_change_evidence(
            invalid
        )


def test_zero_mad_mask_must_match_magnitude_mad() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        normalization,
        zero_mad_mask=np.asarray(
            [True],
            dtype=np.bool_,
        ),
        valid_scale_mask=np.asarray(
            [False],
            dtype=np.bool_,
        ),
    )

    with pytest.raises(
        ValueError,
        match="zero_mad_mask does not match",
    ):
        calculate_scale_change_evidence(
            invalid
        )


def test_valid_mask_must_be_inverse_of_zero_mad_mask() -> None:
    normalization = make_normalization(
        np.asarray(
            [
                [0.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        normalization,
        valid_scale_mask=np.asarray(
            [False],
            dtype=np.bool_,
        ),
    )

    with pytest.raises(
        ValueError,
        match="logical inverse",
    ):
        calculate_scale_change_evidence(
            invalid
        )


def test_zero_mad_scale_must_have_zero_normalized_values() -> None:
    normalization = RobustScaleNormalization(
        magnitude_median=np.asarray(
            [1.0],
            dtype=np.float64,
        ),
        magnitude_mad=np.asarray(
            [0.0],
            dtype=np.float64,
        ),
        normalized_magnitude=np.asarray(
            [
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        ),
        valid_scale_mask=np.asarray(
            [False],
            dtype=np.bool_,
        ),
        zero_mad_mask=np.asarray(
            [True],
            dtype=np.bool_,
        ),
    )

    with pytest.raises(
        ValueError,
        match="all-zero normalized magnitude",
    ):
        calculate_scale_change_evidence(
            normalization
        )
