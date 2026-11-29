"""Tests for fixed absolute scale-change threshold policy."""

from dataclasses import replace

import numpy as np
import pytest

from analysis.unit.boundary_region import (
    DEFAULT_SCALE_CHANGE_THRESHOLD,
    ScaleChangeActivity,
    ScaleChangeEvidence,
    ScaleChangeThresholdConfig,
    classify_scale_change_activity,
)


def make_evidence(
    change_evidence: np.ndarray,
    valid_scale_mask: np.ndarray | None = None,
    zero_mad_mask: np.ndarray | None = None,
) -> ScaleChangeEvidence:
    """Construct consistent scale-change evidence for tests."""
    change_evidence = np.asarray(
        change_evidence,
        dtype=np.float64,
    )

    if change_evidence.ndim != 2:
        raise ValueError(
            "test change_evidence must be two-dimensional"
        )

    scale_count = change_evidence.shape[0]

    if valid_scale_mask is None:
        valid_scale_mask = np.ones(
            scale_count,
            dtype=np.bool_,
        )
    else:
        valid_scale_mask = np.asarray(
            valid_scale_mask,
            dtype=np.bool_,
        )

    if zero_mad_mask is None:
        zero_mad_mask = np.logical_not(
            valid_scale_mask
        )
    else:
        zero_mad_mask = np.asarray(
            zero_mad_mask,
            dtype=np.bool_,
        )

    return ScaleChangeEvidence(
        change_evidence=change_evidence,
        valid_scale_mask=valid_scale_mask,
        zero_mad_mask=zero_mad_mask,
    )


def test_config_accepts_positive_finite_threshold() -> None:
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.75,
    )

    assert config.absolute_threshold == 0.75
    assert config.threshold_policy == "fixed_absolute"
    assert config.comparison == "greater_than_or_equal"
    assert config.first_frame_policy == "inactive"
    assert config.invalid_scale_policy == "inactive"
    assert config.smoothing_policy == "none"


def test_integer_threshold_is_converted_to_float() -> None:
    config = ScaleChangeThresholdConfig(
        absolute_threshold=1,
    )

    assert config.absolute_threshold == 1.0
    assert isinstance(
        config.absolute_threshold,
        float,
    )


@pytest.mark.parametrize(
    "threshold",
    [
        0.0,
        -0.5,
        -1.0,
    ],
)
def test_non_positive_threshold_is_rejected(
    threshold: float,
) -> None:
    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        ScaleChangeThresholdConfig(
            absolute_threshold=threshold,
        )


@pytest.mark.parametrize(
    "threshold",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_non_finite_threshold_is_rejected(
    threshold: float,
) -> None:
    with pytest.raises(
        ValueError,
        match="finite",
    ):
        ScaleChangeThresholdConfig(
            absolute_threshold=threshold,
        )


def test_boolean_threshold_is_rejected() -> None:
    with pytest.raises(
        TypeError,
        match="not bool",
    ):
        ScaleChangeThresholdConfig(
            absolute_threshold=True,
        )


@pytest.mark.parametrize(
    "threshold",
    [
        None,
        "not-a-number",
        object(),
    ],
)
def test_non_numeric_threshold_is_rejected(
    threshold: object,
) -> None:
    with pytest.raises(
        TypeError,
        match="real number",
    ):
        ScaleChangeThresholdConfig(
            absolute_threshold=threshold,
        )


def test_unsupported_threshold_policy_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="threshold_policy",
    ):
        ScaleChangeThresholdConfig(
            absolute_threshold=0.5,
            threshold_policy="percentile",
        )


def test_unsupported_comparison_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="comparison",
    ):
        ScaleChangeThresholdConfig(
            absolute_threshold=0.5,
            comparison="greater_than",
        )


def test_unsupported_first_frame_policy_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="first_frame_policy",
    ):
        ScaleChangeThresholdConfig(
            absolute_threshold=0.5,
            first_frame_policy="threshold",
        )


def test_unsupported_invalid_scale_policy_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="invalid_scale_policy",
    ):
        ScaleChangeThresholdConfig(
            absolute_threshold=0.5,
            invalid_scale_policy="retain",
        )


def test_unsupported_smoothing_policy_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="smoothing_policy",
    ):
        ScaleChangeThresholdConfig(
            absolute_threshold=0.5,
            smoothing_policy="moving_average",
        )


def test_threshold_below_equal_and_above() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.49, 0.50, 0.51, 2.0],
            ],
            dtype=np.float64,
        )
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    result = classify_scale_change_activity(
        evidence,
        config,
    )

    assert isinstance(
        result,
        ScaleChangeActivity,
    )

    np.testing.assert_array_equal(
        result.change_active,
        np.asarray(
            [
                [False, False, True, True, True],
            ],
            dtype=np.bool_,
        ),
    )


def test_equality_is_active() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 1.0, 0.999999, 1.000001],
            ],
            dtype=np.float64,
        )
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=1.0,
    )

    result = classify_scale_change_activity(
        evidence,
        config,
    )

    np.testing.assert_array_equal(
        result.change_active,
        np.asarray(
            [
                [False, True, False, True],
            ],
            dtype=np.bool_,
        ),
    )


def test_frame_zero_is_always_inactive() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 1.0, 2.0],
                [0.0, 3.0, 4.0],
            ],
            dtype=np.float64,
        )
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    result = classify_scale_change_activity(
        evidence,
        config,
    )

    np.testing.assert_array_equal(
        result.change_active[:, 0],
        np.asarray(
            [False, False],
            dtype=np.bool_,
        ),
    )


def test_zero_mad_scale_is_always_inactive() -> None:
    evidence = make_evidence(
        change_evidence=np.asarray(
            [
                [0.0, 0.5, 1.0, 2.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        valid_scale_mask=np.asarray(
            [True, False],
            dtype=np.bool_,
        ),
        zero_mad_mask=np.asarray(
            [False, True],
            dtype=np.bool_,
        ),
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    result = classify_scale_change_activity(
        evidence,
        config,
    )

    np.testing.assert_array_equal(
        result.change_active,
        np.asarray(
            [
                [False, True, True, True],
                [False, False, False, False],
            ],
            dtype=np.bool_,
        ),
    )


def test_multiple_scales_are_classified_independently() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.25, 0.50, 1.00],
                [0.0, 2.00, 0.10, 0.75],
                [0.0, 0.49, 0.51, 0.00],
            ],
            dtype=np.float64,
        )
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    result = classify_scale_change_activity(
        evidence,
        config,
    )

    np.testing.assert_array_equal(
        result.change_active,
        np.asarray(
            [
                [False, False, True, True],
                [False, True, False, True],
                [False, False, True, False],
            ],
            dtype=np.bool_,
        ),
    )


def test_high_threshold_can_produce_all_inactive() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.5, 1.0],
                [0.0, 1.5, 2.0],
            ],
            dtype=np.float64,
        )
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=3.0,
    )

    result = classify_scale_change_activity(
        evidence,
        config,
    )

    assert not np.any(
        result.change_active
    )


def test_single_frame_input_is_inactive() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0],
                [0.0],
            ],
            dtype=np.float64,
        )
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    result = classify_scale_change_activity(
        evidence,
        config,
    )

    assert result.change_active.shape == (2, 1)

    np.testing.assert_array_equal(
        result.change_active,
        np.zeros(
            (2, 1),
            dtype=np.bool_,
        ),
    )


def test_output_shape_and_dtype() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.5, 1.0],
                [0.0, 1.5, 2.0],
            ],
            dtype=np.float64,
        )
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.75,
    )

    result = classify_scale_change_activity(
        evidence,
        config,
    )

    assert result.change_active.shape == (2, 3)
    assert result.valid_scale_mask.shape == (2,)
    assert result.zero_mad_mask.shape == (2,)

    assert result.change_active.dtype == np.bool_
    assert result.valid_scale_mask.dtype == np.bool_
    assert result.zero_mad_mask.dtype == np.bool_


def test_output_threshold_matches_config() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.5, 1.0],
            ],
            dtype=np.float64,
        )
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.75,
    )

    result = classify_scale_change_activity(
        evidence,
        config,
    )

    assert result.absolute_threshold == 0.75


def test_masks_are_copied_from_evidence() -> None:
    evidence = make_evidence(
        change_evidence=np.asarray(
            [
                [0.0, 1.0, 2.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        valid_scale_mask=np.asarray(
            [True, False],
            dtype=np.bool_,
        ),
        zero_mad_mask=np.asarray(
            [False, True],
            dtype=np.bool_,
        ),
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    result = classify_scale_change_activity(
        evidence,
        config,
    )

    np.testing.assert_array_equal(
        result.valid_scale_mask,
        evidence.valid_scale_mask,
    )
    np.testing.assert_array_equal(
        result.zero_mad_mask,
        evidence.zero_mad_mask,
    )

    assert not np.shares_memory(
        result.valid_scale_mask,
        evidence.valid_scale_mask,
    )
    assert not np.shares_memory(
        result.zero_mad_mask,
        evidence.zero_mad_mask,
    )


def test_input_arrays_are_not_modified() -> None:
    evidence = make_evidence(
        change_evidence=np.asarray(
            [
                [0.0, 0.5, 1.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        valid_scale_mask=np.asarray(
            [True, False],
            dtype=np.bool_,
        ),
        zero_mad_mask=np.asarray(
            [False, True],
            dtype=np.bool_,
        ),
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    original_change = evidence.change_evidence.copy()
    original_valid = evidence.valid_scale_mask.copy()
    original_zero_mad = evidence.zero_mad_mask.copy()

    classify_scale_change_activity(
        evidence,
        config,
    )

    np.testing.assert_array_equal(
        evidence.change_evidence,
        original_change,
    )
    np.testing.assert_array_equal(
        evidence.valid_scale_mask,
        original_valid,
    )
    np.testing.assert_array_equal(
        evidence.zero_mad_mask,
        original_zero_mad,
    )


def test_repeated_call_is_deterministic() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.25, 0.50, 1.00],
                [0.0, 2.00, 0.10, 0.75],
            ],
            dtype=np.float64,
        )
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    first = classify_scale_change_activity(
        evidence,
        config,
    )
    second = classify_scale_change_activity(
        evidence,
        config,
    )

    np.testing.assert_array_equal(
        first.change_active,
        second.change_active,
    )
    np.testing.assert_array_equal(
        first.valid_scale_mask,
        second.valid_scale_mask,
    )
    np.testing.assert_array_equal(
        first.zero_mad_mask,
        second.zero_mad_mask,
    )

    assert (
        first.absolute_threshold
        == second.absolute_threshold
    )


def test_evidence_type_is_validated() -> None:
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    with pytest.raises(
        TypeError,
        match="ScaleChangeEvidence",
    ):
        classify_scale_change_activity(
            np.zeros(
                (2, 3),
                dtype=np.float64,
            ),
            config,
        )


def test_config_type_is_validated() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.5, 1.0],
            ],
            dtype=np.float64,
        )
    )

    with pytest.raises(
        TypeError,
        match="ScaleChangeThresholdConfig",
    ):
        classify_scale_change_activity(
            evidence,
            0.5,
        )


def test_non_float64_change_evidence_is_rejected() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.5, 1.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        evidence,
        change_evidence=np.asarray(
            [
                [0.0, 0.5, 1.0],
            ],
            dtype=np.float32,
        ),
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="change_evidence dtype must be float64",
    ):
        classify_scale_change_activity(
            invalid,
            config,
        )


@pytest.mark.parametrize(
    "change_evidence",
    [
        np.asarray(
            [0.0, 0.5, 1.0],
            dtype=np.float64,
        ),
        np.zeros(
            (1, 2, 3),
            dtype=np.float64,
        ),
    ],
)
def test_non_two_dimensional_evidence_is_rejected(
    change_evidence: np.ndarray,
) -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.5, 1.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        evidence,
        change_evidence=change_evidence,
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="scale_count, frame_count",
    ):
        classify_scale_change_activity(
            invalid,
            config,
        )


def test_empty_scale_axis_is_rejected() -> None:
    evidence = ScaleChangeEvidence(
        change_evidence=np.empty(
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
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="at least one scale",
    ):
        classify_scale_change_activity(
            evidence,
            config,
        )


def test_empty_frame_axis_is_rejected() -> None:
    evidence = ScaleChangeEvidence(
        change_evidence=np.empty(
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
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="at least one frame",
    ):
        classify_scale_change_activity(
            evidence,
            config,
        )


@pytest.mark.parametrize(
    "field_name, invalid_value, message",
    [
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
def test_mask_shape_mismatch_is_rejected(
    field_name: str,
    invalid_value: np.ndarray,
    message: str,
) -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.5, 1.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        evidence,
        **{
            field_name: invalid_value,
        },
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match=message,
    ):
        classify_scale_change_activity(
            invalid,
            config,
        )


def test_non_boolean_valid_mask_is_rejected() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.5, 1.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        evidence,
        valid_scale_mask=np.asarray(
            [1],
            dtype=np.int64,
        ),
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="valid_scale_mask dtype must be bool",
    ):
        classify_scale_change_activity(
            invalid,
            config,
        )


def test_non_boolean_zero_mad_mask_is_rejected() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.5, 1.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        evidence,
        zero_mad_mask=np.asarray(
            [0],
            dtype=np.int64,
        ),
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="zero_mad_mask dtype must be bool",
    ):
        classify_scale_change_activity(
            invalid,
            config,
        )


@pytest.mark.parametrize(
    "value",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_non_finite_change_evidence_is_rejected(
    value: float,
) -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.5, 1.0],
            ],
            dtype=np.float64,
        )
    )

    invalid_values = evidence.change_evidence.copy()
    invalid_values[0, 1] = value

    invalid = replace(
        evidence,
        change_evidence=invalid_values,
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        classify_scale_change_activity(
            invalid,
            config,
        )


def test_negative_change_evidence_is_rejected() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.5, 1.0],
            ],
            dtype=np.float64,
        )
    )

    invalid_values = evidence.change_evidence.copy()
    invalid_values[0, 1] = -0.5

    invalid = replace(
        evidence,
        change_evidence=invalid_values,
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="negative",
    ):
        classify_scale_change_activity(
            invalid,
            config,
        )


def test_nonzero_first_frame_is_rejected() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [1.0, 0.5, 1.0],
            ],
            dtype=np.float64,
        )
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="frame zero must be zero",
    ):
        classify_scale_change_activity(
            evidence,
            config,
        )


def test_masks_must_be_logical_inverses() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.5, 1.0],
            ],
            dtype=np.float64,
        )
    )

    invalid = replace(
        evidence,
        valid_scale_mask=np.asarray(
            [False],
            dtype=np.bool_,
        ),
        zero_mad_mask=np.asarray(
            [False],
            dtype=np.bool_,
        ),
    )
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="logical inverse",
    ):
        classify_scale_change_activity(
            invalid,
            config,
        )


def test_zero_mad_scale_requires_zero_change_evidence() -> None:
    evidence = ScaleChangeEvidence(
        change_evidence=np.asarray(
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
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.5,
    )

    with pytest.raises(
        ValueError,
        match="all-zero change evidence",
    ):
        classify_scale_change_activity(
            evidence,
            config,
        )



#9.1.18
def test_default_threshold_is_one() -> None:
    config = ScaleChangeThresholdConfig()

    assert config.absolute_threshold == 1.0
    assert isinstance(
        config.absolute_threshold,
        float,
    )


def test_default_threshold_policy_is_fixed_absolute() -> None:
    config = ScaleChangeThresholdConfig()

    assert config.threshold_policy == "fixed_absolute"
    assert config.comparison == "greater_than_or_equal"
    assert config.first_frame_policy == "inactive"
    assert config.invalid_scale_policy == "inactive"
    assert config.smoothing_policy == "none"


def test_explicit_threshold_overrides_default() -> None:
    config = ScaleChangeThresholdConfig(
        absolute_threshold=0.75,
    )

    assert config.absolute_threshold == 0.75


def test_default_threshold_classification() -> None:
    evidence = make_evidence(
        np.asarray(
            [
                [0.0, 0.999999, 1.0, 1.000001],
            ],
            dtype=np.float64,
        )
    )

    config = ScaleChangeThresholdConfig()

    result = classify_scale_change_activity(
        evidence,
        config,
    )

    np.testing.assert_array_equal(
        result.change_active,
        np.asarray(
            [
                [False, False, True, True],
            ],
            dtype=np.bool_,
        ),
    )

    assert result.absolute_threshold == 1.0


def test_default_threshold_constant_is_one() -> None:
    assert DEFAULT_SCALE_CHANGE_THRESHOLD == 1.0
    assert isinstance(
        DEFAULT_SCALE_CHANGE_THRESHOLD,
        float,
    )
