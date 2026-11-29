"""Data models for MRPA-II Milestone 9.1 Boundary Regions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from math import isfinite
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray


FORMAT_VERSION: Final[int] = 1
ARTIFACT_TYPE: Final[str] = "mrpa_boundary_regions"

RepresentativePolicy = Literal["strongest_boundary_evidence"]
DuplicateFramePolicy = Literal["error"]
TiePolicy = Literal["first-index"]
NormalizationPolicy = Literal["median_mad"]
ChangeOperator = Literal["absolute_first_difference"]
ZeroMadPolicy = Literal["zero_activity"]
IntermediateProminencePolicy = Literal["prevent_merge"]
ProminenceSource = Literal[
    "nucleus_strength",
    "scale_profile_aggregate",
    "interpolated_f0_contrast",
    "unavailable",
]


FloatArray = NDArray[np.float64]
Int64Array = NDArray[np.int64]
Int8Array = NDArray[np.int8]
BoolArray = NDArray[np.bool_]


class UnitBoundaryKind(IntEnum):
    """Codes stored in unit_boundary_kinds."""

    UTTERANCE_START = 0
    DETECTED_BOUNDARY_REGION = 1
    UTTERANCE_END = 2


@dataclass(frozen=True, slots=True)
class SeedConfig:
    """Configuration for raw Boundary candidate clustering."""

    link_distance_frames: int
    minimum_strength: float = 0.0
    duplicate_frame_policy: DuplicateFramePolicy = "error"
    tie_policy: TiePolicy = "first-index"

    def __post_init__(self) -> None:
        if self.link_distance_frames < 0:
            raise ValueError(
                "link_distance_frames must be >= 0"
            )
        _require_finite(
            "minimum_strength",
            self.minimum_strength,
        )

        if self.duplicate_frame_policy != "error":
            raise ValueError(
                "Unsupported duplicate_frame_policy: "
                f"{self.duplicate_frame_policy!r}"
            )

        if self.tie_policy != "first-index":
            raise ValueError(
                f"Unsupported tie_policy: {self.tie_policy!r}"
            )


@dataclass(frozen=True, slots=True)
class SupportConfig:
    """Configuration for temporal Boundary support estimation."""

    relative_level: float
    absolute_floor: float
    maximum_radius_frames: int
    interval_convention: str = "half-open"

    def __post_init__(self) -> None:
        _require_probability(
            "relative_level",
            self.relative_level,
        )
        _require_finite(
            "absolute_floor",
            self.absolute_floor,
        )

        if self.absolute_floor < 0.0:
            raise ValueError(
                "absolute_floor must be >= 0"
            )

        if self.maximum_radius_frames < 0:
            raise ValueError(
                "maximum_radius_frames must be >= 0"
            )

        if self.interval_convention != "half-open":
            raise ValueError(
                "Only half-open intervals are supported"
            )


@dataclass(frozen=True, slots=True)
class ScaleChangeConfig:
    """Configuration for cross-scale Boundary evidence."""

    activity_threshold: float
    minimum_active_scale_count: int
    minimum_contiguous_scale_run: int
    normalization: NormalizationPolicy = "median_mad"
    change_operator: ChangeOperator = (
        "absolute_first_difference"
    )
    zero_mad_policy: ZeroMadPolicy = "zero_activity"

    def __post_init__(self) -> None:
        _require_finite(
            "activity_threshold",
            self.activity_threshold,
        )

        if self.activity_threshold < 0.0:
            raise ValueError(
                "activity_threshold must be >= 0"
            )

        if self.minimum_active_scale_count < 0:
            raise ValueError(
                "minimum_active_scale_count must be >= 0"
            )

        if self.minimum_contiguous_scale_run < 0:
            raise ValueError(
                "minimum_contiguous_scale_run must be >= 0"
            )

        if self.normalization != "median_mad":
            raise ValueError(
                "Unsupported normalization: "
                f"{self.normalization!r}"
            )

        if self.change_operator != (
            "absolute_first_difference"
        ):
            raise ValueError(
                "Unsupported change_operator: "
                f"{self.change_operator!r}"
            )

        if self.zero_mad_policy != "zero_activity":
            raise ValueError(
                "Unsupported zero_mad_policy: "
                f"{self.zero_mad_policy!r}"
            )


@dataclass(frozen=True, slots=True)
class MergeConfig:
    """Configuration for merging Initial Boundary Regions."""

    gap_frames: int
    overlap_ratio: float
    scale_similarity_threshold: float
    intermediate_prominence_policy: (
        IntermediateProminencePolicy
    ) = "prevent_merge"

    def __post_init__(self) -> None:
        if self.gap_frames < 0:
            raise ValueError("gap_frames must be >= 0")

        _require_probability(
            "overlap_ratio",
            self.overlap_ratio,
        )
        _require_probability(
            "scale_similarity_threshold",
            self.scale_similarity_threshold,
        )

        if self.intermediate_prominence_policy != (
            "prevent_merge"
        ):
            raise ValueError(
                "Unsupported intermediate_prominence_policy: "
                f"{self.intermediate_prominence_policy!r}"
            )


@dataclass(frozen=True, slots=True)
class ProminenceConfig:
    """Configuration for left/right prominence search."""

    search_radius_frames: int
    source: ProminenceSource = "unavailable"

    def __post_init__(self) -> None:
        if self.search_radius_frames < 0:
            raise ValueError(
                "search_radius_frames must be >= 0"
            )


@dataclass(frozen=True, slots=True)
class ConfidenceWeights:
    """Weights for composite Boundary Region confidence."""

    strength: float
    temporal: float
    cross_scale: float
    context: float
    reliability: float

    def __post_init__(self) -> None:
        values = (
            self.strength,
            self.temporal,
            self.cross_scale,
            self.context,
            self.reliability,
        )

        for name, value in zip(
            (
                "strength",
                "temporal",
                "cross_scale",
                "context",
                "reliability",
            ),
            values,
            strict=True,
        ):
            _require_probability(name, value)

        total = sum(values)

        if not np.isclose(
            total,
            1.0,
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise ValueError(
                "Confidence weights must sum to 1.0; "
                f"got {total:.17g}"
            )


@dataclass(frozen=True, slots=True)
class ConfidenceConfig:
    """Boundary Region acceptance and confidence settings."""

    weights: ConfidenceWeights
    acceptance_threshold: float

    def __post_init__(self) -> None:
        _require_probability(
            "acceptance_threshold",
            self.acceptance_threshold,
        )


@dataclass(frozen=True, slots=True)
class UnitBridgeConfig:
    """Configuration for the Milestone 9.2 bridge."""

    include_utterance_edges: bool = True
    include_only_accepted_regions: bool = True
    representative_policy: RepresentativePolicy = (
        "strongest_boundary_evidence"
    )

    def __post_init__(self) -> None:
        if self.representative_policy != (
            "strongest_boundary_evidence"
        ):
            raise ValueError(
                "Unsupported representative_policy: "
                f"{self.representative_policy!r}"
            )


@dataclass(frozen=True, slots=True)
class BoundaryRegionConfig:
    """Complete configuration for Boundary Region construction."""

    seed: SeedConfig
    support: SupportConfig
    scale_change: ScaleChangeConfig
    merge: MergeConfig
    prominence: ProminenceConfig
    confidence: ConfidenceConfig
    unit_bridge: UnitBridgeConfig = field(
        default_factory=UnitBridgeConfig
    )


@dataclass(frozen=True, slots=True)
class BoundarySeedCluster:
    """A deterministic cluster of raw Boundary candidates."""

    seed_index: int
    member_frame_indices: Int64Array
    member_strengths: FloatArray

    first_frame: int
    last_frame: int

    peak_frame: int
    peak_strength: float

    def __post_init__(self) -> None:
        if self.seed_index < 0:
            raise ValueError("seed_index must be >= 0")

        frames = _require_int64_vector(
            "member_frame_indices",
            self.member_frame_indices,
        )
        strengths = _require_float64_vector(
            "member_strengths",
            self.member_strengths,
        )

        if frames.size == 0:
            raise ValueError(
                "BoundarySeedCluster cannot be empty"
            )

        if frames.size != strengths.size:
            raise ValueError(
                "member frame and strength lengths differ"
            )

        _require_strictly_increasing(
            "member_frame_indices",
            frames,
        )
        _require_finite_array(
            "member_strengths",
            strengths,
        )

        if self.first_frame != int(frames[0]):
            raise ValueError(
                "first_frame does not match first member"
            )

        if self.last_frame != int(frames[-1]):
            raise ValueError(
                "last_frame does not match last member"
            )

        matching = np.flatnonzero(
            frames == self.peak_frame
        )

        if matching.size != 1:
            raise ValueError(
                "peak_frame must be exactly one member"
            )

        actual_strength = float(
            strengths[int(matching[0])]
        )

        if actual_strength != self.peak_strength:
            raise ValueError(
                "peak_strength does not match member strength"
            )

        maximum = float(np.max(strengths))

        if self.peak_strength != maximum:
            raise ValueError(
                "peak_strength must be the maximum "
                "member strength"
            )

        expected_peak = int(
            frames[
                int(
                    np.flatnonzero(
                        strengths == maximum
                    )[0]
                )
            ]
        )

        if self.peak_frame != expected_peak:
            raise ValueError(
                "Tie policy requires the first-index peak"
            )

    @property
    def member_count(self) -> int:
        return int(self.member_frame_indices.size)


@dataclass(frozen=True, slots=True)
class InitialBoundaryRegion:
    """A pre-merge region generated from one seed cluster."""

    initial_region_index: int
    seed_index: int

    support_start_frame: int
    support_end_frame: int

    representative_frame: int
    representative_strength: float

    plateau_start_frame: int
    plateau_end_frame: int
    plateau_center_frame: float

    def __post_init__(self) -> None:
        if self.initial_region_index < 0:
            raise ValueError(
                "initial_region_index must be >= 0"
            )

        if self.seed_index < 0:
            raise ValueError("seed_index must be >= 0")

        _require_half_open_interval(
            self.support_start_frame,
            self.support_end_frame,
        )

        if not (
            self.support_start_frame
            <= self.representative_frame
            < self.support_end_frame
        ):
            raise ValueError(
                "representative_frame is outside support"
            )

        _require_finite(
            "representative_strength",
            self.representative_strength,
        )

        _require_half_open_interval(
            self.plateau_start_frame,
            self.plateau_end_frame,
        )

        if not (
            self.support_start_frame
            <= self.plateau_start_frame
            < self.plateau_end_frame
            <= self.support_end_frame
        ):
            raise ValueError(
                "plateau must be contained in support"
            )

        _require_finite(
            "plateau_center_frame",
            self.plateau_center_frame,
        )

    @property
    def duration_frames(self) -> int:
        return (
            self.support_end_frame
            - self.support_start_frame
        )


@dataclass(frozen=True, slots=True)
class OptionalFrameMeasurement:
    """Optional frame-aligned measurement without NaN."""

    frame: int
    value: float
    available: bool

    def __post_init__(self) -> None:
        if self.available:
            if self.frame < 0:
                raise ValueError(
                    "Available frame must be >= 0"
                )
            _require_finite("value", self.value)
        else:
            if self.frame != -1:
                raise ValueError(
                    "Unavailable frame must be -1"
                )
            if self.value != 0.0:
                raise ValueError(
                    "Unavailable value must be 0.0"
                )


@dataclass(frozen=True, slots=True)
class OptionalFloatMeasurement:
    """Optional scalar measurement without NaN."""

    value: float
    available: bool

    def __post_init__(self) -> None:
        if self.available:
            _require_finite("value", self.value)
        elif self.value != 0.0:
            raise ValueError(
                "Unavailable value must be 0.0"
            )


@dataclass(frozen=True, slots=True)
class RegionScaleMetrics:
    """Cross-scale Boundary evidence for one final Region."""

    active_scale_count: int
    minimum_active_scale_index: int
    maximum_active_scale_index: int
    scale_span: int
    longest_contiguous_scale_run: int
    scale_change_occupancy: float
    peak_scale_support_count: int

    def __post_init__(self) -> None:
        if self.active_scale_count < 0:
            raise ValueError(
                "active_scale_count must be >= 0"
            )

        if self.longest_contiguous_scale_run < 0:
            raise ValueError(
                "longest_contiguous_scale_run must be >= 0"
            )

        if self.peak_scale_support_count < 0:
            raise ValueError(
                "peak_scale_support_count must be >= 0"
            )

        _require_probability(
            "scale_change_occupancy",
            self.scale_change_occupancy,
        )

        if self.active_scale_count == 0:
            if self.minimum_active_scale_index != -1:
                raise ValueError(
                    "No active scale requires minimum index -1"
                )
            if self.maximum_active_scale_index != -1:
                raise ValueError(
                    "No active scale requires maximum index -1"
                )
            if self.scale_span != 0:
                raise ValueError(
                    "No active scale requires scale_span 0"
                )
            if self.longest_contiguous_scale_run != 0:
                raise ValueError(
                    "No active scale requires run length 0"
                )
            return

        if self.minimum_active_scale_index < 0:
            raise ValueError(
                "minimum_active_scale_index must be >= 0"
            )

        if (
            self.maximum_active_scale_index
            < self.minimum_active_scale_index
        ):
            raise ValueError(
                "maximum active scale precedes minimum"
            )

        expected_span = (
            self.maximum_active_scale_index
            - self.minimum_active_scale_index
            + 1
        )

        if self.scale_span != expected_span:
            raise ValueError(
                "scale_span does not match active indices"
            )

        if (
            self.longest_contiguous_scale_run
            > self.scale_span
        ):
            raise ValueError(
                "contiguous run cannot exceed scale span"
            )


@dataclass(frozen=True, slots=True)
class RegionReliability:
    """Voicing and interpolation diagnostics."""

    observed_voicing_ratio: float
    interpolation_ratio: float
    longest_interpolated_run: int
    available: bool

    def __post_init__(self) -> None:
        if self.available:
            _require_probability(
                "observed_voicing_ratio",
                self.observed_voicing_ratio,
            )
            _require_probability(
                "interpolation_ratio",
                self.interpolation_ratio,
            )
            if self.longest_interpolated_run < 0:
                raise ValueError(
                    "longest_interpolated_run "
                    "must be >= 0"
                )
        else:
            if self.observed_voicing_ratio != 0.0:
                raise ValueError(
                    "Unavailable voicing ratio must be 0.0"
                )
            if self.interpolation_ratio != 0.0:
                raise ValueError(
                    "Unavailable interpolation ratio "
                    "must be 0.0"
                )
            if self.longest_interpolated_run != 0:
                raise ValueError(
                    "Unavailable interpolated run must be 0"
                )


@dataclass(frozen=True, slots=True)
class RegionConfidence:
    """Confidence components for one Boundary Region."""

    strength: float
    temporal: float
    cross_scale: float
    context: float
    reliability: float
    composite: float
    accepted: bool

    def __post_init__(self) -> None:
        for name, value in (
            ("strength", self.strength),
            ("temporal", self.temporal),
            ("cross_scale", self.cross_scale),
            ("context", self.context),
            ("reliability", self.reliability),
            ("composite", self.composite),
        ):
            _require_probability(name, value)


@dataclass(frozen=True, slots=True)
class BoundaryRegion:
    """Final Boundary Region after merge and recomputation."""

    region_index: int

    support_start_frame: int
    support_end_frame: int
    support_start_time: float
    support_end_time: float

    representative_frame: int
    representative_time: float
    representative_strength: float

    weighted_center_frame: float
    support_midpoint_frame: float
    plateau_center_frame: float

    seed_indices: Int64Array
    raw_candidate_indices: Int64Array

    scale_metrics: RegionScaleMetrics

    representative_frame_total: float
    representative_dominant_scale_index: int
    representative_dominant_frequency_hz: float
    representative_frequency_centroid_hz: float
    representative_frequency_dispersion_hz: float

    local_baseline: float
    evidence_depth: float
    prosodic_valley_depth: OptionalFloatMeasurement

    left_prominence: OptionalFrameMeasurement
    right_prominence: OptionalFrameMeasurement

    reliability: RegionReliability
    confidence: RegionConfidence

    def __post_init__(self) -> None:
        if self.region_index < 0:
            raise ValueError("region_index must be >= 0")

        _require_half_open_interval(
            self.support_start_frame,
            self.support_end_frame,
        )

        if not (
            self.support_start_frame
            <= self.representative_frame
            < self.support_end_frame
        ):
            raise ValueError(
                "representative frame is outside support"
            )

        for name, value in (
            ("support_start_time", self.support_start_time),
            ("support_end_time", self.support_end_time),
            ("representative_time", self.representative_time),
            (
                "representative_strength",
                self.representative_strength,
            ),
            (
                "weighted_center_frame",
                self.weighted_center_frame,
            ),
            (
                "support_midpoint_frame",
                self.support_midpoint_frame,
            ),
            (
                "plateau_center_frame",
                self.plateau_center_frame,
            ),
            (
                "representative_frame_total",
                self.representative_frame_total,
            ),
            (
                "representative_dominant_frequency_hz",
                self.representative_dominant_frequency_hz,
            ),
            (
                "representative_frequency_centroid_hz",
                self.representative_frequency_centroid_hz,
            ),
            (
                "representative_frequency_dispersion_hz",
                self.representative_frequency_dispersion_hz,
            ),
            ("local_baseline", self.local_baseline),
            ("evidence_depth", self.evidence_depth),
        ):
            _require_finite(name, value)

        if self.support_end_time <= self.support_start_time:
            raise ValueError(
                "support_end_time must exceed start time"
            )

        if self.representative_dominant_scale_index < 0:
            raise ValueError(
                "representative dominant scale must be >= 0"
            )

        seeds = _require_int64_vector(
            "seed_indices",
            self.seed_indices,
        )
        candidates = _require_int64_vector(
            "raw_candidate_indices",
            self.raw_candidate_indices,
        )

        if seeds.size == 0:
            raise ValueError(
                "Final BoundaryRegion requires a seed"
            )

        if candidates.size == 0:
            raise ValueError(
                "Final BoundaryRegion requires a "
                "raw candidate"
            )

        _require_strictly_increasing(
            "seed_indices",
            seeds,
        )
        _require_strictly_increasing(
            "raw_candidate_indices",
            candidates,
        )

    @property
    def duration_frames(self) -> int:
        return (
            self.support_end_frame
            - self.support_start_frame
        )

    @property
    def duration_seconds(self) -> float:
        return (
            self.support_end_time
            - self.support_start_time
        )

    @property
    def both_sides_supported(self) -> bool:
        return (
            self.left_prominence.available
            and self.right_prominence.available
        )


@dataclass(frozen=True, slots=True)
class UnitBoundary:
    """One coordinate in the Milestone 9.2 bridge."""

    frame_index: int
    time: float
    kind: UnitBoundaryKind
    region_index: int

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError(
                "frame_index must be >= 0"
            )

        _require_finite("time", self.time)

        if self.kind in (
            UnitBoundaryKind.UTTERANCE_START,
            UnitBoundaryKind.UTTERANCE_END,
        ):
            if self.region_index != -1:
                raise ValueError(
                    "Utterance edge must have "
                    "region_index -1"
                )
        elif self.kind is (
            UnitBoundaryKind.DETECTED_BOUNDARY_REGION
        ):
            if self.region_index < 0:
                raise ValueError(
                    "Detected Boundary requires "
                    "a valid region index"
                )


@dataclass(frozen=True, slots=True)
class ScaleProfileEvidence:
    """Cross-scale evidence stored in the final NPZ."""

    frequencies: FloatArray
    magnitude: FloatArray
    magnitude_median: FloatArray
    magnitude_mad: FloatArray
    change_evidence: FloatArray
    change_active: BoolArray

    def __post_init__(self) -> None:
        frequencies = _require_float64_vector(
            "frequencies",
            self.frequencies,
        )
        medians = _require_float64_vector(
            "magnitude_median",
            self.magnitude_median,
        )
        mads = _require_float64_vector(
            "magnitude_mad",
            self.magnitude_mad,
        )

        magnitude = _require_float64_matrix(
            "magnitude",
            self.magnitude,
        )
        changes = _require_float64_matrix(
            "change_evidence",
            self.change_evidence,
        )
        active = _require_bool_matrix(
            "change_active",
            self.change_active,
        )

        scale_count = frequencies.size

        if magnitude.shape[0] != scale_count:
            raise ValueError(
                "magnitude scale count mismatch"
            )

        if medians.shape != (scale_count,):
            raise ValueError(
                "magnitude_median shape mismatch"
            )

        if mads.shape != (scale_count,):
            raise ValueError(
                "magnitude_mad shape mismatch"
            )

        if changes.shape != magnitude.shape:
            raise ValueError(
                "change_evidence shape mismatch"
            )

        if active.shape != magnitude.shape:
            raise ValueError(
                "change_active shape mismatch"
            )

        _require_finite_array(
            "frequencies",
            frequencies,
        )
        _require_finite_array(
            "magnitude",
            magnitude,
        )
        _require_finite_array(
            "magnitude_median",
            medians,
        )
        _require_finite_array(
            "magnitude_mad",
            mads,
        )
        _require_finite_array(
            "change_evidence",
            changes,
        )

        if np.any(magnitude < 0.0):
            raise ValueError(
                "Scale magnitude must be nonnegative"
            )

        if np.any(mads < 0.0):
            raise ValueError(
                "MAD values must be nonnegative"
            )

        if np.any(changes < 0.0):
            raise ValueError(
                "Scale change evidence must be nonnegative"
            )

    @property
    def scale_count(self) -> int:
        return int(self.magnitude.shape[0])

    @property
    def frame_count(self) -> int:
        return int(self.magnitude.shape[1])


@dataclass(frozen=True, slots=True)
class BoundaryRegionResult:
    """Complete in-memory representation of the v1 artifact."""

    utterance_id: str
    time: FloatArray
    boundary_strength: FloatArray

    raw_candidate_frame_indices: Int64Array
    raw_candidate_strengths: FloatArray

    scale_profile: ScaleProfileEvidence

    seeds: tuple[BoundarySeedCluster, ...]
    initial_regions: tuple[InitialBoundaryRegion, ...]
    regions: tuple[BoundaryRegion, ...]
    unit_boundaries: tuple[UnitBoundary, ...]

    config: BoundaryRegionConfig

    format_version: int = FORMAT_VERSION
    artifact_type: str = ARTIFACT_TYPE

    def __post_init__(self) -> None:
        if not self.utterance_id:
            raise ValueError("utterance_id cannot be empty")

        if self.format_version != FORMAT_VERSION:
            raise ValueError(
                f"Unsupported format_version: "
                f"{self.format_version}"
            )

        if self.artifact_type != ARTIFACT_TYPE:
            raise ValueError(
                f"Unsupported artifact_type: "
                f"{self.artifact_type!r}"
            )

        time = _require_float64_vector(
            "time",
            self.time,
        )
        boundary_strength = _require_float64_vector(
            "boundary_strength",
            self.boundary_strength,
        )

        if time.size == 0:
            raise ValueError("time cannot be empty")

        if time.shape != boundary_strength.shape:
            raise ValueError(
                "time and boundary_strength shapes differ"
            )

        _require_finite_array("time", time)
        _require_finite_array(
            "boundary_strength",
            boundary_strength,
        )
        _require_strictly_increasing("time", time)

        if self.scale_profile.frame_count != time.size:
            raise ValueError(
                "ScaleProfile frame count mismatch"
            )

        raw_frames = _require_int64_vector(
            "raw_candidate_frame_indices",
            self.raw_candidate_frame_indices,
        )
        raw_strengths = _require_float64_vector(
            "raw_candidate_strengths",
            self.raw_candidate_strengths,
        )

        if raw_frames.size != raw_strengths.size:
            raise ValueError(
                "Raw candidate array lengths differ"
            )

        if raw_frames.size:
            _require_strictly_increasing(
                "raw_candidate_frame_indices",
                raw_frames,
            )

            if np.any(raw_frames < 0):
                raise ValueError(
                    "Raw candidate frame is negative"
                )

            if np.any(raw_frames >= time.size):
                raise ValueError(
                    "Raw candidate frame is out of range"
                )

        _require_finite_array(
            "raw_candidate_strengths",
            raw_strengths,
        )

        self._validate_seed_sequence()
        self._validate_region_sequence()
        self._validate_unit_boundaries()

    @property
    def frame_count(self) -> int:
        return int(self.time.size)

    @property
    def scale_count(self) -> int:
        return self.scale_profile.scale_count

    @property
    def raw_candidate_count(self) -> int:
        return int(
            self.raw_candidate_frame_indices.size
        )

    @property
    def accepted_region_count(self) -> int:
        return sum(
            region.confidence.accepted
            for region in self.regions
        )

    def _validate_seed_sequence(self) -> None:
        expected = tuple(range(len(self.seeds)))
        actual = tuple(
            seed.seed_index
            for seed in self.seeds
        )

        if actual != expected:
            raise ValueError(
                "Seed indices must be contiguous"
            )

        member_count = sum(
            seed.member_count
            for seed in self.seeds
        )

        if member_count != self.raw_candidate_count:
            raise ValueError(
                "Seed membership does not cover "
                "all raw candidates"
            )

    def _validate_region_sequence(self) -> None:
        expected = tuple(range(len(self.regions)))
        actual = tuple(
            region.region_index
            for region in self.regions
        )

        if actual != expected:
            raise ValueError(
                "Region indices must be contiguous"
            )

        previous_end = 0
        previous_representative = -1

        for region in self.regions:
            if region.support_end_frame > self.frame_count:
                raise ValueError(
                    "Region support exceeds frame count"
                )

            if (
                region.support_start_frame
                < previous_end
            ):
                raise ValueError(
                    "Final Boundary Regions overlap"
                )

            if (
                region.representative_frame
                <= previous_representative
            ):
                raise ValueError(
                    "Representatives must be "
                    "strictly increasing"
                )

            previous_end = region.support_end_frame
            previous_representative = (
                region.representative_frame
            )

    def _validate_unit_boundaries(self) -> None:
        if len(self.unit_boundaries) < 2:
            raise ValueError(
                "At least two Unit Boundaries are required"
            )

        frames = np.asarray(
            [
                boundary.frame_index
                for boundary in self.unit_boundaries
            ],
            dtype=np.int64,
        )

        _require_strictly_increasing(
            "unit_boundary_frame_indices",
            frames,
        )

        first = self.unit_boundaries[0]
        last = self.unit_boundaries[-1]

        if first.frame_index != 0:
            raise ValueError(
                "First Unit Boundary must be frame 0"
            )

        if first.kind is not (
            UnitBoundaryKind.UTTERANCE_START
        ):
            raise ValueError(
                "First Unit Boundary must be "
                "utterance start"
            )

        if last.frame_index != self.frame_count:
            raise ValueError(
                "Last Unit Boundary must equal frame count"
            )

        if last.kind is not UnitBoundaryKind.UTTERANCE_END:
            raise ValueError(
                "Last Unit Boundary must be utterance end"
            )

        for boundary in self.unit_boundaries[1:-1]:
            if boundary.kind is not (
                UnitBoundaryKind.DETECTED_BOUNDARY_REGION
            ):
                raise ValueError(
                    "Interior Unit Boundaries must be "
                    "detected Boundary Regions"
                )

            region = self.regions[
                boundary.region_index
            ]

            if not region.confidence.accepted:
                raise ValueError(
                    "Unit bridge may contain only "
                    "accepted Regions"
                )

            if (
                boundary.frame_index
                != region.representative_frame
            ):
                raise ValueError(
                    "Unit Boundary frame does not match "
                    "Region representative"
                )


def _require_finite(
    name: str,
    value: float,
) -> None:
    if not isfinite(value):
        raise ValueError(
            f"{name} must be finite; got {value!r}"
        )


def _require_probability(
    name: str,
    value: float,
) -> None:
    _require_finite(name, value)

    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"{name} must be in [0, 1]; got {value}"
        )


def _require_half_open_interval(
    start: int,
    end: int,
) -> None:
    if start < 0:
        raise ValueError(
            "Interval start must be >= 0"
        )

    if end <= start:
        raise ValueError(
            "Half-open interval must satisfy start < end"
        )


def _require_finite_array(
    name: str,
    values: NDArray[np.generic],
) -> None:
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"{name} contains non-finite values"
        )


def _require_strictly_increasing(
    name: str,
    values: Int64Array | FloatArray,
) -> None:
    if values.size > 1 and np.any(np.diff(values) <= 0):
        raise ValueError(
            f"{name} must be strictly increasing"
        )


def _require_int64_vector(
    name: str,
    values: Int64Array,
) -> Int64Array:
    array = np.asarray(values)

    if array.dtype != np.dtype(np.int64):
        raise TypeError(
            f"{name} must have dtype int64; "
            f"got {array.dtype}"
        )

    if array.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional; "
            f"got shape {array.shape}"
        )

    return array


def _require_float64_vector(
    name: str,
    values: FloatArray,
) -> FloatArray:
    array = np.asarray(values)

    if array.dtype != np.dtype(np.float64):
        raise TypeError(
            f"{name} must have dtype float64; "
            f"got {array.dtype}"
        )

    if array.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional; "
            f"got shape {array.shape}"
        )

    return array


def _require_float64_matrix(
    name: str,
    values: FloatArray,
) -> FloatArray:
    array = np.asarray(values)

    if array.dtype != np.dtype(np.float64):
        raise TypeError(
            f"{name} must have dtype float64; "
            f"got {array.dtype}"
        )

    if array.ndim != 2:
        raise ValueError(
            f"{name} must be two-dimensional; "
            f"got shape {array.shape}"
        )

    return array


def _require_bool_matrix(
    name: str,
    values: BoolArray,
) -> BoolArray:
    array = np.asarray(values)

    if array.dtype != np.dtype(np.bool_):
        raise TypeError(
            f"{name} must have dtype bool; "
            f"got {array.dtype}"
        )

    if array.ndim != 2:
        raise ValueError(
            f"{name} must be two-dimensional; "
            f"got shape {array.shape}"
        )

    return array

#9.19
@dataclass(frozen=True, slots=True)
class SortedBoundaryCandidates:
    """Boundary candidates sorted by frame using a stable sort.

    ``source_indices`` maps each sorted candidate back to its position
    in the original unsorted input.
    """

    frame_indices: Int64Array
    strengths: FloatArray
    source_indices: Int64Array

    def __post_init__(self) -> None:
        frames = _require_int64_vector(
            "frame_indices",
            self.frame_indices,
        )
        strengths = _require_float64_vector(
            "strengths",
            self.strengths,
        )
        source_indices = _require_int64_vector(
            "source_indices",
            self.source_indices,
        )

        if not (
            frames.size
            == strengths.size
            == source_indices.size
        ):
            raise ValueError(
                "Sorted candidate arrays must have equal lengths"
            )

        _require_finite_array(
            "strengths",
            strengths,
        )

        if frames.size == 0:
            return

        if np.any(frames < 0):
            raise ValueError(
                "frame_indices contains negative values"
            )

        if np.any(source_indices < 0):
            raise ValueError(
                "source_indices contains negative values"
            )

        if np.any(np.diff(frames) < 0):
            raise ValueError(
                "frame_indices must be nondecreasing"
            )

        if np.unique(source_indices).size != source_indices.size:
            raise ValueError(
                "source_indices must be unique"
            )

        expected_source_indices = np.arange(
            source_indices.size,
            dtype=np.int64,
        )

        if not np.array_equal(
            np.sort(source_indices),
            expected_source_indices,
        ):
            raise ValueError(
                "source_indices must be a permutation of "
                "the original candidate positions"
            )

    @property
    def candidate_count(self) -> int:
        return int(self.frame_indices.size)

    @property
    def has_duplicate_frames(self) -> bool:
        return bool(
            self.frame_indices.size > 1
            and np.any(
                np.diff(self.frame_indices) == 0
            )
        )

    @property
    def duplicate_frames(self) -> Int64Array:
        if self.frame_indices.size < 2:
            return np.empty(
                0,
                dtype=np.int64,
            )

        duplicate_positions = np.flatnonzero(
            np.diff(self.frame_indices) == 0
        )

        return np.unique(
            self.frame_indices[
                duplicate_positions + 1
            ]
        ).astype(
            np.int64,
            copy=False,
        )


def stable_sort_boundary_candidates(
    frame_indices: Int64Array,
    strengths: FloatArray,
    *,
    duplicate_frame_policy: DuplicateFramePolicy = "error",
) -> SortedBoundaryCandidates:
    """Stably sort Boundary candidates by frame index.

    Equal frame indices preserve their original relative order because
    NumPy's stable sorting algorithm is used. Under the Milestone 9.1
    version-1 contract, duplicate frame indices are rejected after
    sorting.

    Parameters
    ----------
    frame_indices:
        One-dimensional integer candidate-frame array.
    strengths:
        One-dimensional numeric candidate-strength array.
    duplicate_frame_policy:
        Version 1 supports only ``"error"``.

    Returns
    -------
    SortedBoundaryCandidates
        Contiguous ``int64`` and ``float64`` arrays plus source indices.

    Raises
    ------
    TypeError
        If frame indices are non-integral or strengths are non-numeric.
    ValueError
        If shapes differ, values are invalid, or duplicates are found.
    """

    if duplicate_frame_policy != "error":
        raise ValueError(
            "Unsupported duplicate_frame_policy: "
            f"{duplicate_frame_policy!r}"
        )

    raw_frames = np.asarray(frame_indices)
    raw_strengths = np.asarray(strengths)

    if raw_frames.ndim != 1:
        raise ValueError(
            "frame_indices must be one-dimensional; "
            f"got shape {raw_frames.shape}"
        )

    if raw_strengths.ndim != 1:
        raise ValueError(
            "strengths must be one-dimensional; "
            f"got shape {raw_strengths.shape}"
        )

    if raw_frames.size != raw_strengths.size:
        raise ValueError(
            "frame_indices and strengths must have equal "
            f"lengths: {raw_frames.size} != "
            f"{raw_strengths.size}"
        )

    if not np.issubdtype(
        raw_frames.dtype,
        np.integer,
    ):
        raise TypeError(
            "frame_indices must contain integers; "
            f"got dtype {raw_frames.dtype}"
        )

    if not np.issubdtype(
        raw_strengths.dtype,
        np.number,
    ):
        raise TypeError(
            "strengths must be numeric; "
            f"got dtype {raw_strengths.dtype}"
        )

    frames = np.ascontiguousarray(
        raw_frames,
        dtype=np.int64,
    )
    candidate_strengths = np.ascontiguousarray(
        raw_strengths,
        dtype=np.float64,
    )

    _require_finite_array(
        "strengths",
        candidate_strengths,
    )

    if np.any(frames < 0):
        invalid_frames = np.unique(
            frames[frames < 0]
        )

        raise ValueError(
            "frame_indices contains negative values: "
            f"{invalid_frames.tolist()}"
        )

    source_indices = np.arange(
        frames.size,
        dtype=np.int64,
    )

    if frames.size == 0:
        return SortedBoundaryCandidates(
            frame_indices=frames,
            strengths=candidate_strengths,
            source_indices=source_indices,
        )

    order = np.argsort(
        frames,
        kind="stable",
    )

    result = SortedBoundaryCandidates(
        frame_indices=np.ascontiguousarray(
            frames[order],
            dtype=np.int64,
        ),
        strengths=np.ascontiguousarray(
            candidate_strengths[order],
            dtype=np.float64,
        ),
        source_indices=np.ascontiguousarray(
            source_indices[order],
            dtype=np.int64,
        ),
    )

    if result.has_duplicate_frames:
        raise ValueError(
            "Duplicate Boundary candidate frames are not "
            "allowed under duplicate_frame_policy='error': "
            f"{result.duplicate_frames.tolist()}"
        )

    return result


#9.1.10
def cluster_boundary_seeds(
    candidates: SortedBoundaryCandidates,
    *,
    link_distance_frames: int,
) -> tuple[BoundarySeedCluster, ...]:
    """Group sorted Boundary candidates into transitive seed clusters.

    Consecutive candidates belong to the same cluster when their frame
    distance is less than or equal to ``link_distance_frames``.

    Clustering is transitive. For example, frames ``[10, 12, 14]`` form
    one cluster when ``link_distance_frames == 2``, even though the
    distance between the first and last frames is 4.

    Parameters
    ----------
    candidates:
        Candidates sorted by ``stable_sort_boundary_candidates``.
        Duplicate frames must already have been rejected.
    link_distance_frames:
        Maximum distance between consecutive candidates in one cluster.

    Returns
    -------
    tuple[BoundarySeedCluster, ...]
        Seed clusters ordered by frame. Seed indices are contiguous from
        zero.

    Raises
    ------
    ValueError
        If the link distance is negative, the candidate sequence is not
        strictly increasing, or candidate arrays are inconsistent.
    """

    if link_distance_frames < 0:
        raise ValueError(
            "link_distance_frames must be >= 0"
        )

    frames = candidates.frame_indices
    strengths = candidates.strengths

    if frames.size != strengths.size:
        raise ValueError(
            "Candidate frame and strength lengths differ"
        )

    if frames.size == 0:
        return ()

    if np.any(np.diff(frames) <= 0):
        raise ValueError(
            "Seed clustering requires strictly increasing "
            "candidate frames"
        )

    cluster_starts = np.concatenate(
        (
            np.asarray([0], dtype=np.int64),
            np.flatnonzero(
                np.diff(frames) > link_distance_frames
            ).astype(np.int64)
            + 1,
        )
    )

    cluster_ends = np.concatenate(
        (
            cluster_starts[1:],
            np.asarray(
                [frames.size],
                dtype=np.int64,
            ),
        )
    )

    clusters: list[BoundarySeedCluster] = []

    for seed_index, (start, end) in enumerate(
        zip(
            cluster_starts,
            cluster_ends,
            strict=True,
        )
    ):
        start_index = int(start)
        end_index = int(end)

        member_frames = np.ascontiguousarray(
            frames[start_index:end_index],
            dtype=np.int64,
        )
        member_strengths = np.ascontiguousarray(
            strengths[start_index:end_index],
            dtype=np.float64,
        )

        peak_offset = _select_first_maximum_index(
            member_strengths
        )
        peak_frame = int(
            member_frames[peak_offset]
        )
        peak_strength = float(
            member_strengths[peak_offset]
        )

        clusters.append(
            BoundarySeedCluster(
                seed_index=seed_index,
                member_frame_indices=member_frames,
                member_strengths=member_strengths,
                first_frame=int(member_frames[0]),
                last_frame=int(member_frames[-1]),
                peak_frame=peak_frame,
                peak_strength=peak_strength,
            )
        )

    result = tuple(clusters)

    _validate_boundary_seed_clusters(
        result,
        candidates=candidates,
        link_distance_frames=link_distance_frames,
    )

    return result


def _select_first_maximum_index(
    values: FloatArray,
) -> int:
    """Return the first index holding the maximum finite value."""

    array = _require_float64_vector(
        "values",
        values,
    )

    if array.size == 0:
        raise ValueError(
            "Cannot select a maximum from an empty array"
        )

    _require_finite_array(
        "values",
        array,
    )

    maximum = float(np.max(array))
    matches = np.flatnonzero(
        array == maximum
    )

    if matches.size == 0:
        raise RuntimeError(
            "Maximum value was not found in its source array"
        )

    return int(matches[0])


def _validate_boundary_seed_clusters(
    clusters: tuple[BoundarySeedCluster, ...],
    *,
    candidates: SortedBoundaryCandidates,
    link_distance_frames: int,
) -> None:
    """Validate coverage, ordering, and cluster separation."""

    if not clusters:
        if candidates.candidate_count != 0:
            raise ValueError(
                "Non-empty candidates produced no clusters"
            )
        return

    expected_seed_indices = tuple(
        range(len(clusters))
    )
    actual_seed_indices = tuple(
        cluster.seed_index
        for cluster in clusters
    )

    if actual_seed_indices != expected_seed_indices:
        raise


# Task 9.1.12: Support threshold calculation
# Append this block to analysis/unit/boundary_region.py.
# dataclass and isfinite are already imported by that module.


@dataclass(frozen=True, slots=True)
class SupportThreshold:
    """Resolved temporal-support threshold for one Boundary seed."""

    peak_strength: float
    relative_level: float
    relative_threshold: float
    absolute_floor: float
    threshold: float
    floor_applied: bool

    def __post_init__(self) -> None:
        for name, value in (
            ("peak_strength", self.peak_strength),
            ("relative_level", self.relative_level),
            ("relative_threshold", self.relative_threshold),
            ("absolute_floor", self.absolute_floor),
            ("threshold", self.threshold),
        ):
            _require_finite(name, value)

        if self.peak_strength < 0.0:
            raise ValueError("peak_strength must be >= 0")
        _require_probability("relative_level", self.relative_level)
        if self.absolute_floor < 0.0:
            raise ValueError("absolute_floor must be >= 0")

        expected_relative = self.peak_strength * self.relative_level
        if not np.isclose(
            self.relative_threshold,
            expected_relative,
            rtol=0.0,
            atol=1.0e-15,
        ):
            raise ValueError(
                "relative_threshold does not equal "
                "peak_strength * relative_level"
            )

        expected_threshold = max(
            self.relative_threshold,
            self.absolute_floor,
        )
        if not np.isclose(
            self.threshold,
            expected_threshold,
            rtol=0.0,
            atol=1.0e-15,
        ):
            raise ValueError(
                "threshold does not equal max(relative_threshold, "
                "absolute_floor)"
            )

        expected_floor_applied = (
            self.absolute_floor > self.relative_threshold
        )
        if self.floor_applied != expected_floor_applied:
            raise ValueError("floor_applied is inconsistent")

        if self.threshold > self.peak_strength:
            raise ValueError(
                "support threshold exceeds peak strength"
            )


def calculate_support_threshold(
    peak_strength: float,
    *,
    relative_level: float,
    absolute_floor: float,
) -> SupportThreshold:
    """Resolve max(peak_strength * relative_level, absolute_floor)."""

    for name, value in (
        ("peak_strength", peak_strength),
        ("relative_level", relative_level),
        ("absolute_floor", absolute_floor),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value,
            (int, float, np.integer, np.floating),
        ):
            raise TypeError(f"{name} must be a real number")
        _require_finite(name, float(value))

    peak = float(peak_strength)
    level = float(relative_level)
    floor = float(absolute_floor)

    if peak < 0.0:
        raise ValueError("peak_strength must be >= 0")
    _require_probability("relative_level", level)
    if floor < 0.0:
        raise ValueError("absolute_floor must be >= 0")

    relative_threshold = peak * level
    threshold = max(relative_threshold, floor)

    if threshold > peak:
        raise ValueError(
            "Support threshold exceeds peak strength: "
            f"peak_strength={peak}, relative_level={level}, "
            f"absolute_floor={floor}, threshold={threshold}"
        )

    return SupportThreshold(
        peak_strength=peak,
        relative_level=level,
        relative_threshold=relative_threshold,
        absolute_floor=floor,
        threshold=threshold,
        floor_applied=floor > relative_threshold,
    )


# Task 9.1.13: left/right temporal-support search
# Append this block to analysis/unit/boundary_region.py.


@dataclass(frozen=True, slots=True)
class TemporalSupport:
    """Half-open temporal support found around one seed peak."""

    frame_count: int
    peak_frame: int
    threshold: float
    start_frame: int
    end_frame: int
    left_radius_used: int
    right_radius_used: int
    clipped_at_left_radius: bool
    clipped_at_right_radius: bool
    touched_utterance_start: bool
    touched_utterance_end: bool

    def __post_init__(self) -> None:
        if self.frame_count <= 0:
            raise ValueError("frame_count must be > 0")
        if self.peak_frame < 0:
            raise ValueError("peak_frame must be >= 0")
        _require_finite("threshold", self.threshold)
        if self.threshold < 0.0:
            raise ValueError("threshold must be >= 0")

        _require_half_open_interval(
            self.start_frame,
            self.end_frame,
        )
        if self.end_frame > self.frame_count:
            raise ValueError("temporal support exceeds frame_count")

        if not self.start_frame <= self.peak_frame < self.end_frame:
            raise ValueError("peak_frame must be inside temporal support")

        if self.left_radius_used != self.peak_frame - self.start_frame:
            raise ValueError("left_radius_used is inconsistent")

        if self.right_radius_used != self.end_frame - self.peak_frame - 1:
            raise ValueError("right_radius_used is inconsistent")

        if self.left_radius_used < 0 or self.right_radius_used < 0:
            raise ValueError("support radii must be >= 0")

        if self.touched_utterance_start != (self.start_frame == 0):
            raise ValueError("touched_utterance_start is inconsistent")
        if self.touched_utterance_end != (
            self.end_frame == self.frame_count
        ):
            raise ValueError("touched_utterance_end is inconsistent")


def find_temporal_support(
    boundary_strength: FloatArray,
    *,
    peak_frame: int,
    threshold: float,
    maximum_radius_frames: int,
) -> TemporalSupport:
    """Find a contiguous threshold-supported interval around a seed peak.

    Starting at ``peak_frame``, exploration proceeds independently to the
    left and right. A neighboring frame is included only when:

    - it is inside the utterance,
    - its distance from the peak does not exceed
      ``maximum_radius_frames``, and
    - ``boundary_strength[frame] >= threshold``.

    The returned support is a half-open interval ``[start_frame, end_frame)``.
    A single below-threshold frame stops exploration in that direction.
    """

    strength = _require_float64_vector(
        "boundary_strength",
        boundary_strength,
    )

    if strength.size == 0:
        raise ValueError("boundary_strength cannot be empty")

    _require_finite_array("boundary_strength", strength)

    if np.any(strength < 0.0):
        raise ValueError("boundary_strength must be nonnegative")

    if isinstance(peak_frame, (bool, np.bool_)) or not isinstance(
        peak_frame,
        (int, np.integer),
    ):
        raise TypeError("peak_frame must be an integer")

    peak = int(peak_frame)
    if not 0 <= peak < strength.size:
        raise ValueError(
            "peak_frame is outside boundary_strength: "
            f"peak_frame={peak}, frame_count={strength.size}"
        )

    if isinstance(maximum_radius_frames, (bool, np.bool_)) or not isinstance(
        maximum_radius_frames,
        (int, np.integer),
    ):
        raise TypeError("maximum_radius_frames must be an integer")

    maximum_radius = int(maximum_radius_frames)
    if maximum_radius < 0:
        raise ValueError("maximum_radius_frames must be >= 0")

    if isinstance(threshold, (bool, np.bool_)) or not isinstance(
        threshold,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError("threshold must be a real number")

    resolved_threshold = float(threshold)
    _require_finite("threshold", resolved_threshold)
    if resolved_threshold < 0.0:
        raise ValueError("threshold must be >= 0")

    peak_strength = float(strength[peak])
    if peak_strength < resolved_threshold:
        raise ValueError(
            "peak frame does not satisfy support threshold: "
            f"strength={peak_strength}, threshold={resolved_threshold}"
        )

    start = peak
    left_steps = 0
    while left_steps < maximum_radius and start > 0:
        candidate = start - 1
        if float(strength[candidate]) < resolved_threshold:
            break
        start = candidate
        left_steps += 1

    end_inclusive = peak
    right_steps = 0
    last_frame = int(strength.size - 1)
    while right_steps < maximum_radius and end_inclusive < last_frame:
        candidate = end_inclusive + 1
        if float(strength[candidate]) < resolved_threshold:
            break
        end_inclusive = candidate
        right_steps += 1

    end = end_inclusive + 1

    left_radius_limit_reached = (
        left_steps == maximum_radius
        and start > 0
        and float(strength[start - 1]) >= resolved_threshold
    )
    right_radius_limit_reached = (
        right_steps == maximum_radius
        and end_inclusive < last_frame
        and float(strength[end_inclusive + 1]) >= resolved_threshold
    )

    return TemporalSupport(
        frame_count=int(strength.size),
        peak_frame=peak,
        threshold=resolved_threshold,
        start_frame=start,
        end_frame=end,
        left_radius_used=left_steps,
        right_radius_used=right_steps,
        clipped_at_left_radius=left_radius_limit_reached,
        clipped_at_right_radius=right_radius_limit_reached,
        touched_utterance_start=start == 0,
        touched_utterance_end=end == strength.size,
    )


#9.1.14
# Task 9.1.14: plateau detection and InitialBoundaryRegion construction
# Append this block to analysis/unit/boundary_region.py.


def find_representative_plateau(
    boundary_strength: FloatArray,
    *,
    representative_frame: int,
    representative_strength: float,
) -> tuple[int, int, float]:
    """Find the maximal equal-valued plateau containing a representative.

    Equality is exact in schema version 1 because representative_strength is
    required to originate from the same boundary_strength array.
    """

    strength = _require_float64_vector(
        "boundary_strength",
        boundary_strength,
    )
    if strength.size == 0:
        raise ValueError("boundary_strength cannot be empty")
    _require_finite_array("boundary_strength", strength)

    if isinstance(representative_frame, (bool, np.bool_)) or not isinstance(
        representative_frame,
        (int, np.integer),
    ):
        raise TypeError("representative_frame must be an integer")

    frame = int(representative_frame)
    if not 0 <= frame < strength.size:
        raise ValueError(
            "representative_frame is outside boundary_strength: "
            f"frame={frame}, frame_count={strength.size}"
        )

    if isinstance(representative_strength, (bool, np.bool_)) or not isinstance(
        representative_strength,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError("representative_strength must be a real number")

    value = float(representative_strength)
    _require_finite("representative_strength", value)

    actual = float(strength[frame])
    if actual != value:
        raise ValueError(
            "representative_strength does not match boundary_strength at "
            f"representative_frame: stored={value!r}, actual={actual!r}"
        )

    start = frame
    while start > 0 and float(strength[start - 1]) == value:
        start -= 1

    end = frame + 1
    while end < strength.size and float(strength[end]) == value:
        end += 1

    center = (start + end - 1) / 2.0
    return start, end, center


def build_initial_boundary_region(
    boundary_strength: FloatArray,
    *,
    seed: BoundarySeedCluster,
    temporal_support: TemporalSupport,
    initial_region_index: int,
) -> InitialBoundaryRegion:
    """Build one InitialBoundaryRegion from a seed and temporal support."""

    strength = _require_float64_vector(
        "boundary_strength",
        boundary_strength,
    )
    if strength.size == 0:
        raise ValueError("boundary_strength cannot be empty")
    _require_finite_array("boundary_strength", strength)

    if isinstance(initial_region_index, (bool, np.bool_)) or not isinstance(
        initial_region_index,
        (int, np.integer),
    ):
        raise TypeError("initial_region_index must be an integer")
    region_index = int(initial_region_index)
    if region_index < 0:
        raise ValueError("initial_region_index must be >= 0")

    if temporal_support.frame_count != strength.size:
        raise ValueError(
            "TemporalSupport frame count mismatch: "
            f"support={temporal_support.frame_count}, "
            f"boundary_strength={strength.size}"
        )

    if seed.peak_frame != temporal_support.peak_frame:
        raise ValueError(
            "Seed peak and TemporalSupport peak differ: "
            f"seed={seed.peak_frame}, "
            f"support={temporal_support.peak_frame}"
        )

    if not 0 <= seed.first_frame <= seed.last_frame < strength.size:
        raise ValueError("Seed member envelope is outside boundary_strength")

    if np.any(seed.member_frame_indices >= strength.size):
        raise ValueError("Seed member frame is outside boundary_strength")

    actual_peak_strength = float(strength[seed.peak_frame])
    if actual_peak_strength != seed.peak_strength:
        raise ValueError(
            "Seed peak strength does not match boundary_strength: "
            f"seed={seed.peak_strength!r}, actual={actual_peak_strength!r}"
        )

    plateau_start, plateau_end, plateau_center = (
        find_representative_plateau(
            strength,
            representative_frame=seed.peak_frame,
            representative_strength=seed.peak_strength,
        )
    )

    support_start = min(
        temporal_support.start_frame,
        seed.first_frame,
        plateau_start,
    )
    support_end = max(
        temporal_support.end_frame,
        seed.last_frame + 1,
        plateau_end,
    )

    if support_end > strength.size:
        raise ValueError("Initial Region support exceeds frame count")

    region = InitialBoundaryRegion(
        initial_region_index=region_index,
        seed_index=seed.seed_index,
        support_start_frame=support_start,
        support_end_frame=support_end,
        representative_frame=seed.peak_frame,
        representative_strength=seed.peak_strength,
        plateau_start_frame=plateau_start,
        plateau_end_frame=plateau_end,
        plateau_center_frame=plateau_center,
    )

    members = seed.member_frame_indices
    if np.any(members < region.support_start_frame) or np.any(
        members >= region.support_end_frame
    ):
        raise RuntimeError("Initial Region does not contain every seed member")

    return region


def build_initial_boundary_regions(
    boundary_strength: FloatArray,
    *,
    seeds: tuple[BoundarySeedCluster, ...],
    temporal_supports: tuple[TemporalSupport, ...],
) -> tuple[InitialBoundaryRegion, ...]:
    """Build ordered InitialBoundaryRegions for aligned seeds/supports."""

    if len(seeds) != len(temporal_supports):
        raise ValueError(
            "seeds and temporal_supports must have equal lengths: "
            f"{len(seeds)} != {len(temporal_supports)}"
        )

    regions = tuple(
        build_initial_boundary_region(
            boundary_strength,
            seed=seed,
            temporal_support=temporal_support,
            initial_region_index=index,
        )
        for index, (seed, temporal_support) in enumerate(
            zip(seeds, temporal_supports, strict=True)
        )
    )

    for expected_index, (seed, region) in enumerate(
        zip(seeds, regions, strict=True)
    ):
        if seed.seed_index != expected_index:
            raise ValueError("Seed indices must be contiguous from zero")
        if region.initial_region_index != expected_index:
            raise RuntimeError("Initial Region index is inconsistent")
        if region.seed_index != seed.seed_index:
            raise RuntimeError("Initial Region seed index is inconsistent")

    return regions


#9.1.15
@dataclass(frozen=True, slots=True)
class RobustScaleNormalization:
    """Scale-wise median/MAD normalization result."""

    magnitude_median: FloatArray
    magnitude_mad: FloatArray
    normalized_magnitude: FloatArray
    valid_scale_mask: BoolArray
    zero_mad_mask: BoolArray


def normalize_scale_magnitude_robustly(
    magnitude: FloatArray,
    normalization: str = "median_mad",
    zero_mad_policy: str = "zero_activity",
) -> RobustScaleNormalization:
    """Normalize magnitude independently along each scale.

    The input layout is scale x frame. Each scale row is normalized
    over its frame axis using its temporal median and raw median
    absolute deviation.

    The Gaussian consistency factor 1.4826 is not applied. Scales
    whose raw MAD is exactly zero are treated as zero activity.
    """
    _validate_scale_magnitude_normalization_input(
        magnitude,
        normalization,
        zero_mad_policy,
    )

    magnitude_median = np.asarray(
        np.median(
            magnitude,
            axis=1,
        ),
        dtype=np.float64,
    )

    centered_magnitude = np.asarray(
        magnitude - magnitude_median[:, None],
        dtype=np.float64,
    )

    absolute_deviation = np.asarray(
        np.abs(centered_magnitude),
        dtype=np.float64,
    )

    magnitude_mad = np.asarray(
        np.median(
            absolute_deviation,
            axis=1,
        ),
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

    normalized_magnitude = np.zeros(
        magnitude.shape,
        dtype=np.float64,
    )

    np.divide(
        centered_magnitude,
        magnitude_mad[:, None],
        out=normalized_magnitude,
        where=valid_scale_mask[:, None],
    )

    result = RobustScaleNormalization(
        magnitude_median=magnitude_median,
        magnitude_mad=magnitude_mad,
        normalized_magnitude=normalized_magnitude,
        valid_scale_mask=valid_scale_mask,
        zero_mad_mask=zero_mad_mask,
    )

    _validate_robust_scale_normalization_result(
        magnitude,
        result,
    )

    return result


def _validate_scale_magnitude_normalization_input(
    magnitude: FloatArray,
    normalization: str,
    zero_mad_policy: str,
) -> None:
    """Validate Task 9.1.15 input values."""
    if normalization != "median_mad":
        raise ValueError(
            "normalization must be 'median_mad'; "
            f"got {normalization!r}"
        )

    if zero_mad_policy != "zero_activity":
        raise ValueError(
            "zero_mad_policy must be 'zero_activity'; "
            f"got {zero_mad_policy!r}"
        )

    if not isinstance(magnitude, np.ndarray):
        raise TypeError(
            "magnitude must be a numpy.ndarray; "
            f"got {type(magnitude).__name__}"
        )

    if magnitude.dtype != np.dtype(np.float64):
        raise TypeError(
            "magnitude dtype must be float64; "
            f"got {magnitude.dtype}"
        )

    if magnitude.ndim != 2:
        raise ValueError(
            "magnitude must have shape "
            "(scale_count, frame_count); "
            f"got {magnitude.shape}"
        )

    scale_count, frame_count = magnitude.shape

    if scale_count == 0:
        raise ValueError(
            "magnitude must contain at least one scale"
        )

    if frame_count == 0:
        raise ValueError(
            "magnitude must contain at least one frame"
        )

    if not np.all(np.isfinite(magnitude)):
        raise ValueError(
            "magnitude must contain only finite values"
        )

    if np.any(magnitude < 0.0):
        minimum_value = float(np.min(magnitude))
        raise ValueError(
            "magnitude must contain only non-negative values; "
            f"minimum value was {minimum_value!r}"
        )


def _validate_robust_scale_normalization_result(
    source_magnitude: FloatArray,
    result: RobustScaleNormalization,
) -> None:
    """Validate Task 9.1.15 output invariants."""
    scale_count, frame_count = source_magnitude.shape

    scale_shape = (scale_count,)
    magnitude_shape = (
        scale_count,
        frame_count,
    )

    if result.magnitude_median.shape != scale_shape:
        raise RuntimeError(
            "magnitude_median has invalid shape: "
            f"expected {scale_shape}, "
            f"got {result.magnitude_median.shape}"
        )

    if result.magnitude_mad.shape != scale_shape:
        raise RuntimeError(
            "magnitude_mad has invalid shape: "
            f"expected {scale_shape}, "
            f"got {result.magnitude_mad.shape}"
        )

    if result.normalized_magnitude.shape != magnitude_shape:
        raise RuntimeError(
            "normalized_magnitude has invalid shape: "
            f"expected {magnitude_shape}, "
            f"got {result.normalized_magnitude.shape}"
        )

    if result.valid_scale_mask.shape != scale_shape:
        raise RuntimeError(
            "valid_scale_mask has invalid shape: "
            f"expected {scale_shape}, "
            f"got {result.valid_scale_mask.shape}"
        )

    if result.zero_mad_mask.shape != scale_shape:
        raise RuntimeError(
            "zero_mad_mask has invalid shape: "
            f"expected {scale_shape}, "
            f"got {result.zero_mad_mask.shape}"
        )

    if result.magnitude_median.dtype != np.dtype(np.float64):
        raise RuntimeError(
            "magnitude_median dtype must be float64"
        )

    if result.magnitude_mad.dtype != np.dtype(np.float64):
        raise RuntimeError(
            "magnitude_mad dtype must be float64"
        )

    if (
        result.normalized_magnitude.dtype
        != np.dtype(np.float64)
    ):
        raise RuntimeError(
            "normalized_magnitude dtype must be float64"
        )

    if result.valid_scale_mask.dtype != np.dtype(np.bool_):
        raise RuntimeError(
            "valid_scale_mask dtype must be bool"
        )

    if result.zero_mad_mask.dtype != np.dtype(np.bool_):
        raise RuntimeError(
            "zero_mad_mask dtype must be bool"
        )

    if not np.all(np.isfinite(result.magnitude_median)):
        raise RuntimeError(
            "magnitude_median contains non-finite values"
        )

    if not np.all(np.isfinite(result.magnitude_mad)):
        raise RuntimeError(
            "magnitude_mad contains non-finite values"
        )

    if np.any(result.magnitude_mad < 0.0):
        raise RuntimeError(
            "magnitude_mad contains negative values"
        )

    if not np.all(
        np.isfinite(result.normalized_magnitude)
    ):
        raise RuntimeError(
            "normalized_magnitude contains non-finite values"
        )

    expected_zero_mad_mask = np.asarray(
        result.magnitude_mad == 0.0,
        dtype=np.bool_,
    )

    if not np.array_equal(
        result.zero_mad_mask,
        expected_zero_mad_mask,
    ):
        raise RuntimeError(
            "zero_mad_mask does not match "
            "magnitude_mad == 0.0"
        )

    expected_valid_scale_mask = np.logical_not(
        result.zero_mad_mask
    )

    if not np.array_equal(
        result.valid_scale_mask,
        expected_valid_scale_mask,
    ):
        raise RuntimeError(
            "valid_scale_mask must be the inverse "
            "of zero_mad_mask"
        )

    if np.any(result.zero_mad_mask):
        zero_mad_values = result.normalized_magnitude[
            result.zero_mad_mask,
            :,
        ]

        if not np.all(zero_mad_values == 0.0):
            raise RuntimeError(
                "zero-MAD scales must have all-zero "
                "normalized magnitude"
            )

    if not np.any(result.valid_scale_mask):
        return

    valid_normalized = result.normalized_magnitude[
        result.valid_scale_mask,
        :,
    ]

    normalized_median = np.asarray(
        np.median(
            valid_normalized,
            axis=1,
        ),
        dtype=np.float64,
    )

    normalized_mad = np.asarray(
        np.median(
            np.abs(
                valid_normalized
                - normalized_median[:, None]
            ),
            axis=1,
        ),
        dtype=np.float64,
    )

    if not np.allclose(
        normalized_median,
        0.0,
        rtol=1.0e-10,
        atol=1.0e-12,
    ):
        maximum_error = float(
            np.max(
                np.abs(normalized_median)
            )
        )
        raise RuntimeError(
            "normalized median is not approximately zero; "
            f"maximum error was {maximum_error!r}"
        )

    if not np.allclose(
        normalized_mad,
        1.0,
        rtol=1.0e-10,
        atol=1.0e-12,
    ):
        maximum_error = float(
            np.max(
                np.abs(normalized_mad - 1.0)
            )
        )
        raise RuntimeError(
            "normalized raw MAD is not approximately one; "
            f"maximum error was {maximum_error!r}"
        )


#9.1.16


@dataclass(frozen=True, slots=True)
class ScaleChangeEvidence:
    """Scale-wise temporal change evidence.

    ``change_evidence[s, t]`` is the absolute one-frame backward
    difference of normalized magnitude for scale ``s`` at frame
    ``t``.

    Frame zero is always set to zero because no preceding frame is
    available.
    """

    change_evidence: FloatArray
    valid_scale_mask: BoolArray
    zero_mad_mask: BoolArray


def calculate_scale_change_evidence(
    normalization: RobustScaleNormalization,
) -> ScaleChangeEvidence:
    """Calculate one-frame backward absolute differences by scale.

    The input is the result of Task 9.1.15. For each scale ``s`` and
    frame ``t > 0``, the change evidence is calculated as:

        abs(
            normalized_magnitude[s, t]
            - normalized_magnitude[s, t - 1]
        )

    Frame zero is set to zero. This function does not perform
    smoothing, thresholding, boolean activity classification or
    Region-level aggregation.

    Parameters
    ----------
    normalization:
        Valid Task 9.1.15 scale-wise robust normalization result.

    Returns
    -------
    ScaleChangeEvidence
        Non-negative float64 change evidence with the same scale x
        frame shape as the normalized magnitude.

    Raises
    ------
    TypeError
        If ``normalization`` is not a
        ``RobustScaleNormalization`` object.
    ValueError
        If the input arrays do not satisfy the Task 9.1.15 result
        contract.
    RuntimeError
        If the generated change evidence violates an internal
        Task 9.1.16 invariant.
    """
    _validate_scale_change_input(
        normalization
    )

    normalized_magnitude = (
        normalization.normalized_magnitude
    )

    change_evidence = np.zeros(
        normalized_magnitude.shape,
        dtype=np.float64,
    )

    if normalized_magnitude.shape[1] > 1:
        np.subtract(
            normalized_magnitude[:, 1:],
            normalized_magnitude[:, :-1],
            out=change_evidence[:, 1:],
        )

        np.abs(
            change_evidence[:, 1:],
            out=change_evidence[:, 1:],
        )

    result = ScaleChangeEvidence(
        change_evidence=change_evidence,
        valid_scale_mask=np.asarray(
            normalization.valid_scale_mask,
            dtype=np.bool_,
        ).copy(),
        zero_mad_mask=np.asarray(
            normalization.zero_mad_mask,
            dtype=np.bool_,
        ).copy(),
    )

    _validate_scale_change_evidence_result(
        normalization,
        result,
    )

    return result


def _validate_scale_change_input(
    normalization: RobustScaleNormalization,
) -> None:
    """Validate the Task 9.1.15 result used by Task 9.1.16."""
    if not isinstance(
        normalization,
        RobustScaleNormalization,
    ):
        raise TypeError(
            "normalization must be a "
            "RobustScaleNormalization; "
            f"got {type(normalization).__name__}"
        )

    magnitude_median = normalization.magnitude_median
    magnitude_mad = normalization.magnitude_mad
    normalized_magnitude = (
        normalization.normalized_magnitude
    )
    valid_scale_mask = (
        normalization.valid_scale_mask
    )
    zero_mad_mask = normalization.zero_mad_mask

    if not isinstance(
        magnitude_median,
        np.ndarray,
    ):
        raise ValueError(
            "magnitude_median must be a numpy.ndarray"
        )

    if not isinstance(
        magnitude_mad,
        np.ndarray,
    ):
        raise ValueError(
            "magnitude_mad must be a numpy.ndarray"
        )

    if not isinstance(
        normalized_magnitude,
        np.ndarray,
    ):
        raise ValueError(
            "normalized_magnitude must be a numpy.ndarray"
        )

    if not isinstance(
        valid_scale_mask,
        np.ndarray,
    ):
        raise ValueError(
            "valid_scale_mask must be a numpy.ndarray"
        )

    if not isinstance(
        zero_mad_mask,
        np.ndarray,
    ):
        raise ValueError(
            "zero_mad_mask must be a numpy.ndarray"
        )

    if normalized_magnitude.dtype != np.dtype(np.float64):
        raise ValueError(
            "normalized_magnitude dtype must be float64; "
            f"got {normalized_magnitude.dtype}"
        )

    if normalized_magnitude.ndim != 2:
        raise ValueError(
            "normalized_magnitude must have shape "
            "(scale_count, frame_count); "
            f"got {normalized_magnitude.shape}"
        )

    scale_count, frame_count = (
        normalized_magnitude.shape
    )

    if scale_count == 0:
        raise ValueError(
            "normalized_magnitude must contain "
            "at least one scale"
        )

    if frame_count == 0:
        raise ValueError(
            "normalized_magnitude must contain "
            "at least one frame"
        )

    expected_scale_shape = (scale_count,)

    if magnitude_median.shape != expected_scale_shape:
        raise ValueError(
            "magnitude_median has invalid shape: "
            f"expected {expected_scale_shape}, "
            f"got {magnitude_median.shape}"
        )

    if magnitude_mad.shape != expected_scale_shape:
        raise ValueError(
            "magnitude_mad has invalid shape: "
            f"expected {expected_scale_shape}, "
            f"got {magnitude_mad.shape}"
        )

    if valid_scale_mask.shape != expected_scale_shape:
        raise ValueError(
            "valid_scale_mask has invalid shape: "
            f"expected {expected_scale_shape}, "
            f"got {valid_scale_mask.shape}"
        )

    if zero_mad_mask.shape != expected_scale_shape:
        raise ValueError(
            "zero_mad_mask has invalid shape: "
            f"expected {expected_scale_shape}, "
            f"got {zero_mad_mask.shape}"
        )

    if magnitude_median.dtype != np.dtype(np.float64):
        raise ValueError(
            "magnitude_median dtype must be float64; "
            f"got {magnitude_median.dtype}"
        )

    if magnitude_mad.dtype != np.dtype(np.float64):
        raise ValueError(
            "magnitude_mad dtype must be float64; "
            f"got {magnitude_mad.dtype}"
        )

    if valid_scale_mask.dtype != np.dtype(np.bool_):
        raise ValueError(
            "valid_scale_mask dtype must be bool; "
            f"got {valid_scale_mask.dtype}"
        )

    if zero_mad_mask.dtype != np.dtype(np.bool_):
        raise ValueError(
            "zero_mad_mask dtype must be bool; "
            f"got {zero_mad_mask.dtype}"
        )

    if not np.all(np.isfinite(magnitude_median)):
        raise ValueError(
            "magnitude_median contains non-finite values"
        )

    if not np.all(np.isfinite(magnitude_mad)):
        raise ValueError(
            "magnitude_mad contains non-finite values"
        )

    if np.any(magnitude_mad < 0.0):
        raise ValueError(
            "magnitude_mad contains negative values"
        )

    if not np.all(
        np.isfinite(normalized_magnitude)
    ):
        raise ValueError(
            "normalized_magnitude contains "
            "non-finite values"
        )

    expected_zero_mad_mask = np.asarray(
        magnitude_mad == 0.0,
        dtype=np.bool_,
    )

    if not np.array_equal(
        zero_mad_mask,
        expected_zero_mad_mask,
    ):
        raise ValueError(
            "zero_mad_mask does not match "
            "magnitude_mad == 0.0"
        )

    if not np.array_equal(
        valid_scale_mask,
        np.logical_not(zero_mad_mask),
    ):
        raise ValueError(
            "valid_scale_mask must be the logical "
            "inverse of zero_mad_mask"
        )

    if np.any(zero_mad_mask):
        zero_mad_normalized = normalized_magnitude[
            zero_mad_mask,
            :,
        ]

        if not np.all(zero_mad_normalized == 0.0):
            raise ValueError(
                "zero-MAD scales must have all-zero "
                "normalized magnitude"
            )


def _validate_scale_change_evidence_result(
    normalization: RobustScaleNormalization,
    result: ScaleChangeEvidence,
) -> None:
    """Validate all Task 9.1.16 output invariants."""
    normalized_magnitude = (
        normalization.normalized_magnitude
    )
    scale_count, frame_count = (
        normalized_magnitude.shape
    )

    expected_magnitude_shape = (
        scale_count,
        frame_count,
    )
    expected_scale_shape = (
        scale_count,
    )

    if result.change_evidence.shape != expected_magnitude_shape:
        raise RuntimeError(
            "change_evidence has invalid shape: "
            f"expected {expected_magnitude_shape}, "
            f"got {result.change_evidence.shape}"
        )

    if result.valid_scale_mask.shape != expected_scale_shape:
        raise RuntimeError(
            "valid_scale_mask has invalid shape: "
            f"expected {expected_scale_shape}, "
            f"got {result.valid_scale_mask.shape}"
        )

    if result.zero_mad_mask.shape != expected_scale_shape:
        raise RuntimeError(
            "zero_mad_mask has invalid shape: "
            f"expected {expected_scale_shape}, "
            f"got {result.zero_mad_mask.shape}"
        )

    if result.change_evidence.dtype != np.dtype(np.float64):
        raise RuntimeError(
            "change_evidence dtype must be float64; "
            f"got {result.change_evidence.dtype}"
        )

    if result.valid_scale_mask.dtype != np.dtype(np.bool_):
        raise RuntimeError(
            "valid_scale_mask dtype must be bool; "
            f"got {result.valid_scale_mask.dtype}"
        )

    if result.zero_mad_mask.dtype != np.dtype(np.bool_):
        raise RuntimeError(
            "zero_mad_mask dtype must be bool; "
            f"got {result.zero_mad_mask.dtype}"
        )

    if not np.all(
        np.isfinite(result.change_evidence)
    ):
        raise RuntimeError(
            "change_evidence contains non-finite values"
        )

    if np.any(result.change_evidence < 0.0):
        raise RuntimeError(
            "change_evidence contains negative values"
        )

    if not np.all(
        result.change_evidence[:, 0] == 0.0
    ):
        raise RuntimeError(
            "change_evidence at frame zero must be zero"
        )

    if not np.array_equal(
        result.valid_scale_mask,
        normalization.valid_scale_mask,
    ):
        raise RuntimeError(
            "output valid_scale_mask does not match "
            "the normalization result"
        )

    if not np.array_equal(
        result.zero_mad_mask,
        normalization.zero_mad_mask,
    ):
        raise RuntimeError(
            "output zero_mad_mask does not match "
            "the normalization result"
        )

    if not np.array_equal(
        result.valid_scale_mask,
        np.logical_not(result.zero_mad_mask),
    ):
        raise RuntimeError(
            "valid_scale_mask must be the logical "
            "inverse of zero_mad_mask"
        )

    if frame_count > 1:
        expected_change = np.abs(
            normalized_magnitude[:, 1:]
            - normalized_magnitude[:, :-1]
        )

        if not np.array_equal(
            result.change_evidence[:, 1:],
            expected_change,
        ):
            maximum_error = float(
                np.max(
                    np.abs(
                        result.change_evidence[:, 1:]
                        - expected_change
                    )
                )
            )
            raise RuntimeError(
                "change_evidence does not match the "
                "one-frame backward absolute difference; "
                f"maximum error was {maximum_error!r}"
            )

    if np.any(result.zero_mad_mask):
        zero_mad_change = result.change_evidence[
            result.zero_mad_mask,
            :,
        ]

        if not np.all(zero_mad_change == 0.0):
            raise RuntimeError(
                "zero-MAD scales must have all-zero "
                "change evidence"
            )


DEFAULT_SCALE_CHANGE_THRESHOLD = 1.0

#9.1.17
@dataclass(frozen=True, slots=True)
class ScaleChangeThresholdConfig:
    """Fixed absolute threshold policy for scale change evidence.

    Version 1 uses an absolute threshold of 1.0 in raw-MAD
    normalized backward-difference units.

    Values equal to the threshold are active. Frame zero, invalid
    scales and zero-MAD scales remain inactive. Explicit threshold
    values may be supplied for diagnostics and ablation studies.
    """

    absolute_threshold: float = (
        DEFAULT_SCALE_CHANGE_THRESHOLD
    )
    threshold_policy: str = "fixed_absolute"
    comparison: str = "greater_than_or_equal"
    first_frame_policy: str = "inactive"
    invalid_scale_policy: str = "inactive"
    smoothing_policy: str = "none"

    def __post_init__(self) -> None:
        if isinstance(self.absolute_threshold, bool):
            raise TypeError(
                "absolute_threshold must be a real number, "
                "not bool"
            )

        try:
            threshold = float(self.absolute_threshold)
        except (TypeError, ValueError) as error:
            raise TypeError(
                "absolute_threshold must be a real number"
            ) from error

        if not np.isfinite(threshold):
            raise ValueError(
                "absolute_threshold must be finite"
            )

        if threshold <= 0.0:
            raise ValueError(
                "absolute_threshold must be greater than zero; "
                f"got {threshold!r}"
            )

        if self.threshold_policy != "fixed_absolute":
            raise ValueError(
                "threshold_policy must be "
                "'fixed_absolute'; "
                f"got {self.threshold_policy!r}"
            )

        if self.comparison != "greater_than_or_equal":
            raise ValueError(
                "comparison must be "
                "'greater_than_or_equal'; "
                f"got {self.comparison!r}"
            )

        if self.first_frame_policy != "inactive":
            raise ValueError(
                "first_frame_policy must be 'inactive'; "
                f"got {self.first_frame_policy!r}"
            )

        if self.invalid_scale_policy != "inactive":
            raise ValueError(
                "invalid_scale_policy must be 'inactive'; "
                f"got {self.invalid_scale_policy!r}"
            )

        if self.smoothing_policy != "none":
            raise ValueError(
                "smoothing_policy must be 'none'; "
                f"got {self.smoothing_policy!r}"
            )

        object.__setattr__(
            self,
            "absolute_threshold",
            threshold,
        )


@dataclass(frozen=True, slots=True)
class ScaleChangeActivity:
    """Boolean activity mask derived from scale change evidence."""

    change_active: BoolArray
    absolute_threshold: float
    valid_scale_mask: BoolArray
    zero_mad_mask: BoolArray


def classify_scale_change_activity(
    evidence: ScaleChangeEvidence,
    config: ScaleChangeThresholdConfig,
) -> ScaleChangeActivity:
    """Classify scale changes using a fixed absolute threshold.

    Version 1 applies a single absolute threshold to all valid
    scales and frames. Equality is active.

    Frame zero, invalid scales and zero-MAD scales are always
    inactive. No smoothing, adaptive thresholding or Region-level
    aggregation is performed.
    """
    _validate_scale_change_activity_input(
        evidence,
        config,
    )

    change_active = np.asarray(
        evidence.change_evidence
        >= config.absolute_threshold,
        dtype=np.bool_,
    )

    change_active[:, 0] = False

    change_active[
        np.logical_not(evidence.valid_scale_mask),
        :,
    ] = False

    change_active[
        evidence.zero_mad_mask,
        :,
    ] = False

    result = ScaleChangeActivity(
        change_active=change_active,
        absolute_threshold=config.absolute_threshold,
        valid_scale_mask=np.asarray(
            evidence.valid_scale_mask,
            dtype=np.bool_,
        ).copy(),
        zero_mad_mask=np.asarray(
            evidence.zero_mad_mask,
            dtype=np.bool_,
        ).copy(),
    )

    _validate_scale_change_activity_result(
        evidence,
        config,
        result,
    )

    return result


def _validate_scale_change_activity_input(
    evidence: ScaleChangeEvidence,
    config: ScaleChangeThresholdConfig,
) -> None:
    """Validate fixed-threshold activity classification input."""
    if not isinstance(
        evidence,
        ScaleChangeEvidence,
    ):
        raise TypeError(
            "evidence must be a ScaleChangeEvidence; "
            f"got {type(evidence).__name__}"
        )

    if not isinstance(
        config,
        ScaleChangeThresholdConfig,
    ):
        raise TypeError(
            "config must be a ScaleChangeThresholdConfig; "
            f"got {type(config).__name__}"
        )

    change_evidence = evidence.change_evidence
    valid_scale_mask = evidence.valid_scale_mask
    zero_mad_mask = evidence.zero_mad_mask

    if not isinstance(
        change_evidence,
        np.ndarray,
    ):
        raise ValueError(
            "change_evidence must be a numpy.ndarray"
        )

    if not isinstance(
        valid_scale_mask,
        np.ndarray,
    ):
        raise ValueError(
            "valid_scale_mask must be a numpy.ndarray"
        )

    if not isinstance(
        zero_mad_mask,
        np.ndarray,
    ):
        raise ValueError(
            "zero_mad_mask must be a numpy.ndarray"
        )

    if change_evidence.dtype != np.dtype(np.float64):
        raise ValueError(
            "change_evidence dtype must be float64; "
            f"got {change_evidence.dtype}"
        )

    if change_evidence.ndim != 2:
        raise ValueError(
            "change_evidence must have shape "
            "(scale_count, frame_count); "
            f"got {change_evidence.shape}"
        )

    scale_count, frame_count = change_evidence.shape

    if scale_count == 0:
        raise ValueError(
            "change_evidence must contain "
            "at least one scale"
        )

    if frame_count == 0:
        raise ValueError(
            "change_evidence must contain "
            "at least one frame"
        )

    expected_scale_shape = (scale_count,)

    if valid_scale_mask.shape != expected_scale_shape:
        raise ValueError(
            "valid_scale_mask has invalid shape: "
            f"expected {expected_scale_shape}, "
            f"got {valid_scale_mask.shape}"
        )

    if zero_mad_mask.shape != expected_scale_shape:
        raise ValueError(
            "zero_mad_mask has invalid shape: "
            f"expected {expected_scale_shape}, "
            f"got {zero_mad_mask.shape}"
        )

    if valid_scale_mask.dtype != np.dtype(np.bool_):
        raise ValueError(
            "valid_scale_mask dtype must be bool; "
            f"got {valid_scale_mask.dtype}"
        )

    if zero_mad_mask.dtype != np.dtype(np.bool_):
        raise ValueError(
            "zero_mad_mask dtype must be bool; "
            f"got {zero_mad_mask.dtype}"
        )

    if not np.all(np.isfinite(change_evidence)):
        raise ValueError(
            "change_evidence contains non-finite values"
        )

    if np.any(change_evidence < 0.0):
        raise ValueError(
            "change_evidence contains negative values"
        )

    if not np.all(change_evidence[:, 0] == 0.0):
        raise ValueError(
            "change_evidence at frame zero must be zero"
        )

    if not np.array_equal(
        valid_scale_mask,
        np.logical_not(zero_mad_mask),
    ):
        raise ValueError(
            "valid_scale_mask must be the logical "
            "inverse of zero_mad_mask"
        )

    if np.any(zero_mad_mask):
        zero_mad_change = change_evidence[
            zero_mad_mask,
            :,
        ]

        if not np.all(zero_mad_change == 0.0):
            raise ValueError(
                "zero-MAD scales must have all-zero "
                "change evidence"
            )


def _validate_scale_change_activity_result(
    evidence: ScaleChangeEvidence,
    config: ScaleChangeThresholdConfig,
    result: ScaleChangeActivity,
) -> None:
    """Validate fixed-threshold activity output invariants."""
    scale_count, frame_count = (
        evidence.change_evidence.shape
    )

    expected_activity_shape = (
        scale_count,
        frame_count,
    )
    expected_scale_shape = (
        scale_count,
    )

    if result.change_active.shape != expected_activity_shape:
        raise RuntimeError(
            "change_active has invalid shape: "
            f"expected {expected_activity_shape}, "
            f"got {result.change_active.shape}"
        )

    if result.valid_scale_mask.shape != expected_scale_shape:
        raise RuntimeError(
            "valid_scale_mask has invalid shape: "
            f"expected {expected_scale_shape}, "
            f"got {result.valid_scale_mask.shape}"
        )

    if result.zero_mad_mask.shape != expected_scale_shape:
        raise RuntimeError(
            "zero_mad_mask has invalid shape: "
            f"expected {expected_scale_shape}, "
            f"got {result.zero_mad_mask.shape}"
        )

    if result.change_active.dtype != np.dtype(np.bool_):
        raise RuntimeError(
            "change_active dtype must be bool; "
            f"got {result.change_active.dtype}"
        )

    if result.valid_scale_mask.dtype != np.dtype(np.bool_):
        raise RuntimeError(
            "valid_scale_mask dtype must be bool; "
            f"got {result.valid_scale_mask.dtype}"
        )

    if result.zero_mad_mask.dtype != np.dtype(np.bool_):
        raise RuntimeError(
            "zero_mad_mask dtype must be bool; "
            f"got {result.zero_mad_mask.dtype}"
        )

    if result.absolute_threshold != config.absolute_threshold:
        raise RuntimeError(
            "result threshold does not match config threshold"
        )

    if not np.all(
        np.logical_not(result.change_active[:, 0])
    ):
        raise RuntimeError(
            "change_active at frame zero must be false"
        )

    if not np.array_equal(
        result.valid_scale_mask,
        evidence.valid_scale_mask,
    ):
        raise RuntimeError(
            "output valid_scale_mask does not match evidence"
        )

    if not np.array_equal(
        result.zero_mad_mask,
        evidence.zero_mad_mask,
    ):
        raise RuntimeError(
            "output zero_mad_mask does not match evidence"
        )

    if np.any(result.zero_mad_mask):
        if np.any(
            result.change_active[
                result.zero_mad_mask,
                :,
            ]
        ):
            raise RuntimeError(
                "zero-MAD scales must remain inactive"
            )

    if np.any(
        result.change_active[
            np.logical_not(result.valid_scale_mask),
            :,
        ]
    ):
        raise RuntimeError(
            "invalid scales must remain inactive"
        )

    expected_active = np.asarray(
        evidence.change_evidence
        >= config.absolute_threshold,
        dtype=np.bool_,
    )

    expected_active[:, 0] = False
    expected_active[
        np.logical_not(evidence.valid_scale_mask),
        :,
    ] = False
    expected_active[
        evidence.zero_mad_mask,
        :,
    ] = False

    if not np.array_equal(
        result.change_active,
        expected_active,
    ):
        raise RuntimeError(
            "change_active does not match the fixed "
            "absolute threshold policy"
        )