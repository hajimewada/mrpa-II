# MRPA-II

**Multi-Resolution Prosodic Analysis II**

MRPA-II is a research project investigating whether prosodic structure
can be discovered directly from acoustic signals without assuming
predefined linguistic categories such as pitch accent, accentual phrase,
downstep, tone, tone sandhi, stress, syllable, or word.

Rather than treating prosody as a collection of language-specific
labels, MRPA-II models an interpolated acoustic trajectory as a
continuous prosodic field observed across multiple temporal scales.

Within this field, recurrent changes in prosodic activity are used to
discover a small set of structural primitives:
```text
Boundary Region
Prosodic Unit
Nucleus
Prominence Context
Reliability
```

A Boundary is represented primarily as a variable-length transition region, together with a representative frame for downstream processing. Boundaries partition the continuous field into variable-length Prosodic Units. A Nucleus is then selected from the internal prominence structure of each Unit rather than being assigned in advance to a vowel, mora, syllable, or word.

Linguistic categories and alignments are introduced only after the acoustic topology has been constructed. Phone, mora, vowel, word, and language-specific prosodic labels are therefore used for evaluation and interpretation, not as prerequisites for discovery.

The long-term goal is the discovery of a Universal Prosodic Topology (UPT): a representation in which language-specific prosodic systems can be compared as different configurations of a shared acoustic and multi-scale topology.


## Vision

MRPA-II is part of a broader research program aimed at modeling language
through topology rather than predefined symbolic categories.

```text
GNST
  ↓
Semantic Topology

MRPA-II
  ↓
Prosodic Topology

Semantic Topology × Prosodic Topology
                  ↓
        Linguistic Topology
                  ↓
             LLINGTOPOL

Semantic Topology × Prosodic Topology
                  ↓
        Linguistic Topology
```

Within this framework:

- GNST investigates semantic structure that emerges without relying exclusively on predefined token boundaries.
- MRPA-II investigates prosodic structure that emerges from a continuous acoustic field across multiple temporal scales.
- LLINGTOPOL aims to integrate semantic and prosodic topology into a shared topological representation of language.

The objective is not to discard established linguistic categories. Instead, the project asks whether those categories can be recovered, compared, or reinterpreted after a more general topology has first been constructed from observable structure.


## Core Hypotheses

MRPA-II is organized around four central hypotheses.

### H1. Prosodic structure emerges from variable-length regions and nodes

Prosodic organization is not assumed to be fundamentally composed of fixed units such as syllables, moras, words, accentual phrases, or intonation phrases.

MRPA-II instead investigates whether variable-length Boundary Regions and Prosodic Units can emerge directly from continuous acoustic evidence.

A Prosodic Unit is defined only after Boundary evidence has been organized into temporally supported regions. Its duration is therefore determined by the observed prosodic field rather than by a fixed time window or a predefined linguistic host.

### H2. Boundary and Nucleus are more fundamental than labels

MRPA-II treats the following as candidate universal primitives:
```text
Continuous Prosodic Field
          ↓
    Boundary Regions
          ↓
 Variable-Length Units
          ↓
 Unit-Internal Nuclei
```

A Boundary is not reduced to a single point. It is represented as:
```text
Boundary =
    temporal support interval
    + representative frame
    + multi-scale evidence
    + contextual evidence
    + reliability
```

Language-specific concepts are treated as later interpretations of this more general structure, including:

- Pitch Accent
- Downstep
- Tone
- Tone Sandhi
- Stress
- Accentual Phrase
- intonation phrase

### H3. ScaleProfile provides a shared cmulti-scale oordinate system

Prosodic organization operates simultaneously across multiple temporal scales.

MRPA-II represents this organization through a continuous ScaleProfile rather than through a predefined hierarchy of language-specific prosodic categories.

The current pipeline uses scale-wise acoustic magnitude as an auxiliary source of cross-scale evidence. Each scale is normalized independently over time using its median and raw median absolute deviation. Temporal change evidence is then calculated from the one-frame backward absolute difference of the normalized signal.

```text
ScaleProfile magnitude
          ↓
scale-wise median / raw-MAD normalization
          ↓
normalized magnitude
          ↓
one-frame temporal change evidence
          ↓
cross-scale activity
```

Boundary strength remains the primary evidence for constructing temporal Boundary support. Scale-wise change is used to evaluate whether that Boundary evidence is supported across contiguous regions of scale.

The working hypothesis is that language-specific prosodic systems may occupy different regions, trajectories, or configurations within this shared multi-scale coordinate system.

### H4. Topology precedes linguistic interpretation

Prosodic topology should first be constructed from acoustic evidence.

The initial discovery process does not use:
- hone boundaries
- mora boundaries
- vowel identity
- syllable boundaries
- word boundaries
- part-of-speech information
- syntactic boundaries
- punctuation
- language-specific prosodic labels

These forms of linguistic information are introduced later through alignment, evaluation, and language-adapter stages.

The resulting workflow is:
```text
Acoustic Signal
      ↓
Continuous Prosodic Field
      ↓
Multi-Scale Evidence
      ↓
Boundary Regions
      ↓
Variable-Length Prosodic Units
      ↓
Unit-Internal Nuclei
      ↓
Linguistic Evaluation and Interpretation
```

This separation makes it possible to test whether familiar language-specific categories correspond to stable structures in the discovered topology, rather than building those categories into the analysis from the beginning.


## Design Principles

### Boundary Region First

Prosodic structure begins with the discovery of acoustic changes that
may function as boundaries.

An isolated change point is not treated as a complete Boundary. MRPA-II
first groups and validates Boundary evidence as a variable-length
transition region:
```text
Raw Boundary Candidates
          ↓
Boundary Seed Cluster
          ↓
Initial Boundary Region
          ↓
Validated Boundary Region
```

A Boundary Region preserves both a temporal support interval and a representative frame:
```text
Boundary =
    support interval
    + representative frame
```

The support interval represents the temporally distributed transition evidence. The representative frame provides a deterministic coordinate for visualization, compatibility with point-based processing, and subsequent Prosodic Unit construction.

MRPA-II does not assume that every detected acoustic change corresponds to a traditional linguistic boundary. Boundary Regions remain acoustic structures until they are evaluated against linguistic information at a later stage.

### Continuous Evidence Before Discrete Structure

MRPA-II begins with an interpolated acoustic trajectory treated as a continuous prosodic field.

Boundary Regions, Prosodic Units, and Nuclei are derived from this field. They are not imposed on it in advance.
```text
Continuous Prosodic Field
          ↓
Multi-Scale Acoustic Evidence
          ↓
Boundary Regions
          ↓
Variable-Length Prosodic Units
          ↓
Unit-Internal Nuclei
```

Discrete structures are introduced only after their temporal support, multi-scale evidence, and reliability can be represented explicitly.

### Topology Before Labels

MRPA-II does not assign predefined linguistic labels during the initial discovery stages.

The acoustic topology is constructed first. Linguistic interpretation follows.

The initial construction does not use:

- phone boundaries;
- mora boundaries;
- vowel identity;
- syllable boundaries;
- word boundaries;
- part-of-speech information;
- syntactic boundaries;
- punctuation;
- language-specific prosodic labels.

These sources of information are reserved for later alignment, evaluation, and interpretation.

This separation allows MRPA-II to test whether established linguistic categories correspond to recurrent structures in the discovered topology rather than assuming those categories from the beginning.

### Universal Before Language-Specific

The initial representation should remain language-independent whenever the available acoustic evidence permits.

Language-specific concepts are introduced only after the shared representation has been constructed and evaluated.

Examples include:

- pitch accent;
- downstep;
- tone;
- tone sandhi;
- stress;
- accentual phrase;
- intonation phrase.

These concepts may be represented through language adapters, evaluation layers, or mappings from the shared topology. They are not treated as prerequisites for acoustic discovery.

### Variable-Length Representation

Boundary Regions and Prosodic Units are not assumed to have fixed durations.

MRPA-II does not define its structures using a fixed number of frames, a fixed number of milliseconds, or a predefined linguistic host such as a mora, syllable, or word.

Instead:

- Boundary Region width is determined from temporal Boundary evidence;
- Prosodic Unit length is determined by successive representative Boundary coordinates;
- Nucleus selection is performed within the resulting Unit;
- phone, mora, vowel, and word alignment is applied afterward.

Candidate structures may therefore be:

- short or long;
- densely or sparsely distributed;
- adjacent or nested;
- locally defined;
- hierarchically related;
- recursively organized.

### Raw Evidence Is Preserved

MRPA-II does not overwrite or discard the evidence from which higher structures are constructed.

The pipeline preserves, where available:

- continuous Boundary strength;
- raw Boundary candidate locations and strengths;
- Boundary seed membership;
- Boundary Region support intervals;
- representative Boundary coordinates;
- ScaleProfile magnitude;
- scale-wise normalization statistics;
- scale-wise temporal change evidence;
- voicing and interpolation reliability;
- continuous Nucleus strength;
- raw Nucleus candidates.

Derived structures are stored as new artifacts. This makes later diagnostics, visualization, ablation, and reprocessing possible without reconstructing the original evidence from reduced labels.

### Temporal Construction and Cross-Scale Validation Are Separate

Boundary strength and ScaleProfile change evidence have distinct roles.

```text
Boundary strength
↓
temporal support and representative Boundary
 
ScaleProfile change evidence
↓
cross-scale validation of that Boundary support
```

Boundary strength is the primary source for constructing the temporal extent of a Boundary Region.

ScaleProfile magnitude is first normalized independently across time for each scale using its median and raw median absolute deviation. A one-frame backward absolute difference is then used as scale-wise temporal change evidence.

A fixed absolute threshold converts this continuous change evidence into a boolean activity mask:

```text
change_active[s, t] =
change_evidence[s, t] >= 1.0
```

Version 1 uses the following fixed policy:

- threshold policy: fixed_absolute;
- default threshold: 1.0;
- comparison: greater_than_or_equal;
- rame zero: inactive;
- invalid scales: inactive;
- zero-MAD scales: inactive;
- smoothing: none;
- adaptive thresholding: disabled.

Cross-scale activity is supporting evidence. It does not independently create or delete a Boundary Region.

### Reliability Is Evidence, Not a Deletion Rule

Observed voicing and interpolation masks provide information about the reliability of the continuous prosodic field.

These indicators are retained as Region-level measurements and later confidence components. They are not used as immediate hard-deletion rules.

Likewise, a Boundary Region with no active scale under the current threshold remains part of the output. It records weak or absent cross-scale support rather than becoming an automatically rejected Boundary.

### Deterministic Construction

The same input and configuration must produce the same result.

MRPA-II therefore requires deterministic behavior for:

- candidate ordering;
- seed clustering;
- representative selection;
- support construction;
- scale normalization;
- temporal change evidence;
- threshold classification;
- Region merging;
- Unit boundary construction;
- serialization.

When a selection rule encounters equal evidence, the earliest frame is preferred unless a different deterministic policy is explicitly specified.

## Universal Prosodic Primitives

MRPA-II currently investigates four candidate language-independent
primitives:

```text
Continuous Prosodic Field
Boundary Region
Representative Boundary
Prosodic Unit
Nucleus
ScaleProfile
Prominence Context
Reliability
Recursive Containment
```

### Continuous Prosodic Field

The interpolated acoustic trajectory provides a continuous temporal domain in which prosodic structure can be investigated.

Observed and interpolated frames remain distinguishable through reliability masks.

### Boundary Region

A Boundary Region is a variable-length transition interval supported by acoustic Boundary evidence.

It is represented as a half-open interval:

```text
[support_start_frame, support_end_frame)
```

A Boundary Region may also retain:

- raw candidate membership;
- representative frame and strength;
- temporal support properties;
- multi-scale change support;
- surrounding prominence;
- voicing and interpolation reliability;
- component and composite confidence.


### Representative Boundary

A Representative Boundary is a single deterministic coordinate selected from a Boundary Region.

It is used for:

- Prosodic Unit partitioning;
- visualization;
- indexing and search;
- compatibility with point-based processing.

The representative coordinate does not replace the Region support interval.

### Prosodic Unit

A Prosodic Unit is the variable-length interval between successive Unit boundary coordinates.

Its initial form is constructed only after representative Boundary coordinates and utterance edges have been organized into a strictly increasing sequence.

The Boundary Region support interval remains available as a transition zone between adjacent Units.

### Nucleus

A Nucleus is a Unit-internal prominence structure.

MRPA-II does not assume that a Nucleus must be hosted by a predetermined vowel, mora, syllable, or word. Raw Nucleus evidence is first discovered from the acoustic field. Primary Nucleus selection is then performed within each Prosodic Unit.

### A Unit may contain:

```text
zero or one primary Nucleus
zero or more secondary prominence candidates
```

The exact primary and secondary classification is determined in a later Milestone.

### ScaleProfile

ScaleProfile is the shared multi-scale coordinate system used to describe how acoustic activity is distributed across temporal scales.

In the current Boundary Region pipeline, ScaleProfile supports cross-scale validation through:

```text
absolute magnitude
↓
scale-wise median / raw-MAD normalization
↓
one-frame backward absolute difference
↓
fixed-threshold activity mask
```

ScaleProfile change evidence supplements temporal Boundary evidence. It is not interpreted directly as a language-specific prosodic label.

### Prominence Context

Prominence Context represents the acoustic activity surrounding a Boundary Region.

Left and right prominence measurements are used to investigate whether a Region separates two locally prominent areas. They remain distinct from final Nucleus selection.

### Reliability

Reliability records how strongly a measurement depends on observed or interpolated acoustic information.

Examples include:

- observed voicing ratio;
- interpolation ratio;
- longest interpolated run;
- valid and zero-MAD scale masks;
- availability flags for optional evidence.

Reliability values are retained for diagnosis and confidence calculation rather than treated as hidden preprocessing decisions.

### Recursive Containment

Recursive containment remains a long-term representational hypothesis.

Prosodic structures observed at different temporal scales may eventually be organized into nested or linked topological structures. The current Milestone does not impose a finalized recursive hierarchy.

### Current Core Representations

The current implementation uses explicit intermediate representations rather than a single finalized ProsodicNode.

The principal structures include:

```text
BoundarySeedCluster
TemporalSupport
InitialBoundaryRegion
RobustScaleNormalization
ScaleChangeEvidence
ScaleChangeActivity
BoundaryRegion
BoundaryRegionResult
```

These types separate distinct stages of evidence construction and make their invariants independently testable.

The conceptual relationship is:

```text
BoundarySeedCluster
+
TemporalSupport
↓
InitialBoundaryRegion
+
ScaleChangeActivity
↓
BoundaryRegion
↓
Prosodic Unit Construction
↓
Unit-Internal Nucleus Selection
```

### Future Prosodic Node

A recursively organized ProsodicNode remains a possible long-term interface:

Python
@dataclass
class ProsodicNode:
  start: float
  end: float
  left_boundary: object
  right_boundary: object
  primary_nucleus: object | None
  secondary_prominences: tuple[object, ...]
  scale_profile: object
  reliability: object
  children: tuple["ProsodicNode", ...]

This is a conceptual interface, not a finalized implementation.

The current pipeline intentionally constructs and validates Boundary Regions, Prosodic Units, Nucleus evidence, and reliability information as separate artifacts before deciding whether they should be unified into a recursive node representation.

This staged approach prevents an assumed hierarchy from being embedded into the discovery process before the acoustic structure has been evaluated.


## Research Pipeline

### Implemented Acoustic Evidence Pipeline

MRPA-II currently provides a validated and persistent acoustic-analysis
pipeline from waveform input to continuous Boundary and Nucleus
evidence.

```text
Audio
  ↓
F0 Extraction
  ↓
Time-Axis and Metadata Validation
  ↓
Voicing and Interpolation Mask Construction
  ↓
Continuous F0 Interpolation
  ↓
CWT Signal Preparation
  ↓
Physical Period and Scale Generation
  ↓
Continuous Wavelet Transform
  ↓
CWT Result Validation
  ↓
ScaleProfile Feature Extraction
  ↓
Scale-Level and Frame-Level Statistics
  ↓
Boundary Evidence Construction
  ↓
Boundary Strength Computation
  ↓
Raw Boundary Candidate Discovery
  ↓
Nucleus Evidence Construction
  ↓
Nucleus Strength Computation
  ↓
Raw Nucleus Candidate Discovery
```

This pipeline transforms an interpolated continuous-F0 track into
validated CWT, ScaleProfile, and Boundary candidate representations.
Each processing stage produces compressed numerical arrays and
versioned JSON metadata.

Each processing stage produces compressed numerical arrays and versioned JSON metadata. The pipeline preserves the continuous evidence from which candidate structures are derived, including:

- observed and interpolated F0;
- time coordinates;
- voicing and interpolation masks;
- CWT coefficients and scale coordinates;
- ScaleProfile magnitude and summary statistics;
- continuous Boundary strength;
- raw Boundary candidate positions and strengths;
- continuous Nucleus strength;
- raw Nucleus candidate positions and strengths.

Raw Boundary and Nucleus candidates are retained as acoustic evidence. They are not treated as finalized linguistic labels.

### Implemented Boundary Region Foundation

The current Milestone extends point-based Boundary candidates into variable-length Boundary Regions.

The implemented foundation currently includes:
```text
Raw Boundary Candidates
↓
Stable Candidate Ordering
↓
Boundary Seed Clustering
↓
Deterministic Seed Representative Selection
↓
Support Threshold Calculation
↓
Left and Right Temporal Support Search
↓
Representative Plateau Detection
↓
Initial Boundary Region Construction
```

Each InitialBoundaryRegion preserves:

- the originating seed identity;
- all seed-member frames;
- the temporal support interval;
- the representative Boundary frame;
- the representative Boundary strength;
- the representative plateau;
- edge and radius-clipping diagnostics.

Region intervals use half-open coordinates:

```text
[support_start_frame, support_end_frame)
```

Initial Boundary Regions may overlap. Overlap is permitted at this stage because each Region is constructed independently from its seed cluster. Overlap and small-gap consolidation are handled in a later Region merging stage.

### Implemented Cross-Scale Evidence Pipeline

MRPA-II uses ScaleProfile change as auxiliary evidence for determining whether a temporal Boundary Region receives support across multiple scales.

The implemented cross-scale pipeline is:

```text
ScaleProfile Magnitude
↓
Scale-Wise Temporal Median
↓
Scale-Wise Raw Median Absolute Deviation
↓
Robustly Normalized Magnitude
↓
One-Frame Backward Absolute Difference
↓
Continuous Scale Change Evidence
↓
Fixed Absolute Threshold
↓
Boolean Scale Change Activity
```

For scale s and frame t, normalized magnitude is computed as:

```text
normalized_magnitude[s, t] =
  (
    magnitude[s, t]
    - magnitude_median[s]
  )
  / magnitude_mad[s]
```

The implementation uses the raw median absolute deviation:

- no Gaussian consistency factor is applied;
- no logarithmic transform is applied;
- negative normalized values are preserved;
- no epsilon is added to a zero MAD;
- a zero-MAD scale is explicitly marked invalid and assigned zero normalized activity.

Temporal change evidence is calculated using a one-frame backward absolute difference:

```text
change_evidence[s, 0] = 0
 
change_evidence[s, t] =
  abs(
    normalized_magnitude[s, t]
    - normalized_magnitude[s, t - 1]
)

```

Version 1 converts this continuous evidence into a boolean activity mask using a fixed absolute threshold:

```text
change_active[s, t] =
  change_evidence[s, t] >= 1.0
```

The fixed threshold policy is:

```text
threshold_policy = fixed_absolute
default_threshold = 1.0
comparison = greater_than_or_equal
first_frame_policy = inactive
invalid_scale_policy = inactive
zero_mad_policy = inactive
smoothing_policy = none
adaptive_thresholding = disable
```

The default threshold was selected after diagnostics on ten JSUT basic5000 utterances. A threshold of 0.75 remains available as a sensitivity-oriented comparison value.

Scale change activity is supporting evidence. It does not independently create, delete, or linguistically classify a Boundary Region.

### Current Boundary Region Construction Stage

The next stage aggregates frame-level scale activity within each Initial Boundary Region.

```text
Initial Boundary Region
+
Continuous Scale Change Evidence
+
Boolean Scale Change Activity
↓
Region-Level Cross-Scale Metrics
```

Planned Region-level measurements include:

- maximum change evidence per scale;
- active-frame count per scale;
- active-frame ratio per scale;
- any-active scale mask;
- representative-frame active scale mask;
- active scale count;
- minimum active scale index;
- maximum active scale index;
- scale span;
- longest contiguous active-scale run;
- Region activity occupancy.

The principal structural metric is the longest contiguous active-scale run.

Scale span alone is insufficient because a small number of separated active scales can produce a large span without providing continuous cross-scale support.

A Region with no active scale remains in the output. This result means that cross-scale support was not observed under the current threshold. It does not invalidate or delete the temporal Boundary evidence.


### Planned Boundary Region Completion

Planned Boundary Region Completion

After Region-level cross-scale metrics are implemented, Milestone 9.1 continues through the following stages:

```text
Initial Boundary Regions
↓
Region-Level Cross-Scale Metrics
↓
Local Boundary Baseline
↓
Boundary Evidence Depth
↓
Left and Right Prominence Context
↓
Overlap and Conditional Gap Merging
↓
Transitive Region Consolidation
↓
Representative Boundary Recalculation
↓
Voicing and Interpolation Reliability
↓
Component Confidence
↓
Composite Confidence
↓
Final Boundary Regions
```

Signed CWT coefficients and phase are not available in the current ScaleProfile artifact. Prosodic valley depth based on a signed minimum-amplitude line is therefore recorded as unavailable rather than being inferred from absolute magnitude.

Boundary evidence depth remains distinct from prosodic valley depth:

```text
Boundary evidence depth
  = contrast in the existing Boundary strength signal
 
Prosodic valley depth
  = optional measurement requiring suitable signed evidence
```

Final Boundary Regions retain their complete support intervals together with deterministic representative coordinates.


### Planned Prosodic Unit and Nucleus Pipeline

After Boundary Region Construction is complete, representative Boundary coordinates and utterance edges are organized into a strictly increasing Boundary sequence.

```text
Utterance Start
+
Representative Boundary Coordinates
+
Utterance End
↓
Initial Prosodic Unit Intervals
```

Each initial Prosodic Unit is the half-open interval between successive Unit Boundary coordinates:

```text
unit[k] =
  (
    unit_boundary[k],
    unit_boundary[k + 1]
  )
```

Boundary Region support intervals are not discarded. They remain available as transition zones between adjacent Prosodic Units.

The subsequent pipeline is:

```text
Final Boundary Regions
↓
Representative Boundary Sequence
↓
Initial Variable-Length Prosodic Units
↓
Short or Unreliable Unit Consolidation
↓
Unit-Internal Nucleus Evaluation
↓
Primary Nucleus Selection
↓
Secondary Prominence Classification
↓
Prosodic Topology Construction
```

Raw Nucleus evidence is already available. Final Nucleus interpretation is deferred until Prosodic Units have been constructed.

Within each Unit, the intended initial policy is:

```text
zero or one primary Nucleus
zero or more secondary prominence candidates
```

A vowel, mora, syllable, or word is not selected in advance as the Nucleus host. These linguistic structures are used later to evaluate and interpret the acoustically selected prominence.

### Language Alignment and Evaluation

Linguistic alignment follows acoustic topology construction.

```text
Acoustic Topology
↓
Phone Alignment
↓
Mora and Vowel Evaluation
↓
Word and Phrase Evaluation
↓
Language-Specific Prosodic Interpretation
```

Available alignment and interpretation sources may include:

- forced-aligned phone intervals;
- mora and vowel structure;
- orthographic tokens;
- word boundaries;
- syntactic information;
- language-specific prosodic annotations.

These sources are used to evaluate the discovered structures rather than to define the initial Boundary Regions, Prosodic Units, or Nuclei.

### End-to-End Research Pipeline

The complete intended MRPA-II workflow is:

```text
Audio
↓
Observed F0 and Reliability Metadata
↓
Continuous Interpolated F0
↓
Continuous Wavelet Transform
↓
ScaleProfile
↓
Continuous Boundary and Nucleus Evidence
↓
Raw Boundary and Nucleus Candidates
↓
Boundary Seed Clusters
↓
Initial Boundary Regions
↓
Cross-Scale Validation
↓
Final Boundary Regions
↓
Representative Boundary Sequence
↓
Variable-Length Prosodic Units
↓
Unit-Internal Primary Nucleus Selection
↓
Secondary Prominence Classification
↓
Reliability and Confidence Modeling
↓
Prosodic Topology
↓
Linguistic Alignment and Interpretation
↓
Cross-Linguistic Evaluation
↓
Universal Prosodic Topology
```

## Implementation Status

The current implementation includes:

- F0 and time-axis validation;
- voicing and interpolation metadata;
- continuous F0 preparation;
- physical CWT scale generation;
- CWT computation and persistence;
- ScaleProfile extraction and persistence;
- continuous Boundary evidence;
- raw Boundary candidate extraction;
- continuous Nucleus evidence;
- raw Nucleus candidate extraction;
- JSUT batch processing;
- Boundary Seed clustering;
- temporal support construction;
- Initial Boundary Region construction;
- scale-wise median and raw-MAD normalization;
- scale-wise temporal change evidence;
- fixed-threshold scale activity classification.

The current development frontier is:

```text
Initial Boundary Region
↓
Region-Level Cross-Scale Metrics
```

The following remain planned research and implementation stages:

- Region-level cross-scale metric construction;
- local baseline and Boundary evidence depth;
- prominence-context evaluation;
- Region consolidation;
- Region confidence;
- final Unit Boundary sequence construction;
- variable-length Prosodic Unit construction;
- short or unreliable Unit consolidation;
- Unit-internal primary Nucleus selection;
- primary and secondary prominence separation;
- recursive or linked topology construction;
- systematic linguistic alignment;
- cross-linguistic evaluation.

## Current Implementation Status

### Completed Milestones

#### Milestone 1: Input validation and loading

Implemented functionality includes:

- command-line argument parsing;
- input and output path validation;
- continuous-F0 and time-axis loading;
- array-shape and finite-value validation;
- uniform sampling-period inference;
- optional voicing-mask loading;
- optional interpolation-mask loading;
- interpolation-metadata loading and consistency validation;
- interpolation-ratio validation.

#### Milestone 2: CWT signal preparation

Implemented functionality includes:

- F0-domain conversion;
- configurable signal centering;
- signal scaling infrastructure;
- dynamic-range validation;
- integrated preparation of the signal used for CWT computation.

#### Milestone 3: Physical scale generation

Implemented functionality includes:

- period-range resolution;
- logarithmic and linear period-grid generation;
- period-to-frequency conversion;
- frequency-to-scale conversion;
- physical-scale generation;
- scale and period round-trip validation;
- physical-coordinate summaries.

#### Milestone 4: Validated CWT extraction

Implemented functionality includes:

- CWT signal and scale validation;
- CWT configuration validation;
- continuous wavelet transform computation;
- coefficient-shape validation;
- finite-output validation;
- scale-frequency alignment validation;
- CWT result validation;
- CWT result summarization;
- integrated extraction orchestration;
- command-line integration;
- CLI acceptance testing.

#### Milestone 5: Metadata and output persistence

Implemented functionality includes:

- typed metadata schemas;
- CWT configuration metadata;
- prepared-signal metadata;
- physical-scale metadata;
- CWT result metadata;
- metadata construction;
- metadata validation;
- compressed CWT archive generation;
- JSON metadata persistence;
- CLI persistence integration;
- end-to-end persistence acceptance testing.


#### Milestone 6: CWT feature extraction and ScaleProfile construction

Implemented functionality includes:

- persisted CWT loading and validation;
- real and complex CWT magnitude computation;
- scale-level statistical feature extraction;
- frame-level statistical feature extraction;
- dominant-frequency, frequency-centroid, and frequency-dispersion computation;
- zero-energy frame handling;
- ScaleProfile construction and validation;
- versioned metadata construction and validation;
- compressed ScaleProfile archive generation;
- JSON metadata persistence;
- integrated extraction orchestration;
- command-line integration;
- end-to-end CLI acceptance testing.


#### Milestone 7: Boundary candidate discovery

Implemented functionality includes:

- persisted ScaleProfile loading and validation;
- frame-level feature-difference computation;
- median and MAD normalization;
- multi-feature Boundary evidence construction;
- weighted Boundary strength computation;
- Boundary strength validation;
- local-maximum detection;
- deterministic plateau handling;
- threshold-based candidate filtering;
- minimum candidate-distance enforcement;
- Boundary candidate construction and validation;
- versioned metadata construction and validation;
- compressed Boundary archive generation;
- JSON metadata persistence;
- integrated extraction orchestration;
- command-line integration;
- end-to-end CLI acceptance testing.

#### Milestone 8: Nucleus candidate discovery

Implemented functionality includes:

- persisted ScaleProfile loading and validation;
- persisted Boundary candidate loading and validation;
- local-contrast computation with configurable frame radius;
- median and MAD normalization of local contrast;
- six-feature Nucleus evidence construction;
- configurable weighted Nucleus strength computation;
- Nucleus strength validation;
- endpoint-aware local-maximum detection;
- deterministic first-index plateau handling;
- inclusive threshold-based candidate filtering;
- minimum candidate-distance enforcement;
- configurable Boundary-adjacent candidate exclusion;
- Nucleus candidate construction and validation;
- versioned metadata construction and validation;
- compressed Nucleus archive generation;
- strict JSON metadata persistence;
- integrated extraction orchestration;
- configurable command-line integration;
- end-to-end CLI acceptance and error-path testing.


#### Milestone 9: Boundary Region construction and cross-scale evidence preparation

Implemented functionality includes:

- persisted Boundary candidate loading and validation;
- persisted ScaleProfile loading and validation;
- persisted time-axis, voicing-mask, and interpolation-mask loading;
- deterministic candidate stable sorting;
- transitive seed clustering;
- representative-candidate selection;
- support-threshold computation;
- temporal-support discovery;
- representative plateau detection;
- Initial Boundary Region construction;
- half-open support interval representation;
- Boundary Region validation;
- scale-wise robust median/MAD normalization;
- normalized-magnitude validation;
- frame-wise change-evidence computation;
- change-evidence validation;
- fixed absolute-threshold policy;
- active-scale mask construction;
- threshold diagnostics and acceptance evaluation;
- versioned metadata construction;
- integrated orchestration;
- command-line integration;
- end-to-end acceptance testing.


The Nucleus output archive contains:

- `nucleus_strength`;
- `candidate_frame_indices`;
- `candidate_strengths`.

### Current validation status:

Threshold-policy tests                    : 52 passed
Normalization + threshold tests          : 126 passed
full test suite                           : 1,242 passed
failures                                  : 0
errors                                    : 0
git diff --check                          : no output

A known warning remains in PyWORLD 0.3.5 because its package initialization imports the deprecated `pkg_resources` API.

## Repository Status

MRPA-II is in active implementation.

MRPA-II is in active implementation.
The current codebase contains tested and integrated pipelines for:

- CWT extraction;
- ScaleProfile construction;
- Boundary candidate discovery;
- Nucleus candidate discovery;
- Boundary Region construction;
- cross-scale Boundary evidence preparation.

The Boundary Region pipeline introduces variable-length temporal support
regions and prepares the multi-scale evidence required for later
prosodic-unit construction.


## Current validation status:

```text
tests/test_extract_nucleus_candidates.py : 382 passed
full test suite                           : 1,116 passed
git diff --check                          : no output
```

One known non-blocking warning originates from the installed `pyworld`
0.3.5 package's use of the deprecated `pkg_resources` API.

## Current Output Formats

MRPA-II currently implements four connected processing stages:

```text
CWT extraction
    ↓
ScaleProfile extraction
    ↓
Boundary candidate discovery
    ↓
Nucleus candidate discovery
    ↓
Boundary Region construction
```

Each stage produces a compressed NumPy archive and a versioned JSON
metadata document.

If `--metadata-output` is not specified, the metadata filename is
derived from the corresponding output archive name.

### CWT outputs

```text
cwt.npz
cwt_metadata.json
```

The CWT archive contains:

```text
coefficients
frequencies
```

`coefficients` is a two-dimensional matrix with the shape:

```text
number_of_scales × number_of_frames
```

`frequencies` is a one-dimensional array aligned with the scale
dimension of the coefficient matrix.

The CWT metadata document contains:

```text
format_version
cwt_configuration
signal_summary
scale_summary
cwt_summary
```

It records the wavelet configuration, sampling period, sampling
frequency, transform method and precision, signal statistics, physical
frequency and scale ranges, output dimensions, and coefficient
statistics.

### ScaleProfile outputs

```text
scale_profile.npz
scale_profile_metadata.json
```

The ScaleProfile archive contains fourteen arrays:

```text
frequencies
magnitude
scale_mean
scale_std
scale_median
scale_max
scale_rms
frame_total
frame_mean
frame_max
dominant_scale_index
dominant_frequency_hz
frequency_centroid_hz
frequency_dispersion_hz
```

These arrays summarize the CWT magnitude across both scale and frame
dimensions. The associated metadata records the source CWT contract,
feature configuration, array shapes, scale statistics, and frame
statistics.

### Boundary candidate outputs

```text
boundary_candidates.npz
boundary_candidates_metadata.json
```

The Boundary archive contains:

```text
boundary_strength
candidate_frame_indices
candidate_strengths
```

Boundary candidates are derived from normalized frame-level changes in
six ScaleProfile features. Candidate discovery applies weighted evidence
integration, deterministic local-maximum detection, an inclusive
threshold, and minimum candidate-distance enforcement.

The associated metadata records the source ScaleProfile contract,
Boundary configuration, output shapes, strength statistics, and candidate
statistics.

### Nucleus candidate outputs

```text
nucleus_candidates.npz
nucleus_candidates_metadata.json
```

The Nucleus archive contains:

```text
nucleus_strength
candidate_frame_indices
candidate_strengths
```

Nucleus candidates are derived from normalized local contrast in six
ScaleProfile features. Candidate discovery applies configurable feature
weights, endpoint-aware local-maximum detection, deterministic
first-index plateau handling, an inclusive threshold, minimum
candidate-distance enforcement, and configurable exclusion around
Boundary candidates.

The associated metadata records:

```text
format_version
source_scale_profile
source_boundary
nucleus_configuration
shape_summary
nucleus_summary
```

The metadata includes source compatibility information, feature names and
weights, local-contrast configuration, candidate-selection settings,
output shapes, strength ranges, candidate statistics, and the number of
candidates removed by Boundary exclusion.

All persisted metadata uses versioned schemas and strict JSON
serialization. Candidate archives use compressed NumPy storage and are
validated against their source metadata before being written.

## Implemented Repository Structure

The implemented repository includes the following core components:

```text
mrpa-II/
├── analysis/
│   ├── boundary/
│   │   ├── __init__.py
│   │   └── extract_boundary_candidates.py
│   ├── f0/
│   │   ├── interpolate_f0.py
│   │   ├── extract_cwt.py
│   │   └── extract_scale_profile.py
│   └── nucleus/
│       ├── __init__.py
│       └── extract_nucleus_candidates.py
├── tests/
│   ├── test_extract_cwt.py
│   ├── test_extract_scale_profile.py
│   ├── test_extract_boundary_candidates.py
│   └── test_extract_nucleus_candidates.py
└── README.md
```

The implemented modules provide validated numerical processing,
versioned metadata, compressed persistence, command-line interfaces, and
end-to-end acceptance tests for the CWT, ScaleProfile, Boundary, and
Nucleus stages.


## Repository Roadmap

The repository currently implements the following connected analysis
stages:

```text
continuous F0
    ↓
CWT representation
    ↓
ScaleProfile features
    ↓
Boundary candidates
    ↓
Nucleus candidates
    ↓
Boundary Regions
```

Boundary candidates and Nucleus candidates are intermediate acoustic
evidence layers. The primary objective of the current implementation is
the construction of variable-length prosodic regions that preserve both
temporal support and multi-scale evidence.

The broader MRPA-II roadmap is:

```text
continuous F0
    ↓
CWT representation
    ↓
ScaleProfile
    ↓
Boundary candidates
    ↓
Boundary Regions
    ↓
Prosodic Units
    ↓
Nucleus assignment
    ↓
Recursive prosodic structures
    ↓
Topological representation
    ↓
Language-specific interpretation
```

The current implementation has completed the transition from
point-based Boundary candidates toward variable-length Boundary Regions.

Future milestones are expected to focus on:

- Initial Prosodic Unit construction from Boundary Regions;
- Region-level cross-scale evidence aggregation;
- Region confidence estimation and validation;
- assignment of primary and secondary Nucleus roles within Prosodic
  Units;
- recursive containment and hierarchical organization;
- overlapping and cross-scale prosodic relationships;
- prosodic topology construction;
- topology consistency validation;
- corpus-scale evaluation and diagnostics;
- language-specific interpretation layers.

The long-term goal of MRPA-II is to derive prosodic topology from
continuous acoustic structure before introducing linguistic categories
such as morae, syllables, words, accent phrases, or intonation phrases.

This design deliberately separates acoustic discovery from linguistic
interpretation. Boundary Regions, Prosodic Units, and later Topological
Structures are intended to remain language-independent intermediate
representations that can subsequently support language-specific
analysis.


## Installation

> [!IMPORTANT]
> The CWT, ScaleProfile, Boundary candidate, and Nucleus candidate
> pipelines are implemented and tested. Dependency installation should
> use the repository's current dependency specification.

### 1. System requirements

Baseline environment:

- Linux, macOS, or Windows;
- Python 3.11 or later;
- Git;
- a Python virtual environment.

The currently implemented CWT, ScaleProfile, Boundary, and Nucleus
pipelines use CPU-based numerical processing and do not require a GPU.

### 2. Clone the repository

```bash
git clone https://github.com/hajimewada/mrpa-II.git
cd mrpa-II
```

Confirm the repository state:

```bash
git status
git log -1 --oneline --decorate
```

### 3. Check the Python installation

```bash
python3 --version
```

The baseline is Python 3.11 or later.

If `python` already points to the intended Python installation, it may
be used instead of `python3`.

### 4. Create a virtual environment

#### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

#### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

After activation, verify the interpreter:

```bash
python --version
python -c "import sys; print(sys.executable)"
```

The executable path should point to the `.venv` directory.

### 5. Upgrade the Python packaging tools

```bash
python -m pip install --upgrade pip setuptools wheel
```

### 6. Install project dependencies

Install the dependencies declared by the repository:

```bash
python -m pip install -r requirements.txt
```

The implemented processing pipeline relies on packages for:

- numerical array processing;
- continuous wavelet analysis;
- F0 and audio processing;
- compressed NumPy persistence;
- JSON metadata persistence;
- automated testing.

A known non-blocking warning originates from `pyworld` 0.3.5 importing
the deprecated `pkg_resources` API.

## Executable Pipeline

The implemented command-line tools form a connected processing path:

```text
continuous F0 arrays
    ↓
extract_cwt.py
    ↓
extract_scale_profile.py
    ↓
extract_boundary_candidates.py
    ↓
extract_nucleus_candidates.py
```

Each stage validates its inputs and associated metadata before performing
new computation.

### 1. CWT extraction

The CWT command accepts an interpolated continuous-F0 array and its
corresponding time axis.

```bash
python analysis/f0/extract_cwt.py \
    --input continuous_f0.npy \
    --time-input time.npy \
    --output cwt.npz
```

The default output set is:

```text
cwt.npz
cwt_metadata.json
```

A metadata path may be specified explicitly:

```bash
python analysis/f0/extract_cwt.py \
    --input continuous_f0.npy \
    --time-input time.npy \
    --output cwt.npz \
    --metadata-output cwt_metadata.json
```

Optional voicing, interpolation-mask, and interpolation-metadata inputs
may be supplied when available:

```bash
python analysis/f0/extract_cwt.py \
    --input continuous_f0.npy \
    --time-input time.npy \
    --voicing-input voicing_mask.npy \
    --interpolation-mask-input interpolation_mask.npy \
    --interpolation-metadata interpolation_metadata.json \
    --output cwt.npz \
    --metadata-output cwt_metadata.json
```

### 2. ScaleProfile extraction

The ScaleProfile stage loads and validates the persisted CWT arrays and
metadata, then derives scale-level and frame-level feature summaries.

```bash
python analysis/f0/extract_scale_profile.py \
    --input cwt.npz \
    --metadata-input cwt_metadata.json \
    --output scale_profile.npz
```

The default output set is:

```text
scale_profile.npz
scale_profile_metadata.json
```

### 3. Boundary candidate discovery

The Boundary stage loads the validated ScaleProfile artifacts and
discovers candidate prosodic boundaries.

```bash
python analysis/boundary/extract_boundary_candidates.py \
    --input scale_profile.npz \
    --metadata-input scale_profile_metadata.json \
    --output boundary_candidates.npz
```

The default output set is:

```text
boundary_candidates.npz
boundary_candidates_metadata.json
```

Boundary threshold and candidate spacing can be overridden:

```bash
python analysis/boundary/extract_boundary_candidates.py \
    --input scale_profile.npz \
    --metadata-input scale_profile_metadata.json \
    --output boundary_candidates.npz \
    --threshold 1.0 \
    --minimum-distance 1
```

### 4. Nucleus candidate discovery

The Nucleus stage consumes both the ScaleProfile artifacts and the
Boundary candidate artifacts.

```bash
python analysis/nucleus/extract_nucleus_candidates.py \
    --input scale_profile.npz \
    --metadata-input scale_profile_metadata.json \
    --boundary-input boundary_candidates.npz \
    --boundary-metadata-input boundary_candidates_metadata.json \
    --output nucleus_candidates.npz
```

The default output set is:

```text
nucleus_candidates.npz
nucleus_candidates_metadata.json
```

An explicit metadata output path and candidate-discovery settings may be
provided:

```bash
python analysis/nucleus/extract_nucleus_candidates.py \
    --input scale_profile.npz \
    --metadata-input scale_profile_metadata.json \
    --boundary-input boundary_candidates.npz \
    --boundary-metadata-input boundary_candidates_metadata.json \
    --output nucleus_candidates.npz \
    --metadata-output nucleus_metadata.json \
    --local-contrast-radius 2 \
    --threshold 1.0 \
    --minimum-distance 1 \
    --boundary-exclusion-distance 1
```

The six Nucleus evidence weights can also be overridden:

```bash
python analysis/nucleus/extract_nucleus_candidates.py \
    --input scale_profile.npz \
    --metadata-input scale_profile_metadata.json \
    --boundary-input boundary_candidates.npz \
    --boundary-metadata-input boundary_candidates_metadata.json \
    --output nucleus_candidates.npz \
    --frame-total-weight 1.0 \
    --frame-mean-weight 1.0 \
    --frame-max-weight 1.0 \
    --dominant-frequency-weight 1.0 \
    --frequency-centroid-weight 1.0 \
    --frequency-dispersion-weight 1.0
```

A Boundary exclusion distance of `0` disables Boundary-adjacent
candidate exclusion.

On success, each CLI validates its input artifacts, performs the
requested extraction, validates the new arrays and metadata, and writes
compressed NPZ and strict JSON outputs. Invalid paths, incompatible
metadata, malformed arrays, and invalid configuration values produce a
nonzero exit status.

## JSUT Batch Processing

The complete MRPA-II pipeline can be applied to JSUT utterances with:

```bash
scripts/process_jsut.sh
```

The script connects the implemented processing stages:

```text
JSUT WAV
    ↓
observed F0
    ↓
interpolated continuous F0
    ↓
Continuous Wavelet Transform
    ↓
ScaleProfile
    ↓
Boundary candidates
    ↓
Nucleus candidates
```

### Expected JSUT layout

By default, the script expects JSUT v1.1 under:

```text
~/projects/mrpa/data/jsut/raw/jsut_ver1.1
```

For example:

```text
~/projects/mrpa/data/jsut/raw/jsut_ver1.1/
├── basic5000/
│   └── wav/
├── countersuffix26/
├── loanword128/
├── onomatopee300/
├── precedent130/
├── repeat500/
├── travel1000/
├── utparaphrase512/
└── voiceactress100/
```

The default MRPA-II output root is:

```text
~/projects/mrpa/data/jsut/results/mrpa-II
```

### Process one utterance

Use `LIMIT=1` for an initial end-to-end check:

```bash
SUBSET=basic5000 \
LIMIT=1 \
FORCE=1 \
scripts/process_jsut.sh
```

A successful run reports:

```text
processed=1
failed=0
output_root=/home/hajimewada/projects/mrpa/data/jsut/results/mrpa-II
```

### Process ten utterances

Use the following command for a ten-utterance batch test:

```bash
SUBSET=basic5000 \
LIMIT=10 \
FORCE=1 \
scripts/process_jsut.sh
```

The validated ten-utterance run completed successfully:

```text
processed=10
failed=0
```

All ten utterances produced:

```text
complete markers       : 10
CWT archives           : 10
ScaleProfile archives  : 10
Boundary archives      : 10
Nucleus archives       : 10
complete pipeline logs : 10
```

### Resume an interrupted batch

Each successfully completed utterance receives a `.complete` marker.

Use `FORCE=0` to skip utterances that already have this marker:

```bash
SUBSET=basic5000 \
LIMIT=100 \
FORCE=0 \
scripts/process_jsut.sh
```

Use `FORCE=1` to remove the previous completion state and reprocess the selected utterances:

```bash
SUBSET=basic5000 \
LIMIT=10 \
FORCE=1 \
scripts/process_jsut.sh
```

`LIMIT=0` processes all WAV files in the selected subset.

### Environment variables

The batch script accepts the following environment variables:

```text
JSUT_DATA_ROOT
JSUT_CORPUS_ROOT
OUTPUT_ROOT
SUBSET
LIMIT
FORCE
PYTHON
```

Default values:

```text
JSUT_DATA_ROOT
  ~/projects/mrpa/data/jsut

JSUT_CORPUS_ROOT
  $JSUT_DATA_ROOT/raw/jsut_ver1.1

OUTPUT_ROOT
  $JSUT_DATA_ROOT/results/mrpa-II

SUBSET
  basic5000

LIMIT
  0

FORCE
  0

PYTHON
  <repository-root>/.venv/bin/python
```

### Per-utterance output layout

Each utterance receives an isolated output directory:

```text
results/mrpa-II/
└── basic5000/
    └── BASIC5000_0001/
        ├── .complete
        ├── f0/
        │   ├── BASIC5000_0001_f0.npy
        │   ├── BASIC5000_0001_f0_time.npy
        │   ├── BASIC5000_0001_f0_metadata.json
        │   ├── BASIC5000_0001_f0_interpolated.npy
        │   ├── BASIC5000_0001_voicing.npy
        │   ├── BASIC5000_0001_interpolation_mask.npy
        │   └── BASIC5000_0001_interpolation_metadata.json
        ├── cwt/
        │   ├── BASIC5000_0001_cwt.npz
        │   └── BASIC5000_0001_cwt_metadata.json
        ├── scale_profile/
        │   ├── BASIC5000_0001_scale_profile.npz
        │   └── BASIC5000_0001_scale_profile_metadata.json
        ├── boundary/
        │   ├── BASIC5000_0001_boundary_candidates.npz
        │   └── BASIC5000_0001_boundary_candidates_metadata.json
        ├── nucleus/
        │   ├── BASIC5000_0001_nucleus_candidates.npz
        │   └── BASIC5000_0001_nucleus_candidates_metadata.json
        └── logs/
            └── pipeline.log
```

The `.complete` marker is created only after all expected artifacts have
been generated successfully.

### Inspect a pipeline log

For a specific utterance:

```bash
cat \
  ~/projects/mrpa/data/jsut/results/mrpa-II/basic5000/BASIC5000_0001/logs/pipeline.log
```

A successful log ends with:

```text
pipeline_status=complete
```

### Verify batch artifacts

```bash
RESULT_ROOT="$HOME/projects/mrpa/data/jsut/results/mrpa-II/basic5000"

printf 'complete=%s\n' \
  "$(find "$RESULT_ROOT" -name '.complete' -type f | wc -l)"

printf 'cwt_npz=%s\n' \
  "$(find "$RESULT_ROOT" -path '*/cwt/*_cwt.npz' -type f | wc -l)"

printf 'scale_profile_npz=%s\n' \
  "$(find "$RESULT_ROOT" -path '*/scale_profile/*_scale_profile.npz' -type f | wc -l)"

printf 'boundary_npz=%s\n' \
  "$(find "$RESULT_ROOT" -path '*/boundary/*_boundary_candidates.npz' -type f | wc -l)"

printf 'nucleus_npz=%s\n' \
  "$(find "$RESULT_ROOT" -path '*/nucleus/*_nucleus_candidates.npz' -type f | wc -l)"

printf 'complete_logs=%s\n' \
  "$(grep -l \
      'pipeline_status=complete' \
      "$RESULT_ROOT"/*/logs/pipeline.log \
      | wc -l)"
```

For the validated ten-utterance batch, every count is `10`.



## Testing

Run an individual pipeline test module:

```bash
python -m pytest tests/test_extract_cwt.py -q
python -m pytest tests/test_extract_scale_profile.py -q
python -m pytest tests/test_extract_boundary_candidates.py -q
python -m pytest tests/test_extract_nucleus_candidates.py -q
```

Run the complete test suite:

```bash
python -m pytest -q
```

Check staged or unstaged whitespace errors:

```bash
git diff --check
git diff --cached --check
```

Current validated baseline:

```text
tests/test_extract_nucleus_candidates.py : 382 passed
full test suite                           : 1,116 passed
Nucleus test skips                        : 0
full-suite failures                       : 0
git diff --check                          : no output
```

One known warning remains in `pyworld` 0.3.5 because its package
initialization imports the deprecated `pkg_resources` API.

## Research Direction

The validated implementation now covers:

- Continuous F0 preparation;
- Continuous Wavelet Transform (CWT) extraction;
- ScaleProfile construction;
- Boundary candidate discovery;
- Nucleus candidate discovery;
- Boundary Region construction;
- multi-scale Boundary evidence preparation;
- versioned metadata and compressed persistence;
- command-line orchestration and acceptance testing.

The current implementation establishes the acoustic foundation required
for variable-length prosodic structure discovery.

The next stages of MRPA-II focus on transforming Boundary Regions into
larger prosodic representations while preserving temporal support,
multi-scale evidence, and deterministic processing.

Future research and implementation stages include:

- region-level cross-scale evidence aggregation;
- Boundary Region confidence estimation;
- Initial Prosodic Unit construction;
- assignment of primary and secondary Nucleus roles within Prosodic
  Units;
- Prosodic Unit validation and diagnostics;
- recursive containment structures;
- overlapping and cross-scale relationships;
- prosodic topology construction;
- topological consistency validation;
- corpus-scale evaluation and visualization;
- cross-linguistic comparison;
- language-specific interpretation layers.

The intended long-term analysis path is:

```text
continuous F0
    ↓
CWT representation
    ↓
ScaleProfile features
    ↓
Boundary candidates
    ↓
Boundary Regions
    ↓
Prosodic Units
    ↓
Nucleus assignment
    ↓
Hierarchical organization
    ↓
Prosodic topology
    ↓
Language-specific interpretation
```

MRPA-II deliberately separates acoustic discovery from linguistic
interpretation.

Boundary Regions, Prosodic Units, and later Topological Structures are
intended to remain language-independent intermediate representations.
Language-specific concepts such as morae, syllables, words, accent
phrases, intonation phrases, or syntactic categories are introduced only
after the acoustic-prosodic organization has been discovered.

The central methodological constraint remains unchanged:

> Discover acoustic and prosodic topology first.
> Introduce language-specific linguistic interpretation afterward.
```