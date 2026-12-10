"""Centralized configuration for Belljar.

Replaces hardcoded values scattered across demons.py, find_neurons.py, map.py, etc.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ALLEN_CCFV3_2022_ATLAS = "allen_ccfv3_2022_10um"
"""Name of the atlas Belljar keeps as files of its own; every other name is BrainGlobe's."""

DEFAULT_REFERENCE = "default"
ALLEN_CCFV3_2022_REFERENCES = ("averaged_nissl", "single_brain_nissl")
"""Reference images of the atlas Belljar keeps as files; the first is its default."""
PAINTED_REFERENCE = "painted"
"""Reference image painted from the labels of the atlas in use; any atlas has it."""

DEMBA_ATLAS_PREFIX = "demba_allen_seg_dev_mouse_"
"""Start of the BrainGlobe names of the DeMBA developmental mouse atlases.

They carry Allen CCFv3 structure ids and no Nissl image, so their default
reference is the painted one.
"""

AgeRange = Literal["adult", "p28_55", "p18_27", "p11_17", "p7_10", "p4_6"]
"""How old the animals of a project are.

``"adult"``, or a range of days after birth with both ends included:
``"p4_6"`` is postnatal day 4 to 6.
"""
ADULT: AgeRange = "adult"


class AgeRangeAtlas(NamedTuple):
    """The atlas the sections of one age range are aligned to.

    Attributes:
        ages: The postnatal days the range covers, in words.
        atlas_name: Name of the atlas.
    """

    ages: str
    atlas_name: str


AGE_RANGE_ATLASES: dict[AgeRange, AgeRangeAtlas] = {
    "adult": AgeRangeAtlas("P56 and older", ALLEN_CCFV3_2022_ATLAS),
    "p28_55": AgeRangeAtlas("P28 to P55", f"{DEMBA_ATLAS_PREFIX}p28_20um"),
    "p18_27": AgeRangeAtlas("P18 to P27", f"{DEMBA_ATLAS_PREFIX}p21_20um"),
    "p11_17": AgeRangeAtlas("P11 to P17", f"{DEMBA_ATLAS_PREFIX}p14_20um"),
    "p7_10": AgeRangeAtlas("P7 to P10", f"{DEMBA_ATLAS_PREFIX}p8_20um"),
    "p4_6": AgeRangeAtlas("P4 to P6", f"{DEMBA_ATLAS_PREFIX}p4_20um"),
}
"""The atlas of every age range; all but the adult one are served by BrainGlobe."""

_POLISH_SAMPLING_SHARE = 0.3
_EXACT_FINEST_SAMPLING_SHARE = 0.1
_DEFAULT_ITK_THREADS = 4
_DEFAULT_TORCH_THREADS = 4


class StrictModel(BaseModel):
    """Configuration base; a misspelled or removed key is an error, not ignored."""

    model_config = ConfigDict(extra="forbid")


def _strictly_increasing(name: str, grids: tuple[int, ...]) -> tuple[int, ...]:
    if any(finer <= coarser for coarser, finer in zip(grids, grids[1:], strict=False)):
        raise ValueError(f"{name} must be strictly increasing, got {grids}")
    return grids


class RegistrationConfig(StrictModel):
    """Configuration for atlas-to-tissue registration."""

    processing_resolution: int = Field(
        default=512,
        description="Internal processing resolution (pixels). Previous default was 360.",
    )
    rigid_iterations: int = Field(default=200, description="Max iterations for rigid registration")
    rigid_step_length: float = Field(
        default=2.0, description="Initial optimizer step (physical units) for rigid registration"
    )
    affine_iterations: int = Field(
        default=100, description="Max iterations for affine registration"
    )
    affine_step_length: float = Field(
        default=1.0, description="Initial optimizer step (physical units) for affine registration"
    )
    bspline_iterations: int = Field(
        default=200, description="Max iterations for B-spline registration"
    )
    bspline_learning_rate: float = 0.0001
    bspline_grid_size: int = Field(
        default=10,
        description="B-spline control point grid size per dimension. Previous default was 5.",
    )
    histogram_levels: int = 1024
    histogram_match_points: int = 10
    layer_intensity_adjustments: dict[str, int] = Field(
        default={"layer 4": 15, "layer 5": -7},
        description="Per-layer intensity adjustments applied before registration.",
    )


class ItkExecution(NamedTuple):
    """How the ITK fits of a dense registration are run.

    Attributes:
        threads: Number of threads each fit runs on.
        polish_sampling: Share of the pixels the polish estimates its measure
            from at each resolution level, coarsest first.
    """

    threads: int
    polish_sampling: tuple[float, ...]


class DenseRegistrationConfig(StrictModel):
    """Configuration for the dense registration.

    The registration runs an outline affine, a displacement field fitted on
    image features, and a mutual-information B-spline polish, then resamples
    the atlas labels once through the result.
    """

    feature_long_side: int = Field(
        default=1260,
        ge=14,
        description="Pixels the long side of an image is scaled to before features are taken.",
    )
    feature_components: int = Field(
        default=24, ge=1, description="Principal components the features are reduced to."
    )
    control_grids: tuple[Annotated[int, Field(ge=2)], ...] = Field(
        default=(5, 9, 17),
        min_length=1,
        description=(
            "Control points per side of each grid of the feature field, coarsest first; "
            "every grid finer than the one before."
        ),
    )
    bending_weight: float = Field(
        default=0.2, ge=0.0, description="Weight of the stiffness penalty on the feature field."
    )
    outline_weight: float = Field(
        default=4.0,
        ge=0.0,
        description="Weight of the term holding the atlas outline on the section outline.",
    )
    field_iterations: int = Field(
        default=150, ge=1, description="Optimiser steps per control grid of the feature field."
    )
    field_learning_rate: float = Field(
        default=0.01, gt=0.0, description="Adam step size of the feature field."
    )
    feature_field: bool = Field(
        default=True, description="Fit the feature field; without it the affine goes to the polish."
    )
    polish: bool = Field(default=True, description="Fit the mutual-information B-spline polish.")
    polish_mesh: int = Field(
        default=4,
        ge=1,
        le=32,
        description="Cells per side of the polish's coarsest control mesh.",
    )
    polish_levels: int = Field(
        default=2,
        ge=1,
        le=5,
        description=(
            "Resolution levels of the polish; each level doubles the mesh and halves the "
            "pixel size."
        ),
    )
    polish_iterations: int = Field(
        default=40, ge=1, description="Most optimiser steps per level of the polish."
    )
    label_vote_sigma: float = Field(
        default=1.5,
        ge=0.0,
        description="Width in pixels of the vote that smooths the resampled labels (0 = off).",
    )
    exact: bool = Field(
        default=False,
        description=(
            "Run the ITK fits on one thread, so that repeated runs give identical labels; "
            "with more threads ITK sums its measures in an order that is not fixed. Identical "
            "output holds on one machine with one build of the libraries, and the thread count "
            "of torch is the caller's to fix."
        ),
    )
    itk_threads: int = Field(
        default=_DEFAULT_ITK_THREADS,
        ge=1,
        description="Threads for the ITK fits when 'exact' is off; leave it alone when on.",
    )
    folding_check: float = Field(
        default=0.005,
        ge=0.0,
        le=1.0,
        description=(
            "Largest share of the section mask at which the transform may fold unremarked; "
            "above it the result is kept and the section is marked for checking. No larger "
            "than 'folding_limit'."
        ),
    )
    folding_limit: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description=(
            "Largest share of the section mask at which the transform may fold; above it the "
            "result falls back to the outline affine."
        ),
    )

    @field_validator("control_grids")
    @classmethod
    def _each_grid_is_finer(cls, grids: tuple[int, ...]) -> tuple[int, ...]:
        return _strictly_increasing("control_grids", grids)

    @model_validator(mode="after")
    def _check_share_is_within_the_limit(self) -> DenseRegistrationConfig:
        if self.folding_check > self.folding_limit:
            raise ValueError(
                f"folding_check is {self.folding_check}, above the folding_limit of "
                f"{self.folding_limit}; a transform that folds on more than the limit is dropped, "
                "so the check share cannot exceed it"
            )
        return self

    @model_validator(mode="after")
    def _exact_runs_on_one_thread(self) -> DenseRegistrationConfig:
        # A saved config carries the default thread count beside 'exact', so the default
        # cannot be told from a deliberate choice and is let through with 1.
        if self.exact and self.itk_threads not in (1, _DEFAULT_ITK_THREADS):
            raise ValueError(
                f"exact mode runs on one thread, but itk_threads is {self.itk_threads}; "
                "leave itk_threads at its default or turn exact off"
            )
        return self

    def itk_execution(self) -> ItkExecution:
        """Thread count and polish sampling that follow from ``exact``.

        Exact runs sample fewer pixels at the polish's finest level, where a
        single thread costs the most time.
        """
        coarser_levels = (_POLISH_SAMPLING_SHARE,) * (self.polish_levels - 1)
        if self.exact:
            return ItkExecution(1, (*coarser_levels, _EXACT_FINEST_SAMPLING_SHARE))
        return ItkExecution(self.itk_threads, (*coarser_levels, _POLISH_SAMPLING_SHARE))


class AtlasCutConfig(StrictModel):
    """Configuration for the atlas cut.

    A section with tears and missing pieces is registered to an atlas slice
    that has none, and the atlas tissue with nowhere to go is spread over the
    empty slide. The cut erases the atlas along the tear, so that the atlas
    slice can come apart where the section did.
    """

    enabled: bool = Field(
        default=True,
        description=(
            "Search a damaged section for the cut. A cut handed in by the caller is used "
            "whether this is on or off."
        ),
    )
    min_damage: float = Field(
        default=0.02,
        ge=0.0,
        le=1.0,
        description=(
            "Smallest share of the tissue area that atlas tissue must cover on empty slide, "
            "ventricles aside, for a section to count as damaged."
        ),
    )
    fit_margin: float = Field(
        default=0.005,
        ge=0.0,
        le=1.0,
        description=(
            "How far the fit of the registration chosen among those to the cut atlas may fall "
            "below the fit of the registration to the whole atlas and still replace it."
        ),
    )
    polish_both_candidates: bool = Field(
        default=False,
        description=(
            "Polish both registrations to the cut atlas and choose between them as polished. "
            "When off, the choice is made on the registrations without their polish, the first "
            "pass among them, and only the registration chosen is polished, which saves the "
            "polish of the other one. When the registration chosen folds beyond the folding "
            "limit once polished, it is kept with its labels carried by its affine, and the "
            "other one is not considered again. With the polish of the dense registration off "
            "this setting changes nothing."
        ),
    )


class RefinementConfig(StrictModel):
    """Configuration for the refinement of a registration.

    A registration places the large structures of a section and leaves small
    ones a little off. The refinement corrects the map of the registration in
    two steps: a residual displacement fitted tile by tile on magnified
    features, everywhere but over the cortex, and a shift along cortical
    depth fitted on brightness, inside the cortex only.
    """

    enabled: bool = Field(default=True, description="Refine the registration chosen for a section.")
    tile_side_share: float = Field(
        default=0.34,
        gt=0.0,
        le=1.0,
        description="Side of a tile as a share of the long side of the section image.",
    )
    tile_overlap: float = Field(
        default=0.5,
        ge=0.0,
        le=0.9,
        description=(
            "Share of its side by which a tile overlaps the next one. No more than 0.9: the "
            "number of tiles, each fitted on its own, grows with the square of how closely "
            "they are packed."
        ),
    )
    tile_min_tissue_share: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Smallest share of a tile that must be tissue for the tile to be fitted.",
    )
    tile_long_side: int = Field(
        default=840,
        ge=14,
        description="Pixels the long side of a tile is magnified to before features are taken.",
    )
    tile_feature_components: int = Field(
        default=24, ge=1, description="Principal components the features of a tile are reduced to."
    )
    tile_control_grids: tuple[Annotated[int, Field(ge=2)], ...] = Field(
        default=(5, 9),
        min_length=1,
        description=(
            "Control points per side of each grid of a tile's displacement, coarsest first; "
            "every grid finer than the one before."
        ),
    )
    tile_iterations: int = Field(
        default=100, ge=1, description="Optimiser steps per control grid of a tile."
    )
    tile_learning_rate: float = Field(
        default=0.01, gt=0.0, description="Adam step size of a tile's displacement."
    )
    tile_bending_weight: float = Field(
        default=0.2, ge=0.0, description="Weight of the stiffness penalty on a tile's displacement."
    )
    tile_outline_weight: float = Field(
        default=4.0,
        ge=0.0,
        description="Weight of the term holding the atlas outline on the tissue outline in a tile.",
    )
    tile_smoothing_sigma: float = Field(
        default=8.0,
        ge=0.0,
        description="Width in pixels of the blur over the blended tile displacement (0 = off).",
    )
    cortex_growth_px: int = Field(
        default=25,
        ge=1,
        description=(
            "Diameter in pixels of the ellipse the cortex is grown by before the tile "
            "displacement is faded out over it."
        ),
    )
    cortex_fade_sigma: float = Field(
        default=6.0,
        gt=0.0,
        description="Width in pixels of the fade of the tile displacement at the grown cortex.",
    )
    laminar_working_side: int = Field(
        default=512,
        ge=16,
        description=(
            "Pixels the long side of the section is reduced to for the laminar fit; a smaller "
            "section is fitted as it is."
        ),
    )
    laminar_depth_knots: int = Field(
        default=10,
        ge=2,
        description=(
            "Depth knots of the laminar shift, one every 1/knots of the cortical depth; the "
            "shift is fitted at the knots inside the cortex and is zero at its two ends."
        ),
    )
    laminar_grid: int = Field(
        default=13,
        ge=2,
        description="Control points per side of the field that carries each depth knot's shift.",
    )
    laminar_iterations: int = Field(
        default=100, ge=1, description="Optimiser steps of the laminar fit."
    )
    laminar_learning_rate: float = Field(
        default=0.05, gt=0.0, description="Adam step size of the laminar fit."
    )
    laminar_max_shift: float = Field(
        default=0.15,
        gt=0.0,
        le=1.0,
        description="Largest shift of a depth knot, as a share of the cortical depth.",
    )
    laminar_window_share: float = Field(
        default=0.5,
        gt=0.0,
        description=(
            "Side of the window brightness is correlated over, as a share of the median "
            "cortical thickness."
        ),
    )
    laminar_along_cortex_weight: float = Field(
        default=3.0,
        ge=0.0,
        description="Weight of the penalty on the laminar shift changing along the cortex.",
    )
    laminar_along_depth_weight: float = Field(
        default=1.0,
        ge=0.0,
        description="Weight of the penalty on the laminar shift bending along cortical depth.",
    )
    laminar_inversion_weight: float = Field(
        default=100.0,
        ge=0.0,
        description="Weight of the penalty on a layer thinning towards inversion.",
    )

    @field_validator("tile_control_grids")
    @classmethod
    def _each_grid_is_finer(cls, grids: tuple[int, ...]) -> tuple[int, ...]:
        return _strictly_increasing("tile_control_grids", grids)


class AlignConfig(StrictModel):
    """Configuration for how the align step runs.

    What the registration computes is set in ``dense_registration``,
    ``atlas_cut`` and ``refinement``.
    """

    fetch_weights: bool = Field(
        default=True,
        description=(
            "Download the weight files of the registration when they are missing. When off, "
            "or when a download fails, the weights are unavailable, and 'classical_fallback' "
            "decides what the step does. When off, a BrainGlobe atlas that is not on this "
            "machine is not downloaded either, and the step fails."
        ),
    )
    classical_fallback: bool = Field(
        default=True,
        description=(
            "Register the sections by the classical registration, which needs no weights, "
            "when the weight files of the registration are unavailable. When off, the step "
            "fails with the reason they are."
        ),
    )
    torch_threads: int = Field(
        default=_DEFAULT_TORCH_THREADS,
        ge=1,
        description=(
            "Threads torch computes on while the step runs. torch splits a sum among its "
            "threads, so their number decides the last bits of a fit and with them where "
            "label boundaries fall; a fixed number makes a run repeatable on one machine."
        ),
    )


class DetectionConfig(StrictModel):
    """Configuration for cell/neuron detection."""

    confidence_threshold: float = Field(
        default=0.85, ge=0.0, le=1.0, description="Minimum detection confidence"
    )
    area_threshold: float = Field(
        default=200.0, description="Minimum bounding box area in pixels"
    )
    eccentricity_threshold: float = Field(
        default=0.95, ge=0.0, le=1.0, description="Maximum eccentricity for shape filtering"
    )
    tile_size: int = Field(default=640, description="Tile size for SAHI sliced prediction")
    overlap_ratio: float = Field(
        default=0.1, ge=0.0, le=0.5, description="Overlap ratio between adjacent tiles"
    )
    model_name: str = Field(
        default="chaosdruid.pt",
        description=(
            "Detection model filename. The desktop app installs chaosdruid.pt for cell "
            "bodies and ankou.pt for nuclei."
        ),
    )


class AtlasConfig(StrictModel):
    """Configuration for brain atlas."""

    atlas_name: str = Field(
        default=ALLEN_CCFV3_2022_ATLAS,
        description=(
            f"'{ALLEN_CCFV3_2022_ATLAS}' for the adult mouse atlas Belljar keeps as files of "
            "its own, with the 2022 Allen CCFv3 annotation, or a BrainGlobe atlas identifier "
            "(e.g. 'allen_mouse_10um', which has the 2017 annotation, or 'waxholm_rat_39um'). "
            "Left at its default when 'age_range' selects the atlas."
        ),
    )
    age_range: AgeRange = Field(
        default=ADULT,
        description=(
            "Age of the animal, which selects the atlas: "
            + "; ".join(
                f"'{age_range}' ({atlas.ages}) {atlas.atlas_name}"
                for age_range, atlas in AGE_RANGE_ATLASES.items()
            )
            + f". With '{ADULT}' the atlas is the one 'atlas_name' names."
        ),
    )
    reference_name: str = Field(
        default=DEFAULT_REFERENCE,
        description=(
            f"Reference image. '{DEFAULT_REFERENCE}' is the atlas's own: for "
            f"'{ALLEN_CCFV3_2022_ATLAS}' the averaged Nissl, for a DeMBA atlas "
            f"'{PAINTED_REFERENCE}', for any other BrainGlobe atlas its primary reference. "
            f"'{PAINTED_REFERENCE}' is painted from the labels and goes with any atlas. "
            f"'{ALLEN_CCFV3_2022_ATLAS}' also takes "
            + " or ".join(f"'{name}'" for name in ALLEN_CCFV3_2022_REFERENCES)
            + "; a BrainGlobe atlas takes an additional reference registered with it, like "
            "'nissl'."
        ),
    )
    cerebrum_parent_ids: list[str] = Field(
        default=["567", "971", "940", "443", "1099", "579", "484682520", "484682512"],
        description="Structure IDs whose descendants define the cerebrum.",
    )
    use_legacy: bool = False

    @property
    def selected_atlas_name(self) -> str:
        """Name of the atlas in use: that of the age range, or ``atlas_name`` for an adult."""
        if self.age_range == ADULT:
            return self.atlas_name
        return AGE_RANGE_ATLASES[self.age_range].atlas_name

    @property
    def selected_reference_name(self) -> str:
        """Name of the reference image in use, with the default of Belljar's choosing resolved.

        The default of a BrainGlobe atlas other than a DeMBA one stays
        ``DEFAULT_REFERENCE``, which BrainGlobe resolves to its primary
        reference.
        """
        if self.reference_name != DEFAULT_REFERENCE:
            return self.reference_name
        atlas_name = self.selected_atlas_name
        if atlas_name == ALLEN_CCFV3_2022_ATLAS:
            return ALLEN_CCFV3_2022_REFERENCES[0]
        if atlas_name.startswith(DEMBA_ATLAS_PREFIX):
            return PAINTED_REFERENCE
        return DEFAULT_REFERENCE

    @model_validator(mode="after")
    def _age_range_alone_names_its_atlas(self) -> AtlasConfig:
        if self.age_range != ADULT and self.atlas_name != ALLEN_CCFV3_2022_ATLAS:
            raise ValueError(
                f"age_range is {self.age_range!r}, which selects the atlas "
                f"{AGE_RANGE_ATLASES[self.age_range].atlas_name}, and atlas_name is "
                f"{self.atlas_name!r}. Set one of the two: leave atlas_name at "
                f"{ALLEN_CCFV3_2022_ATLAS} to use the atlas of the age range, or set age_range "
                f"to {ADULT} to use the atlas atlas_name names."
            )
        return self

    @model_validator(mode="after")
    def _reference_belongs_to_the_atlas(self) -> AtlasConfig:
        own = ALLEN_CCFV3_2022_REFERENCES
        atlas_name = self.selected_atlas_name
        if self.reference_name == PAINTED_REFERENCE:
            return self
        if atlas_name == ALLEN_CCFV3_2022_ATLAS:
            if self.reference_name not in (DEFAULT_REFERENCE, *own):
                raise ValueError(
                    f"reference_name is {self.reference_name!r}, which the atlas "
                    f"{ALLEN_CCFV3_2022_ATLAS} does not have. Its references are "
                    f"{', '.join((DEFAULT_REFERENCE, *own, PAINTED_REFERENCE))}. A reference of "
                    "a BrainGlobe atlas needs atlas_name set to that atlas as well, for example "
                    "allen_mouse_10um."
                )
        elif self.reference_name in own:
            raise ValueError(
                f"reference_name is {self.reference_name!r}, which only the atlas "
                f"{ALLEN_CCFV3_2022_ATLAS} has, and the atlas in use is {atlas_name!r}, a "
                f"BrainGlobe atlas. Use {ALLEN_CCFV3_2022_ATLAS} as well, or set "
                f"reference_name to {DEFAULT_REFERENCE}, to {PAINTED_REFERENCE} or to a "
                f"reference BrainGlobe has for {atlas_name}."
            )
        return self


class DataGenerationConfig(StrictModel):
    """Configuration for training data generation."""

    num_samples: int = Field(default=100_000, description="Number of training samples to generate")
    z_range: tuple[int, int] = Field(
        default=(50, 1270), description="Valid z-position range (margin from volume edges)"
    )
    x_angle_range: tuple[float, float] = Field(
        default=(-15.0, 15.0), description="X tilt angle range in degrees"
    )
    y_angle_range: tuple[float, float] = Field(
        default=(-15.0, 15.0), description="Y tilt angle range in degrees"
    )
    z_angle_range: tuple[float, float] = Field(
        default=(-5.0, 5.0), description="In-plane rotation range in degrees"
    )
    hemisphere_prob: float = Field(default=0.5, description="Probability of hemisphere masking")
    augmentation_rotation_range: tuple[float, float] = Field(
        default=(-15.0, 15.0), description="In-plane rotation augmentation range in degrees"
    )
    augmentation_shear_range: tuple[float, float] = Field(
        default=(-0.15, 0.15), description="Shear augmentation range"
    )
    augmentation_scale_range: tuple[float, float] = Field(
        default=(0.85, 1.15), description="Scale augmentation range"
    )
    elastic_deform_prob: float = Field(
        default=0.2, description="Probability of elastic deformation"
    )
    clahe_clip_limit: float = Field(default=2.0, description="CLAHE clip limit for normalization")
    stain_weights: dict[str, float] = Field(
        default={"nissl": 0.30, "dapi": 0.20, "ache": 0.15, "he": 0.15, "fluorescence": 0.20},
        description="Relative weights for stain mode selection during domain randomization.",
    )
    num_workers: int | None = Field(default=None, description="Parallel workers (None = cpu_count)")
    reference_names: list[str] = Field(
        default=["default", "nissl"],
        description="List of atlas reference volumes for multi-modal training.",
    )


class TrainingConfig(StrictModel):
    """Configuration for model training."""

    batch_size: int = Field(default=128, description="Training batch size")
    num_epochs: int = Field(default=50, description="Maximum training epochs")
    learning_rate: float = Field(default=1e-3, description="Initial learning rate for AdamW")
    weight_decay: float = Field(default=1e-4, description="AdamW weight decay")
    warmup_epochs: int = Field(default=5, description="Linear warmup epochs before cosine decay")
    min_lr: float = Field(default=1e-6, description="Minimum LR for cosine annealing")
    val_fraction: float = Field(
        default=0.05, ge=0.0, lt=1.0, description="Fraction of data for validation"
    )
    num_workers: int = Field(default=4, description="DataLoader workers")
    mixed_precision: bool = Field(default=True, description="Use AMP for GPU efficiency")
    checkpoint_every: int = Field(default=5, description="Save checkpoint every N epochs")
    early_stopping_patience: int = Field(
        default=10, description="Stop if val loss plateaus for N epochs"
    )
    loss_type: str = Field(
        default="mse",
        description=(
            "Loss function type: 'mse' (weighted MSE), 'cosine' (MSE + cosine "
            "similarity), 'geodesic' (origin MSE + SO(3) geodesic distance)"
        ),
    )
    use_learned_loss_weights: bool = Field(
        default=True,
        description=(
            "Use Kendall '18 learned multi-task uncertainty weights instead of fixed weights"
        ),
    )
    direction_cosine_weight: float = Field(
        default=0.5,
        ge=0.0,
        description="Weight for cosine similarity loss on direction vectors (0 = disabled)",
    )
    gcs_checkpoint_bucket: str | None = Field(
        default=None, description="GCS bucket URI for checkpoint upload (e.g. gs://my-bucket/checkpoints)"
    )
    wandb_project: str = Field(
        default="belljar-estimator", description="Weights & Biases project name"
    )
    wandb_entity: str | None = Field(default=None, description="W&B entity/team (None = personal)")
    seed: int = Field(default=42, description="Training RNG seed")
    mixup_alpha: float = Field(
        default=0.2,
        description="MixUp augmentation parameter (0 = disabled, 0.2 = light, 0.4 = moderate).",
    )
    hard_negative_mining: bool = Field(
        default=False,
        description="Enable hard negative mining (oversample high-loss samples).",
    )
    hard_negative_top_fraction: float = Field(
        default=0.2,
        description="Fraction of hardest samples to upweight (3x) during hard negative mining.",
    )


class EstimationConfig(StrictModel):
    """Configuration for slice position estimation."""

    input_size: int = Field(default=256, description="Input image size for the estimator model")
    normalization_mean: float = 0.1253
    normalization_std: float = 0.0986
    mc_dropout_samples: int = Field(
        default=10, description="Number of MC dropout forward passes for uncertainty estimation"
    )
    preprocessing: str = Field(
        default="clahe",
        description="Preprocessing mode: 'clahe', 'sobel' (legacy), or 'none'",
    )
    orthogonalize_directions: bool = Field(
        default=True,
        description="Apply Gram-Schmidt orthogonalization to predicted direction vectors.",
    )
    backbone: str = Field(
        default="resnet50",
        description=(
            "Model backbone: 'resnet50' (25M params) or 'dinov2' (frozen ViT-B, "
            "~650K trainable)."
        ),
    )
    data_generation: DataGenerationConfig = Field(default_factory=DataGenerationConfig)


class BelljarConfig(StrictModel):
    """Top-level application configuration."""

    registration: RegistrationConfig = Field(default_factory=RegistrationConfig)
    dense_registration: DenseRegistrationConfig = Field(default_factory=DenseRegistrationConfig)
    atlas_cut: AtlasCutConfig = Field(default_factory=AtlasCutConfig)
    refinement: RefinementConfig = Field(default_factory=RefinementConfig)
    align: AlignConfig = Field(default_factory=AlignConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    atlas: AtlasConfig = Field(default_factory=AtlasConfig)
    estimation: EstimationConfig = Field(default_factory=EstimationConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    home_dir: Path = Field(
        default_factory=lambda: Path.home() / ".belljar",
        description="Belljar home directory for models, atlases, and logs.",
    )

    @property
    def models_dir(self) -> Path:
        return self.home_dir / "models"

    @property
    def atlas_files_dir(self) -> Path:
        """Where the atlas files are kept: the folder the desktop app keeps them in."""
        return self.home_dir / "nrrd"

    @property
    def atlas_cache_dir(self) -> Path:
        """Where the decoded atlas volumes are kept.

        Outside ``atlas_files_dir``, which the desktop app deletes and creates
        again when it updates.
        """
        return self.home_dir / "atlas_cache"

    @property
    def log_path(self) -> Path:
        return self.home_dir / "belljar.log"

    def with_age_range(self, age_range: str) -> BelljarConfig:
        """Return these settings with the atlas of another age range.

        Raises:
            pydantic.ValidationError: If there is no such age range, or the
                settings name an atlas of their own beside it.
        """
        settings = self.model_dump()
        settings["atlas"]["age_range"] = age_range
        return BelljarConfig.model_validate(settings)

    def save(self, path: Path) -> None:
        """Save configuration to a JSON file."""
        path.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path) -> BelljarConfig:
        """Load configuration from a JSON file."""
        return cls.model_validate_json(path.read_text())
