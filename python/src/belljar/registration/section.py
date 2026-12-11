"""Align one section to its atlas slice, from the slide image to the labels.

    isolate     The section is found on the slide and told apart into tissue
                and gaps.
    first pass  The section outline is registered to the whole atlas slice.
    damage      Atlas tissue that the first pass laid on empty slide is
                measured as a share of the tissue. A section below the limit
                is intact and keeps the first pass.
    cut         On a damaged section the torn pixels are carried into the
                atlas slice through the first pass without its polish, and
                the atlas is erased along them. A cut that would erase every
                labelled atlas pixel is not made. A cut handed in by the
                caller takes the place of that search.
    candidates  The solid tissue is registered to the cut atlas twice: once
                from the affine of the first pass, once with the affine
                fitted again, because pieces that moved far apart need
                another pose and a section that did not move does not. Of
                the two, the one whose labels explain more of the tissue's
                brightness is taken, the one that kept the affine when they
                explain alike: how well the labelled area fits the tissue
                cannot tell them apart, because a wrong pose can cover the
                tissue as well as the right one. The one taken replaces the
                first pass unless it fits the tissue worse than the first
                pass by more than a margin. The two are compared without
                their polish, and against the first pass without its own;
                the polish is then fitted for the one taken alone. The
                settings of the cut can have both polished and compared as
                polished instead.
    labels      The labels of the chosen registration, refined if a refiner
                is given, come off the gaps. Ventricle labels stay: a
                ventricle is empty in the section and labelled in the atlas,
                and both are right. A registration that fell back to its
                affine is not refined: its fitted transform was dropped for
                folding, and the refinement corrects a fitted transform.
    final map   The atlas position of every section pixel, as the labels were
                looked up: the refiner's map when one ran, otherwise the
                chosen registration's. Its folding is measured inside the
                tissue.

The section image is 8-bit grayscale with bright tissue, as section isolation
and the dense registration take it.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
from typing import TYPE_CHECKING, Protocol

import numpy as np

from belljar.config import AtlasCutConfig, DenseRegistrationConfig
from belljar.io.strict_json import strict
from belljar.pipeline.progress import may_stop, stage
from belljar.registration.atlas_cut import (
    Candidate,
    CutLengths,
    apply_cut,
    clear_gaps,
    damage_share,
    locate_cut,
    pick_candidate,
    tissue_fit,
    torn_tissue,
)
from belljar.registration.dense import (
    finish_registration,
    prepare,
    prepare_section,
    register_dense,
)
from belljar.registration.labels import dense_map, map_folding_share
from belljar.registration.measures import variance_explained
from belljar.registration.section_mask import isolate_section

if TYPE_CHECKING:
    import SimpleITK as sitk
    from numpy.typing import NDArray

    from belljar.registration.dense import DenseResult
    from belljar.registration.features import FeatureExtractor
    from belljar.registration.section_mask import PointPromptPredictor, SectionMasks

    BoolImage = NDArray[np.bool_]
    GreyImage = NDArray[np.uint8]

__all__ = [
    "AlignmentReport",
    "CutOrigin",
    "LabelRefiner",
    "Refinement",
    "SectionAlignment",
    "align_section",
]

_LARGEST_LABEL = int(np.iinfo(np.uint32).max)


@dataclass(frozen=True, eq=False)
class Refinement:
    """What a refiner made of a registration.

    Attributes:
        labels: Labels on the section grid, none negative and none above the
            largest 32-bit label. They may lie on gaps: the alignment takes
            them off.
        positions: The refined dense map the labels were looked up through:
            atlas x and y of each section pixel, float32 of shape
            (height, width, 2), as
            :func:`belljar.registration.labels.dense_map` lays a map out.
    """

    labels: NDArray[np.integer]
    positions: NDArray[np.float32]


class LabelRefiner(Protocol):
    """Turns the registration chosen for a section into the section's final labels and map."""

    def __call__(
        self,
        tissue: GreyImage,
        atlas: GreyImage,
        atlas_labels: NDArray[np.uint32],
        transform: sitk.Transform,
        tissue_mask: BoolImage,
        label_vote_sigma: float,
    ) -> Refinement:
        """Refine a registration and carry the labels over.

        Args:
            tissue: 8-bit grayscale section image, bright where there is tissue.
            atlas: Atlas reference slice that ``transform`` maps into: the cut
                one when a registration to the cut atlas was chosen.
            atlas_labels: Atlas label slice matching ``atlas``.
            transform: Section point -> atlas point, as registered.
            tissue_mask: The section's solid tissue.
            label_vote_sigma: Width in pixels of the vote that smooths
                resampled labels.

        Returns:
            The labels with the refined map they were looked up through.
        """
        ...


class CutOrigin(str, Enum):
    """Where the cut of an alignment came from.

    Attributes:
        NONE: No cut was looked for.
        AUTOMATIC: The cut was searched for on a damaged section.
        SUPPLIED: The caller handed the cut in.
    """

    NONE = "none"
    AUTOMATIC = "automatic"
    SUPPLIED = "supplied"


@dataclass(frozen=True)
class AlignmentReport:
    """What an alignment measured and decided.

    Attributes:
        gap_share: Share of the section hull that is gap.
        outline_rebuilt: Whether the proposed outline was replaced by one
            drawn around the tissue.
        damage: Atlas tissue the first pass laid on empty slide, ventricles
            aside, as a share of the tissue area.
        cut_px: Atlas pixels of the cut; 0 when there is none.
        candidate: The registration the labels were taken from.
        cut_origin: Where the cut came from. With ``AUTOMATIC`` and no cut
            pixels, the search found nothing to cut, or a cut that would have
            left no labelled atlas pixel.
        polished_before_choice: When the registrations of a cut section were
            compared. True: they were compared after their polish, and
            ``fit_first``, ``fit_cut``, ``fit_cut_refit``, ``explained_cut``
            and ``explained_cut_refit`` are of polished registrations. False:
            they were compared before their polish, or the polish is off, and
            those five measures are of registrations without a polish. None:
            the atlas was not cut.
        fit_first: Fit of the first pass to the tissue, as the registrations
            to the cut atlas were compared with it.
        fit_cut: Fit of the registration to the cut atlas that kept the first
            pass's affine, as the choice was made on it; None when the atlas
            was not cut.
        fit_cut_refit: Fit of the registration to the cut atlas with the
            affine fitted again, as the choice was made on it; None when the
            atlas was not cut.
        explained_cut: Share of the tissue's brightness variance explained by
            the labels of the registration to the cut atlas that kept the
            first pass's affine, as the choice was made on them. The two
            registrations to the cut atlas are chosen between on this share.
            None when the atlas was not cut, or when the section has no
            tissue or tissue of one brightness, which leaves the choice to
            the fits.
        explained_cut_refit: The same share for the registration to the cut
            atlas with the affine fitted again.
        tissue_coverage: Share of the tissue that carries a label in the
            final labels.
        folding: Share of its section mask at which the transform of the
            chosen registration folded, before any fallback.
        check_folding: Whether ``folding`` or ``final_folding`` is above the
            ``folding_check`` of the settings, so that the section wants
            looking at. True whenever ``used_affine_fallback`` is.
        used_affine_fallback: Whether the chosen registration folded on more
            than the ``folding_limit`` of the settings and its labels came
            through the affine alone.
        refined: Whether the refiner ran. False without a refiner, and for a
            registration that fell back to its affine, which is not refined.
        final_folding: Share of the tissue at which the final map folds: the
            refined map when ``refined``, otherwise the map of the chosen
            registration as its labels came through it, the affine after a
            fallback.
    """

    gap_share: float
    outline_rebuilt: bool
    damage: float
    cut_px: int
    candidate: Candidate
    cut_origin: CutOrigin
    polished_before_choice: bool | None
    fit_first: float
    fit_cut: float | None
    fit_cut_refit: float | None
    explained_cut: float | None
    explained_cut_refit: float | None
    tissue_coverage: float
    folding: float
    check_folding: bool
    used_affine_fallback: bool
    refined: bool
    final_folding: float

    def to_dict(self) -> dict[str, float | int | bool | str | None]:
        """Return the fields as JSON-safe values keyed by field name."""
        return {field.name: strict(getattr(self, field.name)) for field in fields(self)}


@dataclass(frozen=True, eq=False)
class SectionAlignment:
    """Outcome of aligning one section.

    Attributes:
        labels: Atlas labels on the section grid, off the gaps.
        positions: The final dense map: atlas x and y of each section pixel
            (``[..., 0]`` and ``[..., 1]``), float32 of shape
            (height, width, 2). The refiner's map when one ran, otherwise
            that of the chosen registration. It points into the atlas slice
            of ``registration``, and it covers the whole image, gaps and
            slide included.
        masks: Where the section lies on its slide image.
        registration: The registration the labels were taken from, with its
            own labels as they were before refinement and with gaps covered.
        cut: Atlas pixels erased for the registrations to the cut atlas, on
            the atlas grid; None when the atlas was not cut. It is reported
            whether or not a registration to the cut atlas was chosen. A cut
            handed in by the caller is held as a copy.
        report: What was measured and decided on the way.
    """

    labels: NDArray[np.uint32]
    positions: NDArray[np.float32]
    masks: SectionMasks
    registration: DenseResult
    cut: BoolImage | None
    report: AlignmentReport


def align_section(
    tissue: GreyImage,
    atlas: GreyImage,
    atlas_labels: NDArray[np.integer],
    *,
    atlas_pixel_um: float,
    predictor: PointPromptPredictor,
    extractor: FeatureExtractor | None,
    ventricle_ids: NDArray[np.integer],
    settings: DenseRegistrationConfig | None = None,
    cut_settings: AtlasCutConfig | None = None,
    cut: BoolImage | None = None,
    refine: LabelRefiner | None = None,
) -> SectionAlignment:
    """Find a section on its slide image and carry the atlas labels onto it.

    Args:
        tissue: 8-bit grayscale slide image, bright where there is tissue.
        atlas: 8-bit atlas reference slice chosen for the section.
        atlas_labels: Atlas label slice matching ``atlas``; zero outside the
            brain.
        atlas_pixel_um: Size of a pixel of ``atlas``, in micrometres. The
            atlas cut takes its limits in pixels from it, as
            :class:`belljar.registration.atlas_cut.CutLengths` holds them.
        predictor: Segmentation model that section isolation prompts.
        extractor: Feature extractor of the dense registration. May be None
            when ``settings.feature_field`` is off.
        ventricle_ids: Structure ids of the ventricular system.
        settings: Settings of every dense registration run here; the defaults
            when omitted.
        cut_settings: Settings of the atlas cut; the defaults when omitted.
            With ``enabled`` off no cut is searched for. With
            ``polish_both_candidates`` on the registrations to the cut atlas
            are both polished and chosen between as polished.
        cut: Atlas pixels to erase, of the shape of ``atlas``: a cut drawn or
            edited by hand. When given, no cut is searched for, and the atlas
            is cut along it whatever the damage and whether or not
            ``cut_settings.enabled`` is on. An empty mask asks for no cut.
        refine: Applied to the chosen registration to produce the final
            labels and map, before the labels come off the gaps. Without it
            the labels and the map are those of the registration, as they are
            for a registration that fell back to its affine.
            :func:`belljar.registration.refine.label_refiner` builds the
            refinement of the settings.

    Returns:
        The labels with the final map, the masks, the registration and the
        cut behind them.

    Raises:
        SectionNotFoundError: If section isolation finds no section.
        ValueError: If ``atlas_pixel_um`` is not a positive number, ``cut`` is
            not a boolean image of the shape of
            ``atlas`` or leaves no labelled atlas pixel, ``refine`` returns
            something other than a :class:`Refinement` whose labels are an
            integer image of the shape of ``tissue`` that 32 unsigned bits
            can hold and whose map is a float32 dense map of the section, or
            section isolation or the dense registration refuse their inputs.
    """
    if settings is None:
        settings = DenseRegistrationConfig()
    if cut_settings is None:
        cut_settings = AtlasCutConfig()
    ventricle_ids = np.asarray(ventricle_ids)
    cut_lengths = CutLengths.for_pixel(atlas_pixel_um)
    if cut is not None:
        cut = _checked_cut(cut, atlas_labels)

    stage("Finding the section")
    masks = isolate_section(tissue, atlas_labels > 0, predictor)
    stage("Reading features")
    section = prepare_section(tissue, masks.outline, extractor, settings)
    whole = prepare(section, atlas, atlas_labels, extractor, settings)
    stage("Registering")
    first = register_dense(whole, settings)
    fit_first = tissue_fit(first.labels, masks.tissue)
    torn = torn_tissue(first.labels, masks, ventricle_ids)
    damage = damage_share(torn, masks.tissue)

    if cut is not None:
        origin = CutOrigin.SUPPLIED
    elif cut_settings.enabled and damage >= cut_settings.min_damage:
        origin = CutOrigin.AUTOMATIC
        # The torn pixels were found on the labels of the first pass. When those came through
        # the affine alone, so must the pixels.
        unpolished = first.transform if first.used_affine_fallback else first.before_polish
        cut = locate_cut(torn, unpolished, atlas, atlas_labels, ventricle_ids, cut_lengths)
        if not _leaves_labelled_atlas(cut, atlas_labels):
            cut = None
    else:
        origin = CutOrigin.NONE
    if cut is not None and not cut.any():
        cut = None

    chosen, candidate = first, Candidate.FIRST
    fit_cut = fit_cut_refit = None
    explained_cut = explained_cut_refit = None
    polished_before_choice = None
    if cut is not None:
        stage("Registering around damage")
        polish_after_choice = settings.polish and not cut_settings.polish_both_candidates
        polished_before_choice = settings.polish and cut_settings.polish_both_candidates
        compared_settings = settings
        if polish_after_choice:
            compared_settings = settings.model_copy(update={"polish": False})
            unpolished_first = finish_registration(whole, first.before_polish, compared_settings)
            fit_first = tissue_fit(unpolished_first.labels, masks.tissue)

        cut_atlas, cut_labels = apply_cut(atlas, whole.atlas_labels, cut)
        solid = section.with_mask(masks.tissue)
        kept_prepared = prepare(
            solid, cut_atlas, cut_labels, extractor, settings, affine=whole.affine
        )
        kept = register_dense(kept_prepared, compared_settings)
        may_stop()
        refit_prepared = prepare(solid, cut_atlas, cut_labels, extractor, settings)
        refit = register_dense(refit_prepared, compared_settings)
        fit_cut = tissue_fit(kept.labels, masks.tissue)
        fit_cut_refit = tissue_fit(refit.labels, masks.tissue)
        explained_cut = variance_explained(tissue, kept.labels, masks.tissue)
        explained_cut_refit = variance_explained(tissue, refit.labels, masks.tissue)
        candidate = pick_candidate(
            fit_first=fit_first,
            fit_cut=fit_cut,
            fit_cut_refit=fit_cut_refit,
            explained_cut=explained_cut,
            explained_cut_refit=explained_cut_refit,
            margin=cut_settings.fit_margin,
        )
        if candidate is not Candidate.FIRST:
            prepared, chosen = {
                Candidate.CUT: (kept_prepared, kept),
                Candidate.CUT_REFIT: (refit_prepared, refit),
            }[candidate]
            if polish_after_choice:
                chosen = finish_registration(prepared, chosen.before_polish, settings)

    refined = refine is not None and not chosen.used_affine_fallback
    if refine is None or not refined:
        labels = chosen.labels
        positions = dense_map(chosen.transform, (tissue.shape[0], tissue.shape[1]))
    else:
        stage("Refining")
        labels, positions = _checked_refinement(
            refine(
                tissue,
                chosen.atlas,
                chosen.atlas_labels,
                chosen.transform,
                masks.tissue,
                settings.label_vote_sigma,
            ),
            tissue,
        )
    labels = clear_gaps(labels, masks.gaps, ventricle_ids)
    final_folding = map_folding_share(positions, masks.tissue)

    report = AlignmentReport(
        gap_share=float(masks.gaps.sum() / masks.hull.sum()),
        outline_rebuilt=masks.rebuilt,
        damage=damage,
        cut_px=0 if cut is None else int(cut.sum()),
        candidate=candidate,
        cut_origin=origin,
        polished_before_choice=polished_before_choice,
        fit_first=fit_first,
        fit_cut=fit_cut,
        fit_cut_refit=fit_cut_refit,
        explained_cut=explained_cut,
        explained_cut_refit=explained_cut_refit,
        tissue_coverage=float((labels > 0)[masks.tissue].mean()),
        folding=chosen.folding,
        check_folding=max(chosen.folding, final_folding) > settings.folding_check,
        used_affine_fallback=chosen.used_affine_fallback,
        refined=refined,
        final_folding=final_folding,
    )
    return SectionAlignment(
        labels=labels,
        positions=positions,
        masks=masks,
        registration=chosen,
        cut=cut,
        report=report,
    )


def _checked_cut(cut: BoolImage, atlas_labels: NDArray[np.integer]) -> BoolImage:
    cut = np.asarray(cut)
    if cut.dtype != np.bool_ or cut.shape != atlas_labels.shape:
        raise ValueError(
            f"the cut must be a boolean image of the atlas slice's shape {atlas_labels.shape}, "
            f"got {cut.dtype} with shape {cut.shape}"
        )
    if cut.any() and not _leaves_labelled_atlas(cut, atlas_labels):
        raise ValueError("the cut leaves no labelled atlas pixels")
    return cut.copy()


def _leaves_labelled_atlas(cut: BoolImage, atlas_labels: NDArray[np.integer]) -> bool:
    return bool(((atlas_labels > 0) & ~cut).any())


def _checked_refinement(
    refinement: object, tissue: GreyImage
) -> tuple[NDArray[np.uint32], NDArray[np.float32]]:
    """Hold what a refiner returned to the refiner's contract."""
    if not isinstance(refinement, Refinement):
        raise ValueError(
            f"the label refiner must return a Refinement; it returned {type(refinement).__name__}"
        )
    labels, positions = refinement.labels, refinement.positions
    if not isinstance(labels, np.ndarray):
        returned = type(labels).__name__
    elif labels.shape != tissue.shape or not np.issubdtype(labels.dtype, np.integer):
        returned = f"{labels.dtype} with shape {labels.shape}"
    elif labels.min() < 0 or labels.max() > _LARGEST_LABEL:
        returned = f"{labels.dtype} labels from {labels.min()} to {labels.max()}"
    else:
        returned = None
    if returned is not None:
        raise ValueError(
            f"the label refiner must return its labels as an integer image of the section's "
            f"shape {tissue.shape} with labels from 0 to {_LARGEST_LABEL}; it returned {returned}"
        )
    if not isinstance(positions, np.ndarray):
        returned = type(positions).__name__
    elif positions.shape != (*tissue.shape, 2) or positions.dtype != np.float32:
        returned = f"{positions.dtype} with shape {positions.shape}"
    if returned is not None:
        raise ValueError(
            f"the label refiner must return its dense map as float32 of shape "
            f"{(*tissue.shape, 2)}; it returned {returned}"
        )
    return labels.astype(np.uint32), positions
