"""Dense registration: atlas labels onto a section, pixel by pixel.

Given a section image, a mask of the section, the atlas slice chosen for it
and that slice's labels, the registration builds one transform from section
points to atlas points in up to three stages, each starting from the one
before.

    outline     An affine transform that lays the atlas outline over the
                section outline.
    features    A smooth displacement field at which the features of the
                atlas, already under the affine, match the features of the
                section.
    polish      A B-spline correction that maximises the mutual information
                of the grey values.

The atlas labels are then resampled through the whole transform once, by
nearest neighbour, and the steps that leaves along region boundaries are
rounded by a vote.

The work is split by what it depends on, so that a section registered to
several atlas inputs repeats none of it.

    prepare_section     The section alone: its contrast-enhanced image and its
                        features, before they are reduced.
    prepare             The section with one atlas slice: the outline affine,
                        the atlas under it, and the features of both reduced
                        together.
    register_dense      The feature field, the polish and the labels.

:func:`register_once` runs the three in a row for a section that is
registered once. A section registered again, to a changed atlas slice, under
another mask and from the affine already found, shares the rest::

    section = prepare_section(tissue, mask, extractor, settings)
    first = prepare(section, atlas, atlas_labels, extractor, settings)
    again = prepare(
        section.with_mask(other_mask), cut_atlas, cut_labels, extractor, settings,
        affine=first.affine,
    )

The registration itself splits at the polish, its costliest fit:
:func:`transform_before_polish` fits what comes before it and
:func:`finish_registration` does the rest. A registration carries the
transform it was given to polish, so that one fitted without the polish can
be finished with it and no fit is repeated::

    unpolished = register_dense(prepared, settings.model_copy(update={"polish": False}))
    polished = finish_registration(prepared, unpolished.before_polish, settings)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import cv2
import numpy as np
import SimpleITK as sitk
import torch

from belljar.config import DenseRegistrationConfig
from belljar.registration.features import load_dinov2_extractor, reduce_pair
from belljar.registration.field import field_to_displacement, optimise_field
from belljar.registration.labels import folding_share, resample_labels, smooth_labels
from belljar.registration.outline import outline_affine
from belljar.registration.polish import polish_transform

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from belljar.registration.features import FeatureExtractor

    BoolImage = NDArray[np.bool_]
    GreyImage = NDArray[np.uint8]

__all__ = [
    "CONTRAST_CLIP_LIMIT",
    "CONTRAST_TILES",
    "DenseResult",
    "Prepared",
    "SectionInput",
    "finish_registration",
    "load_feature_extractor",
    "prepare",
    "prepare_section",
    "register_dense",
    "register_once",
    "transform_before_polish",
]

logger = logging.getLogger(__name__)

CONTRAST_CLIP_LIMIT = 2.0
CONTRAST_TILES = (8, 8)


@dataclass(frozen=True, eq=False)
class SectionInput:
    """What a dense registration needs of the section, whatever it is registered to.

    Attributes:
        tissue: 8-bit grayscale section image, bright where there is tissue.
        mask: Section mask, of the shape of ``tissue``.
        contrast_tissue: ``tissue`` after contrast-limited adaptive histogram
            equalisation.
        raw_features: Features of ``contrast_tissue`` as the extractor gave
            them, before any reduction; None when the section was prepared
            without features. They are taken from the whole image, so they do
            not depend on ``mask``.
    """

    tissue: GreyImage
    mask: BoolImage
    contrast_tissue: GreyImage
    raw_features: torch.Tensor | None

    def with_mask(self, mask: BoolImage) -> SectionInput:
        """Return the same section under another mask, sharing its images and features.

        Raises:
            ValueError: If ``mask`` does not have the shape of the section or
                is empty.
        """
        return replace(self, mask=_checked_section_mask(mask, self.tissue))


@dataclass(frozen=True, eq=False)
class Prepared:
    """A section and one atlas slice, brought together as far as the outline affine.

    Attributes:
        section: The section side.
        atlas: 8-bit atlas reference slice.
        atlas_labels: Atlas label slice matching ``atlas``, in atlas space.
        affine: Section point -> atlas point: the outline affine, or the
            transform given in its place.
        tissue_features: Features of the section reduced together with
            ``atlas_features``; None when the preparation holds no features.
        atlas_features: Reduced features of the atlas slice under ``affine``,
            on the section grid; None when ``tissue_features`` is.
        atlas_mask_on_section: The labelled part of the atlas slice under
            ``affine``, on the section grid.
    """

    section: SectionInput
    atlas: GreyImage
    atlas_labels: NDArray[np.uint32]
    affine: sitk.Transform
    tissue_features: torch.Tensor | None
    atlas_features: torch.Tensor | None
    atlas_mask_on_section: BoolImage


@dataclass(frozen=True, eq=False)
class DenseResult:
    """Outcome of a dense registration.

    Attributes:
        labels: Atlas labels carried onto the section grid.
        transform: Section point -> atlas point; the transform ``labels`` were
            resampled through.
        before_polish: Section point -> atlas point as it was fitted before
            the polish: the affine of the preparation, followed by the
            feature field when it is on. It is the fitted transform whether
            or not ``transform`` fell back to the affine.
        atlas: Atlas reference slice that ``transform`` maps into.
        atlas_labels: Atlas label slice that ``transform`` maps into.
        folding: Share of the section mask at which the fitted transform folds,
            measured before any fallback.
        used_affine_fallback: Whether the fitted transform folded on more than
            the ``folding_limit`` of the settings and ``transform`` is the
            affine alone.
    """

    labels: NDArray[np.uint32]
    transform: sitk.Transform
    before_polish: sitk.Transform
    atlas: GreyImage
    atlas_labels: NDArray[np.uint32]
    folding: float
    used_affine_fallback: bool


def load_feature_extractor(
    weights_path: Path | str,
    settings: DenseRegistrationConfig | None = None,
    device: str | torch.device | None = None,
) -> FeatureExtractor:
    """Load the feature model as the settings ask for it.

    Args:
        weights_path: The weights file of the feature model, the ``dinov2``
            path of
            :func:`belljar.registration.weights.ensure_registration_weights`.
        settings: Registration settings; the defaults when omitted.
            ``feature_long_side`` is read here.
        device: Device to run the model on, as
            :func:`belljar.registration.features.load_dinov2_extractor` takes
            it.

    Returns:
        The extractor to hand to :func:`prepare_section` and :func:`prepare`.
    """
    if settings is None:
        settings = DenseRegistrationConfig()
    return load_dinov2_extractor(weights_path, device=device, long_side=settings.feature_long_side)


def prepare_section(
    tissue: GreyImage,
    mask: BoolImage,
    extractor: FeatureExtractor | None,
    settings: DenseRegistrationConfig | None = None,
) -> SectionInput:
    """Enhance the section's contrast and take its features.

    The image is contrast-enhanced with ``CONTRAST_TILES`` tiles clipped at
    ``CONTRAST_CLIP_LIMIT``, and the features are taken from the result.

    Args:
        tissue: 8-bit grayscale section image, bright where there is tissue.
        mask: Section mask, of the shape of ``tissue``.
        extractor: Feature extractor. May be None when
            ``settings.feature_field`` is off; no features are taken then.
        settings: Registration settings; the defaults when omitted. Only
            ``feature_field`` is read here.

    Returns:
        The section side of a registration.

    Raises:
        ValueError: If ``tissue`` is not an 8-bit grayscale image, ``mask``
            does not have its shape or is empty, the feature field is on and
            no extractor is given, or the extractor returns something other
            than a float32 tensor of shape (1, channels, rows, columns).
    """
    if settings is None:
        settings = DenseRegistrationConfig()
    _require_grey(tissue, "section")
    mask = _checked_section_mask(mask, tissue)
    contrast_tissue = np.asarray(
        cv2.createCLAHE(CONTRAST_CLIP_LIMIT, CONTRAST_TILES).apply(tissue), dtype=np.uint8
    )
    raw_features = None
    if settings.feature_field:
        if extractor is None:
            raise ValueError("the feature field needs a feature extractor")
        raw_features = _features(extractor, contrast_tissue, "section")
    return SectionInput(
        tissue=tissue, mask=mask, contrast_tissue=contrast_tissue, raw_features=raw_features
    )


def prepare(
    section: SectionInput,
    atlas: GreyImage,
    atlas_labels: NDArray[np.integer],
    extractor: FeatureExtractor | None,
    settings: DenseRegistrationConfig | None = None,
    *,
    affine: sitk.Transform | None = None,
) -> Prepared:
    """Bring a section and an atlas slice together as far as the outline affine.

    The outline affine is fitted on the section mask and the labelled part of
    the atlas slice, unless a transform is given in its place. The atlas slice
    and its labelled part are resampled onto the section grid through it,
    features are taken from the resampled slice, and they are reduced together
    with the section's.

    Args:
        section: What :func:`prepare_section` returned, or the same under
            another mask.
        atlas: 8-bit atlas reference slice chosen for the section.
        atlas_labels: Atlas label slice matching ``atlas``; zero outside the
            brain.
        extractor: Feature extractor, the one the section was prepared with.
            May be None when ``settings.feature_field`` is off.
        settings: Registration settings; the defaults when omitted. The
            thread count, the number of feature components and whether
            features are used at all are read here.
        affine: Section point -> atlas point, to use in place of fitting the
            outline affine: the affine of an earlier preparation of the same
            section, for one.

    Returns:
        The preparation.

    Raises:
        ValueError: If ``atlas`` is not an 8-bit grayscale image,
            ``atlas_labels`` does not have its shape or labels no pixel,
            ``affine`` is not a transform of the plane, the feature field is
            on and the section holds no features or no extractor is given, or
            the extractor returns something other than a float32 tensor of
            shape (1, channels, rows, columns).
    """
    if settings is None:
        settings = DenseRegistrationConfig()
    _require_grey(atlas, "atlas slice")
    if atlas_labels.shape != atlas.shape:
        raise ValueError(
            f"the atlas labels have shape {atlas_labels.shape} but the atlas slice has shape "
            f"{atlas.shape}"
        )
    atlas_mask = atlas_labels > 0
    if not atlas_mask.any():
        raise ValueError("the atlas label slice has no labelled atlas pixels")
    feature_inputs = _feature_inputs(section, extractor, settings)

    if affine is None:
        affine = outline_affine(section.mask, atlas_mask, threads=settings.itk_execution().threads)
    elif affine.GetDimension() != 2:
        raise ValueError(
            f"the affine must be a transform of the plane, got one of {affine.GetDimension()} "
            "dimensions"
        )
    section_grid = sitk.GetImageFromArray(section.tissue)
    atlas_on_section = sitk.GetArrayFromImage(
        sitk.Resample(
            sitk.GetImageFromArray(atlas), section_grid, affine, sitk.sitkLinear, 0, sitk.sitkUInt8
        )
    )
    atlas_mask_on_section = sitk.GetArrayFromImage(
        sitk.Resample(
            sitk.GetImageFromArray(atlas_mask.astype(np.uint8)),
            section_grid,
            affine,
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt8,
        )
    )

    tissue_features = atlas_features = None
    if feature_inputs is not None:
        raw_tissue_features, atlas_extractor = feature_inputs
        tissue_features, atlas_features = reduce_pair(
            raw_tissue_features,
            _features(atlas_extractor, atlas_on_section, "atlas slice"),
            settings.feature_components,
        )
    return Prepared(
        section=section,
        atlas=atlas,
        atlas_labels=atlas_labels.astype(np.uint32),
        affine=affine,
        tissue_features=tissue_features,
        atlas_features=atlas_features,
        atlas_mask_on_section=atlas_mask_on_section > 0,
    )


def register_dense(
    prepared: Prepared, settings: DenseRegistrationConfig | None = None
) -> DenseResult:
    """Fit the feature field and the polish on a preparation and carry the labels over.

    Runs :func:`transform_before_polish` and :func:`finish_registration` in a
    row. ``settings.feature_field`` and ``settings.polish`` switch the two
    stages on and off independently; with both off the transform is the
    affine of the preparation.

    Args:
        prepared: What :func:`prepare` returned.
        settings: Registration settings; the defaults when omitted. The
            settings of the feature field, the polish, the vote and the two
            folding shares are read here.

    Returns:
        The labels on the section grid with the transform they came through.

    Raises:
        ValueError: If the feature field is on and ``prepared`` holds no
            features.
    """
    if settings is None:
        settings = DenseRegistrationConfig()
    return finish_registration(prepared, transform_before_polish(prepared, settings), settings)


def finish_registration(
    prepared: Prepared,
    before_polish: sitk.Transform,
    settings: DenseRegistrationConfig | None = None,
) -> DenseResult:
    """Polish a transform fitted before the polish and carry the labels over.

    With ``settings.polish`` off the transform is ``before_polish`` as it is.

    A fitted transform may fold the section over itself where the images gave
    it nothing to hold on to. When it folds on more than
    ``settings.folding_limit`` of the section mask, it is dropped and the
    labels are carried over by the affine alone. A transform that folds on
    less is kept: small folds beside an open ventricle or the midline leave
    the rest of a registration good, and the affine alone fits such a section
    far worse. Above ``settings.folding_check`` a warning names the folded
    share, which the result carries either way.

    Args:
        prepared: What :func:`prepare` returned.
        before_polish: What :func:`transform_before_polish` returned for
            ``prepared``, or the ``before_polish`` of a registration of it.
            It is left as it is.
        settings: Registration settings; the defaults when omitted. The
            settings of the polish, the vote and the two folding shares are
            read here.

    Returns:
        The labels on the section grid with the transform they came through.
    """
    if settings is None:
        settings = DenseRegistrationConfig()
    execution = settings.itk_execution()
    section = prepared.section
    shape = _shape(section.tissue)

    transform = sitk.CompositeTransform(before_polish)
    if settings.polish:
        correction = polish_transform(
            section.contrast_tissue,
            prepared.atlas,
            section.mask,
            prepared.atlas_labels > 0,
            before_polish,
            sampling=execution.polish_sampling,
            threads=execution.threads,
            mesh=settings.polish_mesh,
            levels=settings.polish_levels,
            iterations=settings.polish_iterations,
        )
        transform.AddTransform(correction)

    folding = folding_share(transform, shape, section.mask)
    used_affine_fallback = folding > settings.folding_limit
    if used_affine_fallback:
        logger.warning(
            "the registration folds on %.2f%% of the section, more than the %.2f%% allowed; "
            "falling back to the affine",
            100 * folding,
            100 * settings.folding_limit,
        )
        transform = sitk.CompositeTransform(2)
        transform.AddTransform(prepared.affine)
    elif folding > settings.folding_check:
        logger.warning(
            "the registration folds on %.2f%% of the section, more than the %.2f%% that passes "
            "unremarked; the result is kept and the section should be checked",
            100 * folding,
            100 * settings.folding_check,
        )

    labels = resample_labels(prepared.atlas_labels, transform, shape)
    return DenseResult(
        labels=smooth_labels(labels, settings.label_vote_sigma),
        transform=transform,
        before_polish=before_polish,
        atlas=prepared.atlas,
        atlas_labels=prepared.atlas_labels,
        folding=folding,
        used_affine_fallback=used_affine_fallback,
    )


def transform_before_polish(
    prepared: Prepared, settings: DenseRegistrationConfig | None = None
) -> sitk.CompositeTransform:
    """Fit the transform a dense registration hands to its polish.

    The affine of the preparation, followed by the feature field when
    ``settings.feature_field`` is on.

    Args:
        prepared: What :func:`prepare` returned.
        settings: Registration settings; the defaults when omitted. The
            settings of the feature field are read here.

    Returns:
        Section point -> atlas point, without the polish.

    Raises:
        ValueError: If the feature field is on and ``prepared`` holds no
            features.
    """
    if settings is None:
        settings = DenseRegistrationConfig()
    transform = sitk.CompositeTransform(2)
    transform.AddTransform(prepared.affine)
    if settings.feature_field:
        transform.AddTransform(_feature_field_transform(prepared, settings))
    return transform


def register_once(
    tissue: GreyImage,
    mask: BoolImage,
    atlas: GreyImage,
    atlas_labels: NDArray[np.integer],
    extractor: FeatureExtractor | None,
    settings: DenseRegistrationConfig | None = None,
) -> DenseResult:
    """Register a section to an atlas slice in one call.

    Runs :func:`prepare_section`, :func:`prepare` and :func:`register_dense`
    in a row, with their arguments and their errors.
    """
    section = prepare_section(tissue, mask, extractor, settings)
    return register_dense(prepare(section, atlas, atlas_labels, extractor, settings), settings)


def _shape(image: NDArray) -> tuple[int, int]:
    return image.shape[0], image.shape[1]


def _require_grey(image: NDArray, name: str) -> None:
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(
            f"the {name} must be an 8-bit grayscale image, "
            f"got {image.dtype} with shape {image.shape}"
        )


def _checked_section_mask(mask: BoolImage, tissue: GreyImage) -> BoolImage:
    mask = np.asarray(mask)
    if mask.shape != tissue.shape:
        raise ValueError(
            f"the section mask has shape {mask.shape} but the section has shape {tissue.shape}"
        )
    mask = mask.astype(bool)
    if not mask.any():
        raise ValueError("the section mask is empty")
    return mask


def _feature_inputs(
    section: SectionInput, extractor: FeatureExtractor | None, settings: DenseRegistrationConfig
) -> tuple[torch.Tensor, FeatureExtractor] | None:
    """The section's raw features and the extractor for the atlas; None with the field off."""
    if not settings.feature_field:
        return None
    if section.raw_features is None:
        raise ValueError("the feature field is on but the section was prepared without features")
    if extractor is None:
        raise ValueError("the feature field needs a feature extractor")
    return section.raw_features, extractor


def _features(extractor: FeatureExtractor, image: GreyImage, name: str) -> torch.Tensor:
    """Run the extractor and hold its result to the extractor's contract."""
    features = extractor(image)
    if not isinstance(features, torch.Tensor):
        returned = type(features).__name__
    elif features.ndim != 4 or features.shape[0] != 1 or features.dtype != torch.float32:
        returned = f"a {features.dtype} tensor of shape {tuple(features.shape)}"
    else:
        return features
    raise ValueError(
        "the feature extractor must return a float32 tensor of shape "
        f"(1, channels, rows, columns); for the {name} it returned {returned}"
    )


def _feature_field_transform(
    prepared: Prepared, settings: DenseRegistrationConfig
) -> sitk.DisplacementFieldTransform:
    """Fit the feature field and express it as a transform of section points."""
    if prepared.tissue_features is None or prepared.atlas_features is None:
        raise ValueError(
            "the feature field is on but the preparation holds no features; "
            "prepare with the feature field on"
        )
    section = prepared.section
    field = optimise_field(
        prepared.tissue_features,
        prepared.atlas_features,
        section.mask,
        prepared.atlas_mask_on_section,
        grids=settings.control_grids,
        iterations=settings.field_iterations,
        bending_weight=settings.bending_weight,
        outline_weight=settings.outline_weight,
        learning_rate=settings.field_learning_rate,
    )
    displacement = field_to_displacement(field, _shape(section.tissue))
    transform = sitk.DisplacementFieldTransform(2)
    transform.SetDisplacementField(sitk.GetImageFromArray(displacement, isVector=True))
    return transform
