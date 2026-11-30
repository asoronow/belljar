"""The first registration pass: atlas labels onto a section, pixel by pixel.

Given a section image, the atlas slice chosen for it, that slice's labels and
a mask of the section, the pass builds one transform from section points to
atlas points in up to three stages, each starting from the one before.

    outline     An affine transform that lays the atlas outline over the
                section outline.
    features    A smooth displacement field at which the features of the
                atlas, already under the affine, match the features of the
                section.
    polish      A B-spline correction that maximises the mutual information
                of the grey values.

The labels are then resampled through the whole transform once, by nearest
neighbour, and the steps that leaves along region boundaries are rounded by a
vote.

:func:`prepare` fits the outline and takes the features, and
:func:`register_dense` fits the other two stages, so one preparation can be
registered with those stages set differently.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
import SimpleITK as sitk

from belljar.config import DenseRegistrationConfig
from belljar.registration.features import reduce_pair
from belljar.registration.field import field_to_displacement, optimise_field
from belljar.registration.labels import folding_share, resample_labels, smooth_labels
from belljar.registration.outline import outline_affine
from belljar.registration.polish import polish_transform

if TYPE_CHECKING:
    import torch
    from numpy.typing import NDArray

    from belljar.registration.features import FeatureExtractor

    BoolImage = NDArray[np.bool_]
    GreyImage = NDArray[np.uint8]

__all__ = [
    "CONTRAST_CLIP_LIMIT",
    "CONTRAST_TILES",
    "DenseResult",
    "Prepared",
    "prepare",
    "register_dense",
]

logger = logging.getLogger(__name__)

CONTRAST_CLIP_LIMIT = 2.0
CONTRAST_TILES = (8, 8)


@dataclass(frozen=True, eq=False)
class Prepared:
    """A section and its atlas slice, brought together as far as the outline affine.

    Attributes:
        tissue: 8-bit grayscale section image, bright where there is tissue.
        atlas: 8-bit atlas reference slice.
        labels: Atlas label slice matching ``atlas``.
        mask: Section mask, of the shape of ``tissue``.
        affine: Outline affine, section point -> atlas point.
        contrast_tissue: ``tissue`` after contrast-limited adaptive histogram
            equalisation.
        tissue_features: Reduced features of ``contrast_tissue``; None when
            the preparation was made without features.
        atlas_features: Reduced features of the atlas slice under the affine,
            on the section grid; None when ``tissue_features`` is.
        atlas_mask: Mask of the atlas slice under the affine, on the section
            grid.
    """

    tissue: GreyImage
    atlas: GreyImage
    labels: NDArray[np.uint32]
    mask: BoolImage
    affine: sitk.AffineTransform
    contrast_tissue: GreyImage
    tissue_features: torch.Tensor | None
    atlas_features: torch.Tensor | None
    atlas_mask: BoolImage


@dataclass(frozen=True, eq=False)
class DenseResult:
    """Outcome of the first registration pass.

    Attributes:
        labels: Atlas labels on the section grid.
        transform: Section point -> atlas point; the transform ``labels`` were
            resampled through.
        atlas: Atlas reference slice that ``transform`` maps into.
        atlas_labels: Label slice that ``transform`` maps into.
        folding: Share of the section mask at which the fitted transform folds,
            measured before any fallback.
        used_affine_fallback: Whether the fitted transform folded too much and
            ``transform`` is the outline affine alone.
    """

    labels: NDArray[np.uint32]
    transform: sitk.Transform
    atlas: GreyImage
    atlas_labels: NDArray[np.uint32]
    folding: float
    used_affine_fallback: bool


def prepare(
    tissue: GreyImage,
    atlas: GreyImage,
    labels: NDArray[np.integer],
    mask: BoolImage,
    extractor: FeatureExtractor | None,
    settings: DenseRegistrationConfig | None = None,
) -> Prepared:
    """Fit the outline affine and take the features the feature field is fitted on.

    The atlas slice and its mask are resampled onto the section grid through
    the affine, the section image is contrast-enhanced with ``CONTRAST_TILES``
    tiles clipped at ``CONTRAST_CLIP_LIMIT``, and features are taken from both
    images and reduced together.

    Args:
        tissue: 8-bit grayscale section image, bright where there is tissue.
        atlas: 8-bit atlas reference slice chosen for the section.
        labels: Atlas label slice matching ``atlas``; zero outside the brain.
        mask: Section mask, of the shape of ``tissue``.
        extractor: Feature extractor for both images. May be None when
            ``settings.feature_field`` is off; no features are taken then.
        settings: Registration settings; the defaults when omitted. The
            thread count, the number of feature components and whether
            features are taken at all are read here.

    Returns:
        The preparation.

    Raises:
        ValueError: If an image is not 2-D, ``tissue`` or ``atlas`` is not
            8-bit, ``labels`` and ``atlas`` or ``mask`` and ``tissue`` differ
            in shape, ``mask`` or ``labels`` is empty, or the feature field is
            on and no extractor is given.
    """
    if settings is None:
        settings = DenseRegistrationConfig()
    _require_grey(tissue, "section")
    _require_grey(atlas, "atlas slice")
    if labels.shape != atlas.shape:
        raise ValueError(
            f"the labels have shape {labels.shape} but the atlas slice has shape {atlas.shape}"
        )
    mask = np.asarray(mask)
    if mask.shape != tissue.shape:
        raise ValueError(
            f"the section mask has shape {mask.shape} but the section has shape {tissue.shape}"
        )
    mask = mask.astype(bool)
    brain = labels > 0

    affine = outline_affine(mask, brain, threads=settings.itk_execution().threads)
    section_grid = sitk.GetImageFromArray(tissue)
    atlas_on_section = sitk.GetArrayFromImage(
        sitk.Resample(
            sitk.GetImageFromArray(atlas), section_grid, affine, sitk.sitkLinear, 0, sitk.sitkUInt8
        )
    )
    brain_on_section = sitk.GetArrayFromImage(
        sitk.Resample(
            sitk.GetImageFromArray(brain.astype(np.uint8)),
            section_grid,
            affine,
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt8,
        )
    )
    contrast_tissue = np.asarray(
        cv2.createCLAHE(CONTRAST_CLIP_LIMIT, CONTRAST_TILES).apply(tissue), dtype=np.uint8
    )

    tissue_features = atlas_features = None
    if settings.feature_field:
        if extractor is None:
            raise ValueError("the feature field needs a feature extractor")
        tissue_features, atlas_features = reduce_pair(
            extractor(contrast_tissue), extractor(atlas_on_section), settings.feature_components
        )
    return Prepared(
        tissue=tissue,
        atlas=atlas,
        labels=labels.astype(np.uint32),
        mask=mask,
        affine=affine,
        contrast_tissue=contrast_tissue,
        tissue_features=tissue_features,
        atlas_features=atlas_features,
        atlas_mask=brain_on_section > 0,
    )


def register_dense(
    prepared: Prepared, settings: DenseRegistrationConfig | None = None
) -> DenseResult:
    """Fit the feature field and the polish on a preparation and carry the labels over.

    ``settings.feature_field`` and ``settings.polish`` switch the two stages
    on and off independently; with both off the transform is the outline
    affine.

    A fitted transform may fold the section over itself where the images gave
    it nothing to hold on to. When it folds on more than
    ``settings.folding_limit`` of the section mask, it is dropped and the
    labels are carried over by the outline affine alone.

    Args:
        prepared: What :func:`prepare` returned.
        settings: Registration settings; the defaults when omitted. The
            settings of the feature field, the polish, the vote and the
            folding limit are read here.

    Returns:
        The labels on the section grid with the transform they came through.

    Raises:
        ValueError: If the feature field is on and ``prepared`` holds no
            features.
    """
    if settings is None:
        settings = DenseRegistrationConfig()
    execution = settings.itk_execution()
    shape = _shape(prepared.tissue)

    transform = sitk.CompositeTransform(2)
    transform.AddTransform(prepared.affine)
    if settings.feature_field:
        transform.AddTransform(_feature_field_transform(prepared, settings))
    if settings.polish:
        correction = polish_transform(
            prepared.contrast_tissue,
            prepared.atlas,
            prepared.mask,
            prepared.labels > 0,
            transform,
            sampling=execution.polish_sampling,
            threads=execution.threads,
            mesh=settings.polish_mesh,
            levels=settings.polish_levels,
            iterations=settings.polish_iterations,
        )
        transform.AddTransform(correction)

    folding = folding_share(transform, shape, prepared.mask)
    used_affine_fallback = folding > settings.folding_limit
    if used_affine_fallback:
        logger.warning(
            "the registration folds on %.2f%% of the section, more than the %.2f%% allowed; "
            "falling back to the outline affine",
            100 * folding,
            100 * settings.folding_limit,
        )
        transform = sitk.CompositeTransform(2)
        transform.AddTransform(prepared.affine)

    labels = resample_labels(prepared.labels, transform, shape)
    return DenseResult(
        labels=smooth_labels(labels, settings.label_vote_sigma),
        transform=transform,
        atlas=prepared.atlas,
        atlas_labels=prepared.labels,
        folding=folding,
        used_affine_fallback=used_affine_fallback,
    )


def _shape(image: NDArray) -> tuple[int, int]:
    return image.shape[0], image.shape[1]


def _require_grey(image: NDArray, name: str) -> None:
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(
            f"the {name} must be an 8-bit grayscale image, "
            f"got {image.dtype} with shape {image.shape}"
        )


def _feature_field_transform(
    prepared: Prepared, settings: DenseRegistrationConfig
) -> sitk.DisplacementFieldTransform:
    """Fit the feature field and express it as a transform of section points."""
    if prepared.tissue_features is None or prepared.atlas_features is None:
        raise ValueError(
            "the feature field is on but the preparation holds no features; "
            "prepare with the same settings"
        )
    field = optimise_field(
        prepared.tissue_features,
        prepared.atlas_features,
        prepared.mask,
        prepared.atlas_mask,
        grids=settings.control_grids,
        iterations=settings.field_iterations,
        bending_weight=settings.bending_weight,
        outline_weight=settings.outline_weight,
        learning_rate=settings.field_learning_rate,
    )
    displacement = field_to_displacement(field, _shape(prepared.tissue))
    transform = sitk.DisplacementFieldTransform(2)
    transform.SetDisplacementField(sitk.GetImageFromArray(displacement, isVector=True))
    return transform
