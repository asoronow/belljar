"""The affine transform that lays the atlas outline over the section outline.

Before anything inside the section is compared with the atlas, the two shapes
are brought together: the transform starts as the stretch and shift that
carries the section mask's bounding box onto the atlas mask's, and is then
refined on the two masks themselves, blurred so that the fit has a slope to
follow.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import SimpleITK as sitk

from belljar.registration._itk import run_on_threads

if TYPE_CHECKING:
    from numpy.typing import NDArray

    BoolImage = NDArray[np.bool_]

__all__ = ["MASK_SIGMA", "OUTLINE_ITERATIONS", "outline_affine"]

MASK_SIGMA = 3.0
OUTLINE_ITERATIONS = 200

_SAMPLING_SHARE = 0.3
_SAMPLING_SEED = 7
_LEARNING_RATE = 2.0
_MIN_STEP = 1e-3
_RELAXATION = 0.6
_GRADIENT_TOLERANCE = 1e-6
_SHRINK_FACTORS = (8, 4, 2)
_SMOOTHING_SIGMAS = (4, 2, 1)


def outline_affine(
    tissue_mask: BoolImage, atlas_mask: BoolImage, *, threads: int
) -> sitk.AffineTransform:
    """Fit the affine transform that carries the section outline onto the atlas outline.

    The transform is initialised from the bounding boxes of the two masks and
    refined by regular-step gradient descent for at most ``OUTLINE_ITERATIONS``
    steps per resolution level, minimising the mean squared difference of the
    masks blurred with a Gaussian of ``MASK_SIGMA`` pixels.

    With more than one thread the fit sums its measure in pieces whose order
    is not fixed, so only one thread is certain to give the same transform on
    every run.

    Args:
        tissue_mask: Section mask, True on the section.
        atlas_mask: Mask of the atlas slice, True inside the brain. Its shape
            may differ from the section's.
        threads: Number of threads the fit runs on.

    Returns:
        The transform from a point of the section image to a point of the
        atlas slice, both as (x, y) in pixels.

    Raises:
        ValueError: If either mask is not a 2-D image or is empty.
    """
    tissue_mask = _checked_mask(tissue_mask, "tissue")
    atlas_mask = _checked_mask(atlas_mask, "atlas")

    transform = _bounding_box_transform(tissue_mask, atlas_mask)
    method = sitk.ImageRegistrationMethod()
    run_on_threads(method, threads)
    method.SetMetricAsMeanSquares()
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(_SAMPLING_SHARE, _SAMPLING_SEED)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(
        learningRate=_LEARNING_RATE,
        minStep=_MIN_STEP,
        numberOfIterations=OUTLINE_ITERATIONS,
        relaxationFactor=_RELAXATION,
        gradientMagnitudeTolerance=_GRADIENT_TOLERANCE,
    )
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel(list(_SHRINK_FACTORS))
    method.SetSmoothingSigmasPerLevel(list(_SMOOTHING_SIGMAS))
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetInitialTransform(transform, inPlace=True)
    method.Execute(_blurred(tissue_mask), _blurred(atlas_mask))
    return transform


def _checked_mask(mask: BoolImage, name: str) -> BoolImage:
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"the {name} mask must be a 2-D image, got shape {mask.shape}")
    mask = mask.astype(bool)
    if not mask.any():
        raise ValueError(f"the {name} mask is empty")
    return mask


def _bounding_box(mask: BoolImage) -> tuple[int, int, int, int]:
    """Return a mask's first column, one past its last column, first row and one past its last."""
    rows, columns = np.where(mask)
    return int(columns.min()), int(columns.max()) + 1, int(rows.min()), int(rows.max()) + 1


def _bounding_box_transform(tissue_mask: BoolImage, atlas_mask: BoolImage) -> sitk.AffineTransform:
    """Return the stretch and shift that carries the tissue's bounding box onto the atlas's."""
    tissue_left, tissue_right, tissue_top, tissue_bottom = _bounding_box(tissue_mask)
    atlas_left, atlas_right, atlas_top, atlas_bottom = _bounding_box(atlas_mask)
    scale_x = (atlas_right - atlas_left) / (tissue_right - tissue_left)
    scale_y = (atlas_bottom - atlas_top) / (tissue_bottom - tissue_top)
    transform = sitk.AffineTransform(2)
    transform.SetMatrix([scale_x, 0, 0, scale_y])
    transform.SetTranslation([atlas_left - scale_x * tissue_left, atlas_top - scale_y * tissue_top])
    return transform


def _blurred(mask: BoolImage) -> sitk.Image:
    image = sitk.GetImageFromArray(mask.astype(np.float32))
    return sitk.SmoothingRecursiveGaussian(image, [MASK_SIGMA, MASK_SIGMA])
