"""A small B-spline correction fitted on the grey values themselves.

Features place the anatomy to within a patch. The polish then moves the atlas
by the last few pixels: a cubic B-spline with a coarse control mesh is fitted,
on top of the transform found so far, to maximise the mutual information of
the section and the atlas slice. Mutual information asks only that the grey
values of one image predict those of the other, so the two may differ in stain
and contrast.

Each image has its mask blended into it, so that the section's edge is a
feature of the image and the fit keeps the two outlines together.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import SimpleITK as sitk

from belljar.registration._itk import run_on_threads

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    BoolImage = NDArray[np.bool_]
    GreyImage = NDArray[np.uint8]

__all__ = [
    "MASK_BLEND",
    "POLISH_ITERATIONS",
    "POLISH_LEVELS",
    "POLISH_MESH",
    "polish_transform",
]

POLISH_MESH = 4
POLISH_LEVELS = 2
POLISH_ITERATIONS = 40
MASK_BLEND = 0.3

_MASK_SIGMA = 2.0
_HISTOGRAM_BINS = 50
_SAMPLING_SEED = 7
_SPLINE_ORDER = 3
_LEARNING_RATE = 1.0
_CONVERGENCE_MINIMUM = 1e-6
_CONVERGENCE_WINDOW = 10


def polish_transform(
    tissue: GreyImage,
    atlas: GreyImage,
    tissue_mask: BoolImage,
    atlas_mask: BoolImage,
    initial: sitk.Transform,
    *,
    sampling: Sequence[float],
    threads: int,
    mesh: int = POLISH_MESH,
    levels: int = POLISH_LEVELS,
    iterations: int = POLISH_ITERATIONS,
) -> sitk.Transform:
    """Fit a B-spline correction to apply before a transform already found.

    Both images are rescaled to between 0 and 1, multiplied by their mask
    blurred with a Gaussian of ``_MASK_SIGMA`` pixels, and given ``MASK_BLEND``
    times that blurred mask on top. The spline is fitted over ``levels``
    resolution levels by gradient descent with a line search, for at most
    ``iterations`` steps per level; each level halves the pixel size of the
    one before and doubles the control mesh, which starts at ``mesh`` by
    ``mesh`` cells. Mutual information is estimated from a random share of the
    pixels, the same pixels on every run.

    With more than one thread the fit sums its measure in pieces whose order
    is not fixed, so only one thread is certain to give the same correction on
    every run.

    Args:
        tissue: 8-bit grayscale section image, contrast-enhanced.
        atlas: 8-bit atlas reference slice.
        tissue_mask: Section mask, of the shape of ``tissue``.
        atlas_mask: Mask of the atlas slice, of the shape of ``atlas``.
        initial: Section point -> atlas point, as found so far.
        sampling: Share of the pixels the measure is estimated from at each
            level, coarsest first; one value per level.
        threads: Number of threads the fit runs on.
        mesh: Cells per side of the control mesh at the coarsest level.
        levels: Number of resolution levels.
        iterations: Most optimiser steps per level.

    Returns:
        The correction, section point -> section point. A section point
        reaches the atlas through the correction first, then ``initial``.

    Raises:
        ValueError: If ``sampling`` does not hold one value per level, a mask
            does not have the shape of its image, or an image holds a single
            grey value, which leaves mutual information nothing to compare.
    """
    if len(sampling) != levels:
        raise ValueError(
            f"the polish needs one sampling share per level, got {len(sampling)} "
            f"for {levels} levels"
        )
    fixed = _with_mask(tissue, tissue_mask, "section", "section mask")
    moving = _with_mask(atlas, atlas_mask, "atlas slice", "atlas mask")
    finest = levels - 1

    method = sitk.ImageRegistrationMethod()
    run_on_threads(method, threads)
    method.SetMetricAsMattesMutualInformation(_HISTOGRAM_BINS)
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentagePerLevel([float(share) for share in sampling], _SAMPLING_SEED)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetMovingInitialTransform(initial)
    method.SetInitialTransformAsBSpline(
        sitk.BSplineTransformInitializer(fixed, [mesh, mesh], order=_SPLINE_ORDER),
        inPlace=True,
        scaleFactors=[2**level for level in range(levels)],
    )
    method.SetShrinkFactorsPerLevel([2 ** (finest - level) for level in range(levels)])
    # The finest level is fitted on the images as they are.
    method.SetSmoothingSigmasPerLevel(
        [float(2 ** (finest - level)) if level < finest else 0.0 for level in range(levels)]
    )
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetOptimizerAsGradientDescentLineSearch(
        _LEARNING_RATE,
        iterations,
        convergenceMinimumValue=_CONVERGENCE_MINIMUM,
        convergenceWindowSize=_CONVERGENCE_WINDOW,
    )
    method.SetOptimizerScalesFromPhysicalShift()
    return method.Execute(fixed, moving)


def _with_mask(image: GreyImage, mask: BoolImage, image_name: str, mask_name: str) -> sitk.Image:
    """The image rescaled to between 0 and 1, cut to its blurred mask, with the mask blended in."""
    mask = np.asarray(mask)
    if mask.shape != image.shape:
        raise ValueError(
            f"the {mask_name} has shape {mask.shape} but the {image_name} has shape {image.shape}"
        )
    if image.min() == image.max():
        raise ValueError(
            f"the {image_name} holds a single grey value, {int(image.min())}, "
            "and cannot be polished"
        )
    weights = sitk.SmoothingRecursiveGaussian(
        sitk.GetImageFromArray(mask.astype(np.float32)), [_MASK_SIGMA, _MASK_SIGMA]
    )
    grey = sitk.RescaleIntensity(sitk.Cast(sitk.GetImageFromArray(image), sitk.sitkFloat32), 0, 1)
    return grey * weights + MASK_BLEND * weights
