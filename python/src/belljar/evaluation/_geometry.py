"""Mask and distance helpers shared by the evaluation measures."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from belljar.evaluation.structures import StructureGroups

    BoolImage = NDArray[np.bool_]

_NEIGHBOURHOOD = np.ones((3, 3), np.uint8)


def disc(radius: int) -> NDArray[np.uint8]:
    """Elliptical structuring element of the given radius."""
    size = 2 * radius + 1
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)), dtype=np.uint8)


def dilate(mask: BoolImage) -> BoolImage:
    """Grow a mask by one pixel in all eight directions."""
    return cv2.dilate(mask.astype(np.uint8), _NEIGHBOURHOOD).astype(bool)


def distance_to(mask: BoolImage) -> NDArray[np.float32]:
    """Distance from every pixel to the nearest pixel of the mask (5x5 chamfer approximation)."""
    distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    return np.asarray(distance, dtype=np.float32)


def cortical_borders(
    labels: NDArray[np.integer],
    groups: StructureGroups,
    min_cortex_px: int,
) -> tuple[BoolImage, BoolImage, BoolImage] | None:
    """Find the isocortex of a label image and the pixels that bound it above and below.

    Args:
        labels: Label image.
        groups: Structure id groups of the atlas the labels come from.
        min_cortex_px: Smallest isocortex area worth measuring.

    Returns:
        ``(cortex, pia, white_matter)``: the isocortex, the pixels outside it
        that touch layer 1, and the pixels outside it that touch layer 6. None
        when the cortex is smaller than ``min_cortex_px`` or either border has
        fewer than 50 pixels.
    """
    cortex = np.isin(labels, groups.isocortex)
    if cortex.sum() < min_cortex_px:
        return None
    pia = ~cortex & dilate(np.isin(labels, groups.layer_1))
    white_matter = ~cortex & dilate(np.isin(labels, groups.layer_6))
    if pia.sum() < 50 or white_matter.sum() < 50:
        return None
    return cortex, pia, white_matter
