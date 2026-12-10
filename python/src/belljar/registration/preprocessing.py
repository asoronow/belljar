"""Image preprocessing for registration.

Extracted from demons.py — provides feature extraction and histogram
matching utilities used before running registration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
import SimpleITK as sitk
from skimage.filters import sobel

if TYPE_CHECKING:
    from numpy.typing import NDArray


def preprocess_for_registration(image: sitk.Image) -> sitk.Image:
    """Preprocess an image for registration by extracting edge features.

    Applies Gaussian blur followed by Sobel edge detection to create
    a feature representation that is robust across different staining
    intensities.

    Args:
        image: Input SimpleITK image.

    Returns:
        Edge-enhanced SimpleITK image (float32, normalized to [0, 1]).
    """
    image_array = sitk.GetArrayFromImage(sitk.Cast(image, sitk.sitkUInt8))
    blurred = cv2.GaussianBlur(image_array, (5, 5), 0)
    edges = sobel(blurred)

    # Normalize to [0, 1]
    edge_min, edge_max = edges.min(), edges.max()
    if edge_max > edge_min:
        edges = (edges - edge_min) / (edge_max - edge_min)
    else:
        edges = np.zeros_like(edges)

    edges = edges.astype(np.float32)
    return sitk.GetImageFromArray(edges)


def match_histograms(
    to_match: sitk.Image,
    match_to: sitk.Image,
    num_levels: int = 1024,
    num_match_points: int = 10,
) -> sitk.Image:
    """Match the histogram of one image to another using SimpleITK.

    Args:
        to_match: Image whose histogram will be adjusted.
        match_to: Reference image to match to.
        num_levels: Number of histogram levels.
        num_match_points: Number of match points for the histogram.

    Returns:
        Histogram-matched image.
    """
    matcher = sitk.HistogramMatchingImageFilter()
    matcher.SetNumberOfHistogramLevels(num_levels)
    matcher.SetNumberOfMatchPoints(num_match_points)
    matcher.ThresholdAtMeanIntensityOn()
    return matcher.Execute(to_match, match_to)


def nearest_index(size: int, source_size: int) -> NDArray[np.intp]:
    """The pixel of a row or column each pixel of a resized one reads.

    A pixel ``i`` reaches from ``i`` to ``i + 1`` and has its centre at
    ``i + 0.5``; the centre of pixel ``i`` of ``size`` falls in the pixel
    ``floor((i + 0.5) * source_size / size)`` of ``source_size``. This is
    the convention of ``cv2.resize``, by which the grey images are resized.
    Computed in whole numbers.
    """
    pixels = np.arange(size, dtype=np.int64)
    return ((2 * pixels + 1) * source_size // (2 * size)).astype(np.intp)


def resize_nearest_neighbor(image: NDArray, new_size: tuple[int, int]) -> NDArray:
    """Resize an image of labels: each pixel takes the label its centre falls on.

    No value is made that the image does not hold, and every pixel of the
    result reads a pixel of the image, as :func:`nearest_index` tells.

    Args:
        image: 2-D array.
        new_size: Target size as (width, height).

    Returns:
        The resized array, of the dtype of ``image``.
    """
    width, height = new_size
    rows = nearest_index(height, image.shape[0])
    columns = nearest_index(width, image.shape[1])
    return image[np.ix_(rows, columns)]

