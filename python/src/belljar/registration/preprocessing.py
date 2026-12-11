"""Nearest-neighbour resizing of label images, by the pixel-centre convention of OpenCV."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


def nearest_index(size: int, source_size: int) -> NDArray[np.intp]:
    """Return the pixel of a row or column each pixel of a resized one reads.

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
    result reads a pixel of the image, as `nearest_index` tells.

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

