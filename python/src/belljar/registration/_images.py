"""Image operations several registration modules share."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

CONTRAST_CLIP_LIMIT = 2.0
CONTRAST_TILES = (8, 8)


def disc(size: int) -> NDArray[np.uint8]:
    """Return an elliptical structuring element ``size`` pixels across."""
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)), dtype=np.uint8)


def contrast_enhanced(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Equalise an 8-bit image tile by tile, clipped at ``CONTRAST_CLIP_LIMIT``."""
    return np.asarray(
        cv2.createCLAHE(CONTRAST_CLIP_LIMIT, CONTRAST_TILES).apply(image), dtype=np.uint8
    )
