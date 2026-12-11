"""The pictures of an aligned section, for a person to judge the alignment by.

Three PNGs lie beside the labels of a section, each of the size of the image
the section was aligned from:

``Atlas_<section>.png``
    The reference slice of the atlas as the registration laid it on the
    section, in grey.
``Label_<section>.png``
    The labels, each region in the colour the atlas gives it and black where
    two regions meet or there is no region.
``Composite_<section>.png``
    The image of the section, as it shows its tissue, with the label picture
    over it: four parts of the image to one of the labels.

The label and the composite picture show the labels as a person edited them,
and are written again when the edits change.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from belljar.viewer.atlas_view import region_borders

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from numpy.typing import NDArray

    GreyImage = NDArray[np.uint8]

__all__ = ["PICTURE_KINDS", "atlas_picture", "label_pictures", "picture_path"]

PICTURE_KINDS = ("Atlas", "Label", "Composite")
"""What the pictures of a section show, as their file names begin."""

IMAGE_WEIGHT = 0.8
"""The share of the section image in the composite picture; the labels have the rest."""


def picture_path(folder: Path, kind: str, section_name: str) -> Path:
    """Return where a picture of a section is, by what it shows."""
    return folder / f"{kind}_{section_name}.png"


def atlas_picture(atlas: GreyImage) -> bytes:
    """Encode the atlas slice laid on a section as its ``Atlas`` picture."""
    return _png(atlas)


def label_pictures(
    image: GreyImage, labels: NDArray[Any], structure_map: Mapping[int, Mapping[str, Any]]
) -> dict[str, bytes]:
    """Encode the ``Label`` and the ``Composite`` picture of a section.

    Args:
        image: The image of the section in 8-bit grey, as it shows its tissue.
        labels: The structure id of each pixel. Labels of another size than
            the image are read at the size of the image, each pixel of the
            image taking the label its centre falls in.
        structure_map: The structures of the atlas by id, each with its
            ``color`` as red, green and blue. An id the atlas has not is
            black.

    Returns:
        The two PNGs by the kind of each.
    """
    height, width = image.shape[:2]
    if labels.shape[:2] != (height, width):
        rows = ((np.arange(height) + 0.5) * labels.shape[0] / height).astype(np.intp)
        columns = ((np.arange(width) + 0.5) * labels.shape[1] / width).astype(np.intp)
        labels = labels[np.ix_(rows, columns)]
    ids = np.array(sorted(structure_map), dtype=np.int64)
    blue_green_red = np.array(
        [tuple(structure_map[int(structure)]["color"])[::-1] for structure in ids], dtype=np.uint8
    )
    at = np.searchsorted(ids, labels).clip(max=len(ids) - 1)
    coloured = blue_green_red[at]
    coloured[(ids[at] != labels) | region_borders(labels)] = 0
    composite = cv2.addWeighted(
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), IMAGE_WEIGHT, coloured, 1.0 - IMAGE_WEIGHT, 0
    )
    return {"Label": _png(coloured), "Composite": _png(composite)}


def _png(picture: NDArray[Any]) -> bytes:
    """Encode a grey picture, or one of blue, green and red, as a PNG."""
    encoded, data = cv2.imencode(".png", picture)
    if not encoded:
        raise ValueError(f"a picture of shape {picture.shape} has no PNG form")
    return data.tobytes()
