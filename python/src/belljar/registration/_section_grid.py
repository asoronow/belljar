"""Checks on the images a refinement step is handed, all on the grid of one section."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["require_grey", "require_section_grid"]


def require_grey(image: NDArray, name: str) -> None:
    """Refuse an image that is not 8-bit grayscale.

    Args:
        image: Must be a two-dimensional array of unsigned bytes.
        name: What the image is, for the message.

    Raises:
        ValueError: If it is not.
    """
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(
            f"the {name} must be an 8-bit grayscale image, "
            f"got {image.dtype} with shape {image.shape}"
        )


def require_section_grid(
    tissue: NDArray,
    atlas_on_section: NDArray,
    labels_on_section: NDArray,
    tissue_mask: NDArray,
) -> None:
    """Refuse images that are not of the expected kind or not on one grid.

    Args:
        tissue: Must be an 8-bit grayscale image.
        atlas_on_section: Must be an 8-bit grayscale image of the shape of
            ``tissue``.
        labels_on_section: Must be an integer image of that shape.
        tissue_mask: Must be a boolean image of that shape.

    Raises:
        ValueError: If any of them is not.
    """
    require_grey(tissue, "section")
    require_grey(atlas_on_section, "atlas image on the section")
    for image, name in (
        (atlas_on_section, "atlas image on the section"),
        (labels_on_section, "labels on the section"),
        (tissue_mask, "tissue mask"),
    ):
        if image.shape != tissue.shape:
            raise ValueError(
                f"the {name} has shape {image.shape} but the section has shape {tissue.shape}"
            )
    if not np.issubdtype(labels_on_section.dtype, np.integer):
        raise ValueError(
            f"the labels on the section must be integers, got {labels_on_section.dtype}"
        )
    if tissue_mask.dtype != np.bool_:
        raise ValueError(f"the tissue mask must be boolean, got {tissue_mask.dtype}")
