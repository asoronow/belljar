"""Input checks, masks and distances shared by the evaluation measures."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from belljar.atlas.structure_groups import StructureGroups

    BoolImage = NDArray[np.bool_]

_NEIGHBOURHOOD = np.ones((3, 3), np.uint8)


def require_images(*, tissue: NDArray | None = None, **images: NDArray | None) -> None:
    """Check the image arguments of a measure before any work is done.

    Args:
        tissue: The section image, when the measure takes one.
        **images: Every other image argument by its parameter name; None for
            an optional one that was not given.

    Raises:
        ValueError: If an argument is not a numpy array or not 2-D, if two
            arguments differ in shape, or if the section is not uint8.
    """
    first_name = ""
    first_shape: tuple[int, ...] = ()
    for name, image in {"tissue": tissue, **images}.items():
        if image is None:
            continue
        if not isinstance(image, np.ndarray):
            raise ValueError(f"{name} must be a numpy array, got {type(image).__name__}")
        if image.ndim != 2:
            raise ValueError(f"{name} must be a 2-D image, got shape {image.shape}")
        if not first_name:
            first_name, first_shape = name, image.shape
        elif image.shape != first_shape:
            raise ValueError(
                f"{name} has shape {image.shape} but {first_name} has shape {first_shape}"
            )
    if tissue is not None and tissue.dtype != np.uint8:
        raise ValueError(f"tissue must be a uint8 image, got {tissue.dtype}")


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


class LabelMasks:
    """Masks of structure id sets in one label image, each computed once.

    ``of(ids)`` returns what ``np.isin(labels, ids)`` would. The distinct ids
    of the image are found once; every mask is then a lookup over those few
    ids instead of a pass of each pixel against the id set.
    """

    def __init__(self, labels: NDArray[np.integer]) -> None:
        self.labels = labels
        self._index: tuple[NDArray[np.integer], NDArray[np.intp]] | None = None
        self._masks: dict[int, tuple[NDArray[np.int64], BoolImage]] = {}

    @property
    def index(self) -> tuple[NDArray[np.integer], NDArray[np.intp]]:
        """The distinct ids of the image, ascending, and each pixel's position among them."""
        if self._index is None:
            present, position = np.unique(self.labels, return_inverse=True)
            self._index = (present, position.reshape(self.labels.shape))
        return self._index

    def of(self, ids: NDArray[np.int64]) -> BoolImage:
        """Read-only mask of the pixels whose id is in ``ids``."""
        # Entries are keyed by the identity of the id array and hold on to it,
        # so the key cannot be reused by another array while the entry lives.
        entry = self._masks.get(id(ids))
        if entry is None:
            present, position = self.index
            mask = np.isin(present, ids)[position]
            mask.flags.writeable = False
            entry = (ids, mask)
            self._masks[id(ids)] = entry
        return entry[1]

    def of_any(self, id_sets: Sequence[NDArray[np.int64]]) -> BoolImage:
        """Mask of the pixels whose id is in any of ``id_sets``."""
        mask = np.zeros(self.labels.shape, dtype=bool)
        for ids in id_sets:
            mask |= self.of(ids)
        return mask


def cortical_borders(
    masks: LabelMasks,
    groups: StructureGroups,
    min_cortex_px: int,
) -> tuple[BoolImage, BoolImage, BoolImage] | None:
    """Find the isocortex of a label image and the pixels that bound it above and below.

    Args:
        masks: Masks of the label image.
        groups: Structure id groups of the atlas the labels come from.
        min_cortex_px: Smallest isocortex area worth measuring.

    Returns:
        ``(cortex, pia, white_matter)``: the isocortex, the pixels outside it
        that touch layer 1, and the pixels outside it that touch layer 6. None
        when the cortex is smaller than ``min_cortex_px`` or either border has
        fewer than 50 pixels.
    """
    cortex = masks.of(groups.isocortex)
    if cortex.sum() < min_cortex_px:
        return None
    pia = ~cortex & dilate(masks.of(groups.layer_1))
    white_matter = ~cortex & dilate(masks.of(groups.layer_6))
    if pia.sum() < 50 or white_matter.sum() < 50:
        return None
    return cortex, pia, white_matter
