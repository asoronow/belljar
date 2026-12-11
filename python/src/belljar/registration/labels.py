"""Carry atlas labels onto a section through a transform, and measure the transform.

A registration transform maps a point of the section image to a point of the
atlas slice. Labels reach the section by looking up, for every section pixel,
the atlas pixel nearest to where the transform sends it. Structure ids are
looked up and never interpolated, so no id appears that the atlas slice does
not hold.

Shapes are (height, width) throughout and positions are (x, y) in pixels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

import cv2
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

if TYPE_CHECKING:
    from numpy.typing import NDArray

    BoolImage = NDArray[np.bool_]

__all__ = [
    "OUTSIDE_ATLAS",
    "dense_map",
    "displacement_field",
    "folding_share",
    "map_folding_share",
    "resample_labels",
    "sample_labels",
    "smooth_labels",
]

OUTSIDE_ATLAS = 0

_LabelT = TypeVar("_LabelT", bound=np.integer)

_VOTE_REACH_SIGMAS = 4
_VOTE_REACH_MARGIN = 2


def resample_labels(
    atlas_labels: NDArray[np.integer], transform: sitk.Transform, shape: tuple[int, int]
) -> NDArray[np.uint32]:
    """Resample atlas labels onto the section grid, once, by nearest neighbour.

    Args:
        atlas_labels: Atlas label slice.
        transform: Section point -> atlas point.
        shape: Shape of the section image.

    Returns:
        The label of the atlas pixel nearest to where each section pixel is
        sent, ``OUTSIDE_ATLAS`` where that lies outside the atlas slice.
    """
    resampled = sitk.Resample(
        sitk.GetImageFromArray(atlas_labels.astype(np.uint32)),
        _grid(shape),
        transform,
        sitk.sitkNearestNeighbor,
        OUTSIDE_ATLAS,
        sitk.sitkUInt32,
    )
    return sitk.GetArrayFromImage(resampled)


def smooth_labels(labels: NDArray[_LabelT], sigma: float) -> NDArray[_LabelT]:
    """Give each pixel the label with the largest Gaussian-weighted vote around it.

    Every id present votes with its own mask blurred by ``sigma``, and each
    pixel takes the id whose vote is largest there; of two ids with equal
    votes the lower one wins. This rounds the one-pixel steps a
    nearest-neighbour resample leaves along region boundaries. The result
    holds only ids of the input, the background id among them.

    Args:
        labels: Label image.
        sigma: Width of the vote in pixels. Zero or less returns a copy of
            ``labels``.

    Returns:
        The voted label image, of the dtype of ``labels``.
    """
    if sigma <= 0:
        return labels.copy()
    ids, position = np.unique(labels, return_inverse=True)
    boxes = ndi.find_objects(position.reshape(labels.shape) + 1)
    reach = int(_VOTE_REACH_SIGMAS * sigma) + _VOTE_REACH_MARGIN
    height, width = labels.shape

    best = np.full(labels.shape, -1.0, np.float32)
    voted = np.zeros_like(labels)
    for label_id, box in zip(ids, boxes, strict=True):
        # The vote is blurred inside this window only, so the window is part of the result: the
        # blur mirrors the mask at the window's edges.
        window = (
            slice(max(box[0].start - reach, 0), min(box[0].stop + reach, height)),
            slice(max(box[1].start - reach, 0), min(box[1].stop + reach, width)),
        )
        vote = cv2.GaussianBlur((labels[window] == label_id).astype(np.float32), (0, 0), sigma)
        wins = vote > best[window]
        best[window][wins] = vote[wins]
        voted[window][wins] = label_id
    return voted


def dense_map(transform: sitk.Transform, shape: tuple[int, int]) -> NDArray[np.float32]:
    """Tabulate a transform: the atlas position every section pixel is sent to.

    Args:
        transform: Section point -> atlas point.
        shape: Shape of the section image.

    Returns:
        Array of shape (height, width, 2) holding the atlas x and y of each
        section pixel.
    """
    displacement = displacement_field(transform, shape)
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]]
    return np.stack([x + displacement[..., 0], y + displacement[..., 1]], axis=-1).astype(
        np.float32
    )


def displacement_field(transform: sitk.Transform, shape: tuple[int, int]) -> NDArray[np.float64]:
    """Tabulate a transform as shifts: atlas position minus section position, per section pixel.

    The shifts are in double precision, as the transform computes them;
    `dense_map` holds the positions themselves, rounded to single
    precision for an image remap.

    Args:
        transform: Section point -> atlas point.
        shape: Shape of the section image.

    Returns:
        Array of shape (height, width, 2) holding the x and y shift of each
        section pixel, in pixels.
    """
    grid = _grid(shape)
    field = sitk.TransformToDisplacementField(
        transform,
        sitk.sitkVectorFloat64,
        grid.GetSize(),
        grid.GetOrigin(),
        grid.GetSpacing(),
        grid.GetDirection(),
    )
    return sitk.GetArrayFromImage(field)


def sample_labels(
    atlas_labels: NDArray[_LabelT], positions: NDArray[np.floating]
) -> NDArray[_LabelT]:
    """Look up atlas labels at the atlas positions of a dense map.

    The lookup is an integer index into ``atlas_labels``. An image remap would
    pass the ids through 32-bit floats, which hold integers exactly only up to
    2**24, and atlas structure ids run far above that.

    Args:
        atlas_labels: Atlas label slice.
        positions: Atlas x and y of each section pixel, of shape
            (height, width, 2), as `dense_map` returns.

    Returns:
        The label at the atlas pixel nearest to each position, of the dtype of
        ``atlas_labels``; ``OUTSIDE_ATLAS`` for positions outside the atlas
        slice.

    Raises:
        ValueError: If ``positions`` is not of shape (height, width, 2).
    """
    require_map(positions)
    x = np.rint(positions[..., 0]).astype(np.int64)
    y = np.rint(positions[..., 1]).astype(np.int64)
    height, width = atlas_labels.shape
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    sampled = np.full(positions.shape[:2], OUTSIDE_ATLAS, atlas_labels.dtype)
    sampled[inside] = atlas_labels[y[inside], x[inside]]
    return sampled


def folding_share(
    transform: sitk.Transform, shape: tuple[int, int], mask: BoolImage | None = None
) -> float:
    """Return the share of section pixels at which a transform folds the section over itself.

    A transform folds where the determinant of its Jacobian is zero or
    negative: neighbouring section pixels are sent to atlas positions in
    reversed order, so a stretch of the atlas is laid down more than once. A
    pixel at which the determinant is not a number counts as folded.

    Args:
        transform: Section point -> atlas point.
        shape: Shape of the section image.
        mask: Pixels to measure over; the whole image when omitted.

    Returns:
        The share, between 0 and 1.

    Raises:
        ValueError: If ``mask`` is given and does not have the shape of the
            image or is empty.
    """
    field = sitk.GetImageFromArray(displacement_field(transform, shape), isVector=True)
    determinant = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(field))
    return _folded_share(determinant, mask)


def map_folding_share(positions: NDArray[np.floating], mask: BoolImage | None = None) -> float:
    """Return the share of section pixels at which a dense map folds the section over itself.

    The measure of `folding_share` for a map that no transform stands
    behind, such as one corrected pixel by pixel. The Jacobian is taken from
    the differences between neighbouring pixels of the map: central ones
    inside the image, one-sided ones on its edge. A pixel at which the
    determinant is not a number counts as folded.

    Args:
        positions: Atlas x and y of each section pixel, of shape
            (height, width, 2), as `dense_map` returns.
        mask: Pixels to measure over; the whole image when omitted.

    Returns:
        The share, between 0 and 1.

    Raises:
        ValueError: If ``positions`` is not of shape (height, width, 2) with
            at least two pixels a side, or ``mask`` is given and does not
            have the shape of the image or is empty.
    """
    require_map(positions)
    if min(positions.shape[:2]) < 2:
        raise ValueError(
            f"folding needs a dense map of at least two pixels a side, got {positions.shape[:2]}"
        )
    x_along_y, x_along_x = np.gradient(positions[..., 0].astype(np.float64))
    y_along_y, y_along_x = np.gradient(positions[..., 1].astype(np.float64))
    determinant = np.asarray(x_along_x * y_along_y - x_along_y * y_along_x, dtype=np.float64)
    return _folded_share(determinant, mask)


def _folded_share(determinant: NDArray[np.floating], mask: BoolImage | None) -> float:
    """Return the share of the pixels, or of the masked ones, at which a determinant folds."""
    # Written as a negation so that a determinant that is not a number counts as folded.
    folded = ~(determinant > 0)
    if mask is None:
        return float(folded.mean())
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != folded.shape:
        raise ValueError(
            f"the mask to measure folding in has shape {mask.shape} but the image has shape "
            f"{folded.shape}"
        )
    if not mask.any():
        raise ValueError("the mask to measure folding in is empty")
    return float(folded[mask].mean())


def require_map(positions: NDArray) -> None:
    """Refuse an array that is not laid out as a dense map.

    Raises:
        ValueError: If ``positions`` is not of shape (height, width, 2).
    """
    if positions.ndim != 3 or positions.shape[2] != 2:
        raise ValueError(f"the dense map must have shape (height, width, 2), got {positions.shape}")


def _grid(shape: tuple[int, int]) -> sitk.Image:
    """Return an image with the section's pixel grid, for filters that take geometry from one."""
    return sitk.Image(int(shape[1]), int(shape[0]), sitk.sitkUInt8)
