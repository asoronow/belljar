"""Cells of one channel that have a cell of another channel on them.

A cell is the box a detector drew around it, ``[x1, y1, x2, y2]`` in pixels
of the image, and its centre is the middle of that box. Three rules say when
a cell of channel A and a cell of channel B are the same cell:

- ``centroid_distance``: their centres are no further apart than the
  threshold, in micrometres.
- ``centroid_in_box``: the centre of either lies in or on the box of the
  other. No threshold.
- ``iou``: the overlap of their boxes over the area both cover is above the
  threshold, with the corner pixels of a box counted as part of it.

None of the rules pairs the cells off: a cell of A is colocalized as soon as
one cell of B fits the rule, and a cell of B may do that for several cells
of A.
"""

from __future__ import annotations

from itertools import chain
from typing import TYPE_CHECKING

import numpy as np

# KDTree is cKDTree under the name SciPy ships type information for.
from scipy.spatial import KDTree

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from belljar.pipeline.params import ColocalizationMethod

    Boxes = NDArray[np.float64]

__all__ = ["as_boxes", "colocalized"]


def as_boxes(boxes: Sequence[Sequence[float]]) -> Boxes:
    """Return the boxes of a detection result as an array of shape (cells, 4)."""
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def colocalized(
    boxes_a: Boxes,
    boxes_b: Boxes,
    method: ColocalizationMethod,
    threshold: float | None,
    pixel_size_um: float,
) -> NDArray[np.bool_]:
    """Tell which cells of channel A have at least one cell of channel B on them.

    Args:
        boxes_a: Boxes of the cells of channel A, shape (cells, 4), in pixels.
        boxes_b: Boxes of the cells of channel B, on the same image.
        method: The rule, as the module describes it.
        threshold: Micrometres for ``centroid_distance``, a share of 0 to 1
            for ``iou``; not read for ``centroid_in_box``.
        pixel_size_um: Size of a pixel of the image in micrometres.

    Returns:
        One truth value per cell of channel A.

    Raises:
        ValueError: If a rule that needs a threshold is given none.
    """
    found = np.zeros(len(boxes_a), dtype=np.bool_)
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return found
    if method == "centroid_in_box":
        box, centre = _centres_near_boxes(boxes_a, _centres(boxes_b), _half_sides(boxes_a))
        found[box[_inside(_centres(boxes_b)[centre], boxes_a[box])]] = True
        box, centre = _centres_near_boxes(boxes_b, _centres(boxes_a), _half_sides(boxes_b))
        found[centre[_inside(_centres(boxes_a)[centre], boxes_b[box])]] = True
        return found
    if threshold is None:
        raise ValueError(f"{method} needs a threshold")
    if method == "centroid_distance":
        nearest, _ = KDTree(_centres(boxes_b) * pixel_size_um).query(
            _centres(boxes_a) * pixel_size_um, k=1
        )
        return np.asarray(nearest) <= threshold
    # Two boxes whose overlap is above the threshold have centres closer, along each
    # axis, than half the longer side of either times (1 + 1 / threshold).
    reach = _half_sides(boxes_a, corner_pixels=1.0) * (1.0 + 1.0 / threshold)
    box, other = _centres_near_boxes(boxes_a, _centres(boxes_b), reach)
    found[box[_iou(boxes_a[box], boxes_b[other]) > threshold]] = True
    return found


def _centres(boxes: Boxes) -> NDArray[np.float64]:
    return (boxes[:, :2] + boxes[:, 2:]) / 2.0


def _half_sides(boxes: Boxes, corner_pixels: float = 0.0) -> NDArray[np.float64]:
    """Half the longer side of each box."""
    return (boxes[:, 2:] - boxes[:, :2] + corner_pixels).max(axis=1) / 2.0


def _centres_near_boxes(
    boxes: Boxes, centres: NDArray[np.float64], reach: NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Pair each box with the centres no further from its own, along each axis, than its reach.

    Returns:
        Index of the box and index of the centre of every pair.
    """
    # The reach is widened by a hair so that rounding leaves out no pair; the caller
    # applies its own rule to the pairs.
    near = KDTree(centres).query_ball_point(
        _centres(boxes), r=np.maximum(reach, 0.0) * (1.0 + 1e-9) + 1e-9, p=np.inf
    )
    per_box = np.fromiter((len(indices) for indices in near), dtype=np.intp, count=len(boxes))
    box = np.repeat(np.arange(len(boxes), dtype=np.intp), per_box)
    centre = np.fromiter(chain.from_iterable(near), dtype=np.intp, count=int(per_box.sum()))
    return box, centre


def _inside(points: NDArray[np.float64], boxes: Boxes) -> NDArray[np.bool_]:
    """Whether each point lies in or on the box of the same row."""
    return np.all((points >= boxes[:, :2]) & (points <= boxes[:, 2:]), axis=1)


def _iou(boxes_a: Boxes, boxes_b: Boxes) -> NDArray[np.float64]:
    """Intersection over union of the boxes row by row, corner pixels included."""
    overlap = np.clip(
        np.minimum(boxes_a[:, 2:], boxes_b[:, 2:])
        - np.maximum(boxes_a[:, :2], boxes_b[:, :2])
        + 1.0,
        0.0,
        None,
    ).prod(axis=1)
    area_a = (boxes_a[:, 2:] - boxes_a[:, :2] + 1.0).prod(axis=1)
    area_b = (boxes_b[:, 2:] - boxes_b[:, :2] + 1.0).prod(axis=1)
    return overlap / (area_a + area_b - overlap)
