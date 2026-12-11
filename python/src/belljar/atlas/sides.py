"""The two sides of an atlas: which is which, and where the plane between them lies.

Left and right are those of the image, not of the animal. The volumes of an
atlas have the medial-lateral axis last, and a coronal slice is shown with
its low columns on the left: the left side is the one of the low columns and
the right side the one of the high columns. A section registered to a slice
has, at each of its pixels, the side of the place in the slice the pixel
maps to, so the sides of a section meet where the plane between the sides
of the atlas falls in its image, wherever in the image that is.

Which side is the left of the animal depends on how the section was mounted
and imaged, which neither the atlas nor the image tells.

The plane between the sides is the one the annotation is its own mirror
image about, as `mirror_plane` finds it. A column the plane runs through the
middle of is on the left.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from belljar.io.label_files import LEFT_SIDE, RIGHT_SIDE

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["mirror_plane", "side_of_columns", "side_of_half"]

_PLANES_READ = 9
_REACH = 0.03
_MIN_AGREEMENT = 0.5


def mirror_plane(annotation: NDArray[np.integer], labelled_planes: tuple[int, int]) -> float:
    """Find where the plane between the two sides of an annotation lies.

    The plane is looked for among the planes that lie on the edge of a column
    or through the middle of one, up to ``_REACH`` of the width to either
    side of the middle of the volume, on a few coronal planes spread over
    the brain. The plane taken is the one about which most labelled voxels
    have a voxel of the same label on the other side, the nearer to the
    middle of two that are as good. An annotation that names its two sides
    apart, or holds one side alone, mirrors onto itself nowhere: where fewer
    than ``_MIN_AGREEMENT`` of the labelled voxels agree about the best
    plane, the plane is the middle of the volume.

    Args:
        annotation: The structure id of every voxel, the medial-lateral axis
            last.
        labelled_planes: The first and the last coronal plane that hold a
            label.

    Returns:
        The plane, in columns: a column ``i`` reaches from ``i`` to
        ``i + 1``, and the middle of a volume ``n`` wide is ``n / 2``. A
        multiple of a half.
    """
    width = annotation.shape[2]
    first, last = labelled_planes
    read = np.unique(np.linspace(first, last, _PLANES_READ + 2)[1:-1].round().astype(int))
    planes = np.stack([np.asarray(annotation[plane]) for plane in read])
    labelled = int(np.count_nonzero(planes))
    reach = max(2, round(width * _REACH))
    best_plane, best_agreeing = width / 2, -1
    # From the middle outwards, so that of two planes as good the nearer is kept.
    for step in sorted(range(-2 * reach, 2 * reach + 1), key=abs):
        doubled = width + step
        low, high = max(0, doubled - width), min(width, doubled)
        if high - low < 2:
            continue
        # Column i mirrors onto column doubled - 1 - i, which turns low..high around.
        kept = planes[:, :, low:high]
        agreeing = int(np.count_nonzero((kept == kept[:, :, ::-1]) & (kept != 0)))
        if agreeing > best_agreeing:
            best_plane, best_agreeing = doubled / 2, agreeing
    if labelled == 0 or best_agreeing < _MIN_AGREEMENT * labelled:
        return width / 2
    return best_plane


def side_of_columns(width: int, plane: float) -> NDArray[np.uint8]:
    """Return the side of each column of a volume ``width`` wide whose sides meet at ``plane``."""
    return np.where(np.arange(width) < plane, LEFT_SIDE, RIGHT_SIDE).astype(np.uint8)


def side_of_half(width: int, half: str) -> NDArray[np.uint8]:
    """Return the side of each of the ``width`` columns of the half ``"L"`` or ``"R"``."""
    return np.full(width, LEFT_SIDE if half == "L" else RIGHT_SIDE, dtype=np.uint8)
