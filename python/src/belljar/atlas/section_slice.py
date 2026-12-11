"""The atlas slice an alignment states for its section, as a registration takes it.

An alignment names a plane through the atlas and what of it the section
shows. The slice is cut in four steps, in this order:

    hemisphere  The whole atlas, or the half on the left or on the right of a
                slice as it is shown.
    plane       The reference and the annotation along the plane the position
                and the angles state, in the tilt model the alignment names.
                A painted reference is painted from the labels of the plane.
    stretch     The reference slice onto the full grey range by its own
                brightest and darkest tissue.
    region      Everything outside the cerebrum, or inside it, erased from
                both when the alignment restricts the section to one of them.

The slice also says on which side of the atlas each of its pixels lies, as
:mod:`belljar.atlas.sides` tells the sides apart: the side of the column of
the volume the pixel was read from, whatever the region.

The stretch comes before the region mask: the range is that of the whole
slice, whichever part of it the section shows.

A slice with no atlas in it is refused, so that nothing is registered against
an empty image: a position that is not a number or lies outside the atlas, a
plane that misses the brain, and a region the plane does not cross.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from belljar.atlas.intensity import rescale_slice
from belljar.atlas.painted_reference import paint_reference
from belljar.atlas.slicer import slice_3d_volume, slice_3d_volume_linear
from belljar.atlas.structures import mask_slice_by_region

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from belljar.atlas.source import AtlasSource
    from belljar.types import SliceAlignment

__all__ = ["HEMISPHERES", "REGIONS", "AtlasSlice", "slice_for_alignment"]

HEMISPHERES = ("W", "L", "R")
"""What an alignment can name: the whole slice, the half on its left, or the half on its right.

Left and right are those of the slice as it is shown, as
:mod:`belljar.atlas.sides` tells them apart.
"""

REGIONS = ("A", "C", "NC")
"""The regions an alignment can name: all of the slice, the cerebrum, or all but the cerebrum."""

_WHOLE_SLICE = "A"


@dataclass(frozen=True, eq=False)
class AtlasSlice:
    """The atlas along the plane of one section.

    Attributes:
        reference: 8-bit reference slice, stretched to its own range.
        labels: Structure id of every pixel of ``reference``; zero outside
            the brain and outside the region the alignment names.
        pixel_um: Size of a pixel of the slice, in micrometres.
        sides: The side of the atlas every pixel of ``reference`` lies on,
            as :mod:`belljar.io.label_files` names the sides; unknown where
            the plane leaves the volume.
    """

    reference: NDArray[np.uint8]
    labels: NDArray[np.uint32]
    pixel_um: float
    sides: NDArray[np.uint8]


def slice_for_alignment(
    atlas: AtlasSource,
    alignment: SliceAlignment,
    cerebrum_parent_ids: Sequence[str] | None = None,
) -> AtlasSlice:
    """Cut the atlas slice an alignment states.

    The volumes are sliced as they are, so of memory-mapped volumes only the
    voxels near the plane are read. Under the rotation model the position is
    rounded to a whole plane. The position counts the planes of ``atlas``,
    whatever the size of its voxels.

    Args:
        atlas: The atlas the alignment was made against.
        alignment: The position, the angles, the tilt model they are stated
            in, the hemisphere and the region.
        cerebrum_parent_ids: Structure ids whose descendants make up the
            cerebrum, read when the alignment names a region; the defaults of
            :func:`belljar.atlas.structures.mask_slice_by_region` when
            omitted.

    Returns:
        The reference slice and its labels.

    Raises:
        ValueError: If the alignment names a hemisphere, a region or a tilt
            model that does not exist, or an in-plane rotation under the
            linear tilt model, which has none; if its position or an angle is
            not a finite number; if its position lies outside
            ``atlas.ap_range`` under the rotation model; or if the slice
            holds no labelled pixel,
            before or after the region is cut out; or if it names a region
            and the atlas has no structure of the cerebrum. The message names the
            position and the range of the atlas.
    """
    name = alignment.section_name
    first_plane, last_plane = atlas.ap_range
    position = (
        f"the position {alignment.ap_position} of {name} in an atlas whose planes run from "
        f"{first_plane} to {last_plane}"
    )
    if not math.isfinite(alignment.ap_position):
        raise ValueError(f"{position} is not a finite number")
    angles = (alignment.x_angle, alignment.y_angle, alignment.z_angle)
    if not all(math.isfinite(angle) for angle in angles):
        raise ValueError(f"the angles {angles} of the alignment of {name} are not finite numbers")
    if alignment.hemisphere not in HEMISPHERES:
        raise ValueError(
            f"the alignment of {name} names the hemisphere {alignment.hemisphere!r}; "
            f"the hemispheres are {', '.join(HEMISPHERES)}"
        )
    if alignment.region not in REGIONS:
        raise ValueError(
            f"the alignment of {name} names the region {alignment.region!r}; "
            f"the regions are {', '.join(REGIONS)}"
        )
    if alignment.tilt_model == "rotation":
        # The rotation slicer reads a position outside the volume at its nearest plane, which
        # would hand back the end of the brain for a section that is not in it.
        if not first_plane <= alignment.ap_position <= last_plane:
            raise ValueError(f"{position} lies outside the atlas")
    elif alignment.tilt_model == "linear":
        if alignment.z_angle != 0:
            raise ValueError(
                f"the alignment of {name} is stated in the linear tilt model, which has no "
                f"in-plane rotation, with a z_angle of {alignment.z_angle}"
            )
    else:
        raise ValueError(
            f"the alignment of {name} names the tilt model {alignment.tilt_model!r}; "
            "the tilt models are rotation, linear"
        )

    # The annotation is read at the nearest voxel and the reference between voxels.
    annotation = atlas.hemisphere_annotation(alignment.hemisphere)
    labels = np.asarray(_cut(annotation, alignment, order=0), dtype=np.uint32)
    if not labels.any():
        raise ValueError(
            f"{position}, with the angles {alignment.x_angle} and {alignment.y_angle} in the "
            f"{alignment.tilt_model} tilt model, gives a slice that misses the brain: it holds "
            "no labelled pixel"
        )
    pixel_um = float(atlas.resolution[1])
    if atlas.paints_reference:
        reference_slice = paint_reference(labels, atlas.structure_map, pixel_um)
    else:
        reference_slice = _cut(atlas.get_hemisphere(alignment.hemisphere)[0], alignment, order=1)
    reference_slice = rescale_slice(reference_slice)
    if alignment.region != _WHOLE_SLICE:
        reference_slice, labels = mask_slice_by_region(
            reference_slice,
            labels,
            atlas.structure_map,
            alignment.region,
            None if cerebrum_parent_ids is None else list(cerebrum_parent_ids),
        )
        if not labels.any():
            raise ValueError(
                f"{position} gives a slice with no structure of the region "
                f"{alignment.region!r}: it holds no labelled pixel"
            )
    # A view that repeats the side of each column over the volume, and takes no memory.
    side_volume = np.broadcast_to(atlas.hemisphere_sides(alignment.hemisphere), annotation.shape)
    sides = np.asarray(_cut(side_volume, alignment, order=0), dtype=np.uint8)
    return AtlasSlice(reference=reference_slice, labels=labels, pixel_um=pixel_um, sides=sides)


def _cut(volume: NDArray, alignment: SliceAlignment, *, order: int) -> NDArray:
    """Slice a volume along the plane of an alignment whose tilt model has been checked.

    Args:
        volume: The volume.
        alignment: The plane.
        order: Interpolation order of the rotation model; the linear model
            reads the nearest plane whatever it is.
    """
    if alignment.tilt_model == "rotation":
        return slice_3d_volume(
            volume,
            int(round(alignment.ap_position)),
            alignment.x_angle,
            alignment.y_angle,
            alignment.z_angle,
            order=order,
        )
    return slice_3d_volume_linear(
        volume, alignment.ap_position, alignment.x_angle, alignment.y_angle
    )
