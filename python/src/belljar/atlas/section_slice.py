"""The atlas slice an alignment states for its section, as a registration takes it.

An alignment names a plane through the atlas and what of it the section
shows. The slice is cut in four steps, in this order:

    hemisphere  The whole atlas, or its left half.
    plane       The reference and the annotation along the plane the position
                and the angles state, in the tilt model the alignment names.
    stretch     The reference slice onto the full grey range by its own
                brightest and darkest tissue.
    region      Everything outside the cerebrum, or inside it, erased from
                both when the alignment restricts the section to one of them.

The stretch comes before the region mask: the range is that of the whole
slice, whichever part of it the section shows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from belljar.atlas.intensity import rescale_slice
from belljar.atlas.slicer import slice_atlas_and_annotation, slice_atlas_and_annotation_linear
from belljar.atlas.structures import mask_slice_by_region

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from belljar.atlas.source import AtlasSource
    from belljar.types import SliceAlignment

__all__ = ["HEMISPHERES", "REGIONS", "AtlasSlice", "slice_for_alignment"]

HEMISPHERES = ("W", "L")
"""The hemispheres an alignment can name: the whole brain, or its left half."""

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
    """

    reference: NDArray[np.uint8]
    labels: NDArray[np.uint32]


def slice_for_alignment(
    atlas: AtlasSource,
    alignment: SliceAlignment,
    cerebrum_parent_ids: Sequence[str] | None = None,
) -> AtlasSlice:
    """Cut the atlas slice an alignment states.

    The volumes are read through ``atlas.get_hemisphere`` and sliced as they
    are, so of memory-mapped volumes only the voxels near the plane are read.
    Under the rotation model the position is rounded to a whole plane.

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
            linear tilt model, which has none.
    """
    name = alignment.section_name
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
    reference, annotation = atlas.get_hemisphere(alignment.hemisphere)

    if alignment.tilt_model == "rotation":
        reference_slice, labels = slice_atlas_and_annotation(
            reference,
            annotation,
            int(round(alignment.ap_position)),
            alignment.x_angle,
            alignment.y_angle,
            alignment.z_angle,
        )
    elif alignment.tilt_model == "linear":
        if alignment.z_angle != 0:
            raise ValueError(
                f"the alignment of {name} is stated in the linear tilt model, which has no "
                f"in-plane rotation, with a z_angle of {alignment.z_angle}"
            )
        reference_slice, labels = slice_atlas_and_annotation_linear(
            reference, annotation, alignment.ap_position, alignment.x_angle, alignment.y_angle
        )
    else:
        raise ValueError(
            f"the alignment of {name} names the tilt model {alignment.tilt_model!r}; "
            "the tilt models are rotation, linear"
        )

    reference_slice = rescale_slice(reference_slice)
    labels = np.asarray(labels, dtype=np.uint32)
    if alignment.region != _WHOLE_SLICE:
        reference_slice, labels = mask_slice_by_region(
            reference_slice,
            labels,
            atlas.structure_map,
            alignment.region,
            None if cerebrum_parent_ids is None else list(cerebrum_parent_ids),
        )
    return AtlasSlice(reference=reference_slice, labels=labels)
