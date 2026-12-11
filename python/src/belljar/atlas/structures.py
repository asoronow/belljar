"""Brain region hierarchy, masking, and visualization utilities.

Extracted from slice_atlas.py — handles structure maps, region masking,
and annotation outline drawing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from belljar.atlas.source import id_path

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


def mask_slice_by_region(
    atlas_slice: NDArray,
    annotation_slice: NDArray,
    structure_map: dict,
    region: str,
    cerebrum_parent_ids: Sequence[str],
) -> tuple[NDArray, NDArray]:
    """Mask a slice to include only cerebrum or non-cerebrum regions.

    Args:
        atlas_slice: 2D atlas image (uint8).
        annotation_slice: 2D annotation image (uint32 region IDs).
        structure_map: Dict mapping region_id -> {name, acronym, color, id_path}.
        region: "C" for cerebrum only, "NC" for non-cerebrum.
        cerebrum_parent_ids: Ids of the structures whose descendants make up the cerebrum.

    Returns:
        Tuple of (masked_atlas, masked_annotation).

    Raises:
        ValueError: If no structure of the map lies under a cerebrum parent.
    """
    parents = {int(parent) for parent in cerebrum_parent_ids}
    cerebrum_ids = set()
    non_cerebrum_ids = set()
    for region_id, info in structure_map.items():
        if parents.intersection(id_path(info)):
            cerebrum_ids.add(region_id)
        else:
            non_cerebrum_ids.add(region_id)

    if not cerebrum_ids:
        raise ValueError(
            "This atlas does not name the cerebrum, so a section cannot be marked "
            "Cortex only or No cortex with it."
        )

    keep_ids = cerebrum_ids if region == "C" else non_cerebrum_ids

    keep_mask = np.isin(annotation_slice, list(keep_ids))
    masked_atlas = np.where(keep_mask, atlas_slice, 0).astype(np.uint8)
    masked_annotation = np.where(keep_mask, annotation_slice, 0).astype(np.uint32)

    return masked_atlas, masked_annotation
