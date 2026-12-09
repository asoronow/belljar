"""A reference image painted from atlas labels, one slice at a time.

An atlas that has labels and no Nissl image gets one from its labels: every
structure is filled with the mean intensity that structure has in the adult
Nissl reference, and the steps between structures are blurred slightly. The
intensities are a data file of the package, measured on the Blue Brain
averaged Nissl over the 2022 Allen CCFv3 annotation, on its 8-bit scale. The
text file beside the data file credits the two and states the method.

The painting needs the labels of a slice and the structures of its atlas,
never a volume.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

__all__ = ["BLUR_SIGMA_UM", "paint_reference", "structure_intensities"]

BLUR_SIGMA_UM = 15.0
"""Width in micrometres of the Gaussian that blurs the painted slice."""

_INTENSITIES = "data/allen_ccfv3_2022_nissl_by_structure.json"


@lru_cache(maxsize=1)
def structure_intensities() -> Mapping[int, float]:
    """The mean adult Nissl intensity of every structure that has one, by structure id."""
    text = resources.files("belljar.atlas").joinpath(_INTENSITIES).read_text(encoding="utf-8")
    return MappingProxyType(
        {int(structure_id): float(mean) for structure_id, mean in json.loads(text).items()}
    )


@lru_cache(maxsize=1)
def _median_intensity() -> float:
    return float(np.median(list(structure_intensities().values())))


def paint_reference(
    labels: NDArray[np.integer], structure_map: Mapping[int, Mapping[str, Any]], pixel_um: float
) -> NDArray[np.float32]:
    """Paint the reference slice that goes with a label slice.

    Every pixel takes the intensity of its structure. A structure without
    one takes that of its nearest ancestor that has one, along the
    ``id_path`` of its entry in ``structure_map``, and the median of all the
    intensities when no ancestor has one or the atlas does not name the
    structure. The slice is then blurred with a Gaussian of
    ``BLUR_SIGMA_UM`` micrometres, as wide in the brain whatever the size of
    a pixel. Pixels labelled 0 are 0 before and after the blur.

    Args:
        labels: Label slice: the structure id of every pixel, 0 outside the
            brain.
        structure_map: Structure id -> entry with ``id_path``, of the atlas
            the labels are from.
        pixel_um: Size of a pixel of ``labels``, in micrometres.

    Returns:
        The painted slice, of the shape of ``labels``, on the scale of the
        intensities; :func:`belljar.atlas.intensity.rescale_slice` stretches
        it as it does any other reference slice.
    """
    present, position = np.unique(labels, return_inverse=True)
    values = np.array(
        [_intensity(structure_id, structure_map) for structure_id in present.tolist()],
        dtype=np.float32,
    )
    flat = values[position.reshape(labels.shape)]
    blurred = cv2.GaussianBlur(flat, (0, 0), BLUR_SIGMA_UM / pixel_um)
    painted = np.asarray(blurred, dtype=np.float32)
    painted[labels == 0] = 0
    return painted


def _intensity(structure_id: int, structure_map: Mapping[int, Mapping[str, Any]]) -> float:
    if structure_id == 0:
        return 0.0
    intensities = structure_intensities()
    entry = structure_map.get(structure_id)
    lineage = [structure_id]
    if entry is not None:
        lineage += [int(part) for part in reversed(str(entry["id_path"]).split("/")) if part]
    for candidate in lineage:
        if candidate in intensities:
            return intensities[candidate]
    return _median_intensity()
