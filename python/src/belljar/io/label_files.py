"""The label map of a section as a file: a tiled, compressed TIFF that states its own geometry.

File
----
One image of unsigned 32-bit integers, one atlas structure id per pixel of
the section image. Structure ids reach above 2**31, so no narrower or signed
type holds them. The image is stored in tiles of 512 pixels, each compressed
with Deflate, which every TIFF reader decodes; a window of the map is read
without the rest.

When the size of a pixel is known, the resolution tags state it, in pixels
per centimetre.

The image description tag holds a JSON object::

    {"format": "belljar-labels", "schema": 1,
     "atlas": {"name": "allen_ccfv3_2022_10um", "version": null},
     "source": {"width": 12000, "height": 9000},
     "hemisphere": "W",
     "pixel_size_um": 0.65}

``atlas`` names the atlas the ids are of and the version its distributor
gives it, null when it states none. ``source`` is the size of the section
image the labels were made for. ``hemisphere`` is ``"W"`` for a whole brain
and ``"L"`` for a left half. ``pixel_size_um`` is null when the size of a
pixel was not given. ``schema`` is raised when a key changes its meaning or
goes away.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import tifffile

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

__all__ = [
    "LABEL_FILE_EXTENSION",
    "LABEL_FORMAT",
    "LABEL_SCHEMA",
    "LabelDescription",
    "encode_label_file",
    "read_label_description",
    "read_labels",
]

LABEL_FORMAT = "belljar-labels"
LABEL_SCHEMA = 1
LABEL_FILE_EXTENSION = "tif"

_TILE = 512
_UM_PER_CM = 10_000.0


@dataclass(frozen=True)
class LabelDescription:
    """What a label file says of itself.

    Attributes:
        atlas_name: Name of the atlas the structure ids are of.
        atlas_version: The version its distributor gives the atlas, None
            when it states none.
        source_width: Width in pixels of the section image.
        source_height: Height in pixels of the section image.
        hemisphere: ``"W"`` for a whole brain, ``"L"`` for a left half.
        pixel_size_um: Size of a pixel in micrometres, None when not given.
        schema: Version of the description.
    """

    atlas_name: str
    atlas_version: str | None
    source_width: int
    source_height: int
    hemisphere: str
    pixel_size_um: float | None = None
    schema: int = LABEL_SCHEMA

    def to_json(self) -> str:
        return json.dumps(
            {
                "format": LABEL_FORMAT,
                "schema": self.schema,
                "atlas": {"name": self.atlas_name, "version": self.atlas_version},
                "source": {"width": self.source_width, "height": self.source_height},
                "hemisphere": self.hemisphere,
                "pixel_size_um": self.pixel_size_um,
            },
            allow_nan=False,
        )


def encode_label_file(labels: NDArray[np.uint32], description: LabelDescription) -> bytes:
    """The bytes of the label file of a section.

    Args:
        labels: One structure id per pixel.
        description: What the file says of itself.

    Raises:
        ValueError: If ``labels`` is not a 2-D array of unsigned 32-bit
            integers: converting another type here could change an id
            unseen.
    """
    if labels.ndim != 2 or labels.dtype != np.uint32:
        raise ValueError(
            f"a label file holds a 2-D array of uint32, not one of {labels.dtype} with shape "
            f"{labels.shape}"
        )
    geometry: dict[str, Any] = {}
    if description.pixel_size_um is not None:
        per_cm = _UM_PER_CM / description.pixel_size_um
        geometry = {"resolution": (per_cm, per_cm), "resolutionunit": "CENTIMETER"}
    packed = io.BytesIO()
    tifffile.imwrite(
        packed,
        labels,
        tile=(_TILE, _TILE),
        compression="zlib",
        photometric="minisblack",
        description=description.to_json(),
        metadata=None,
        **geometry,
    )
    return packed.getvalue()


def read_labels(path: Path) -> NDArray[np.uint32]:
    """The structure ids of a label file.

    Raises:
        ValueError: If the file is not a 2-D image of unsigned 32-bit
            integers, or cannot be decoded as a TIFF.
        OSError: If the file cannot be read.
    """
    try:
        labels = tifffile.imread(path)
    except tifffile.TiffFileError as error:
        raise ValueError(f"{path.name} could not be read as a TIFF: {error}") from error
    if labels.ndim != 2 or labels.dtype != np.uint32:
        raise ValueError(
            f"{path.name} is not a label file: it holds an image of {labels.dtype} with shape "
            f"{labels.shape}, where a 2-D image of uint32 structure ids is expected"
        )
    return labels


def read_label_description(path: Path) -> LabelDescription | None:
    """What a label file says of itself, without decoding its image.

    Returns:
        The description, or None for a TIFF that carries none of this
        format.

    Raises:
        ValueError: If the file cannot be read as a TIFF, or its
            description is of this format and lacks what the schema holds.
        OSError: If the file cannot be read.
    """
    try:
        with tifffile.TiffFile(path) as file:
            text = file.pages.first.description
    except tifffile.TiffFileError as error:
        raise ValueError(f"{path.name} could not be read as a TIFF: {error}") from error
    try:
        stated = json.loads(text)
    except ValueError:
        return None
    if not isinstance(stated, dict) or stated.get("format") != LABEL_FORMAT:
        return None
    try:
        pixel_size_um = stated["pixel_size_um"]
        version = stated["atlas"]["version"]
        return LabelDescription(
            atlas_name=str(stated["atlas"]["name"]),
            atlas_version=None if version is None else str(version),
            source_width=int(stated["source"]["width"]),
            source_height=int(stated["source"]["height"]),
            hemisphere=str(stated["hemisphere"]),
            pixel_size_um=None if pixel_size_um is None else float(pixel_size_um),
            schema=int(stated["schema"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"the description of {path.name} lacks what a label file states: "
            f"{type(error).__name__}: {error}"
        ) from error
