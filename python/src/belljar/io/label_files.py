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

What is read
------------
A label file holds one image and nothing beside it, of two dimensions, one
unsigned 32-bit integer per pixel in either byte order, and of at most
500,000,000 pixels; this is checked from the tags, before a pixel is
decoded. Whatever else a file holds, and whatever goes wrong while it is
decoded, the reader raises ``ValueError`` naming the file.
"""

from __future__ import annotations

import io
import json
import math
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
_MAX_PIXELS = 500_000_000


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

    Raises:
        ValueError: If a value is not of the type its attribute states, a
            name is empty, a size is not at least 1, or the size of a pixel
            is not a finite length above zero.
    """

    atlas_name: str
    atlas_version: str | None
    source_width: int
    source_height: int
    hemisphere: str
    pixel_size_um: float | None = None
    schema: int = LABEL_SCHEMA

    def __post_init__(self) -> None:
        for name in ("atlas_name", "hemisphere"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} is {value!r}, where a name is expected")
        if self.atlas_version is not None and not isinstance(self.atlas_version, str):
            raise ValueError(f"atlas_version is {self.atlas_version!r}, where text is expected")
        for name in ("source_width", "source_height", "schema"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} is {value!r}, where a whole number from 1 is expected")
        size = self.pixel_size_um
        if size is not None and (
            type(size) not in (int, float) or not math.isfinite(size) or size <= 0
        ):
            raise ValueError(f"pixel_size_um is {size!r}, where a length above zero is expected")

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


class _NotALabelFile(ValueError):
    """What the tags of a file state is not the image of a label file."""


def read_labels(path: Path) -> NDArray[np.uint32]:
    """The structure ids of a label file.

    Raises:
        ValueError: If the file is not one image of two dimensions and
            unsigned 32-bit integers, holds more pixels than a label file
            may, or cannot be decoded.
        OSError: If the file cannot be read.
    """
    try:
        with tifffile.TiffFile(path) as file:
            page = _only_page(file, path.name)
            labels = page.asarray()
    except (OSError, _NotALabelFile):
        raise
    except Exception as error:
        raise ValueError(
            f"{path.name} could not be decoded as a label file: {type(error).__name__}: {error}"
        ) from error
    if labels.shape != page.shape or labels.dtype.kind != "u" or labels.dtype.itemsize != 4:
        raise ValueError(f"{path.name} did not decode to the image its tags state")
    return labels.astype(np.uint32, copy=False)


def read_label_description(path: Path) -> LabelDescription | None:
    """What a label file says of itself, without decoding its image.

    Returns:
        The description, or None for a TIFF that carries none of this
        format.

    Raises:
        ValueError: If the file cannot be read as a TIFF, or its
            description is of this format and is of another schema, lacks
            a key, or holds a value that is not of the type the key states.
        OSError: If the file cannot be read.
    """
    try:
        with tifffile.TiffFile(path) as file:
            text = file.pages.first.description
    except OSError:
        raise
    except Exception as error:
        raise ValueError(
            f"{path.name} could not be read as a TIFF: {type(error).__name__}: {error}"
        ) from error
    try:
        stated = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(stated, dict) or stated.get("format") != LABEL_FORMAT:
        return None
    if stated.get("schema") != LABEL_SCHEMA or type(stated.get("schema")) is not int:
        raise ValueError(
            f"{path.name} is a label file of schema {stated.get('schema')!r}; this version "
            f"reads schema {LABEL_SCHEMA}"
        )
    try:
        return LabelDescription(
            atlas_name=stated["atlas"]["name"],
            atlas_version=stated["atlas"]["version"],
            source_width=stated["source"]["width"],
            source_height=stated["source"]["height"],
            hemisphere=stated["hemisphere"],
            pixel_size_um=stated["pixel_size_um"],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"the description of {path.name} is not what a label file states: "
            f"{type(error).__name__}: {error}"
        ) from error


def _only_page(file: tifffile.TiffFile, name: str) -> tifffile.TiffPage:
    """The one image of a label file, checked by its tags alone."""
    if len(file.pages) != 1:
        raise _NotALabelFile(f"{name} is not a label file: it holds {len(file.pages)} images")
    page = file.pages.first
    dtype = page.dtype
    if (
        len(page.shape) != 2
        or page.samplesperpixel != 1
        or dtype is None
        or dtype.kind != "u"
        or dtype.itemsize != 4
    ):
        raise _NotALabelFile(
            f"{name} is not a label file: it holds an image of {dtype} with shape "
            f"{page.shape}, where a 2-D image of uint32 structure ids is expected"
        )
    if page.shape[0] * page.shape[1] > _MAX_PIXELS:
        raise _NotALabelFile(
            f"{name} states an image of {page.shape[1]} by {page.shape[0]} pixels; a label "
            f"file holds at most {_MAX_PIXELS}"
        )
    return page
