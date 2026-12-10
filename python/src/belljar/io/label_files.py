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
unsigned 32-bit integer per pixel in either byte order. Its pixels are not
compressed, or compressed with Deflate without a predictor. A tile, and a
strip that is compressed, has at most 4,194,304 pixels. The image has at
most 268,435,456
pixels, 16,384 by 16,384 or two and a half times a section of 12,000 by
9,000. All of this is checked from the tags, before a pixel is read.

Reading takes the memory of the image, four bytes a pixel and so at most
1 GiB, and of one tile or compressed strip beside it, at most 16 MiB: each
is decompressed to no more than the bytes its size calls for and laid into
the image, a strip that is not compressed is read straight into the image,
and an image in the other byte order is turned in place.

Whatever else a file holds, and whatever goes wrong while it is read, the
reader raises ``ValueError`` naming the file.
"""

from __future__ import annotations

import io
import json
import os
import zlib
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
_MAX_PIXELS = 1 << 28
_MAX_SEGMENT_PIXELS = 1 << 22
_MAX_SIDE = 1_000_000
_MAX_PIXEL_UM = 1_000_000
_UNCOMPRESSED = 1
# Deflate under the tag value Adobe gave it and under the one of the TIFF specification.
_DEFLATE = (8, 32946)
_HEMISPHERES = ("W", "L")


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
        ValueError: If a value is not of the type its attribute states, the
            name of the atlas is empty, the hemisphere is neither of the
            two, a size is not from 1 to 1,000,000, or the size of a pixel
            is not a length above zero and at most a metre.
    """

    atlas_name: str
    atlas_version: str | None
    source_width: int
    source_height: int
    hemisphere: str
    pixel_size_um: float | None = None
    schema: int = LABEL_SCHEMA

    def __post_init__(self) -> None:
        if not isinstance(self.atlas_name, str) or not self.atlas_name:
            raise ValueError(f"atlas_name is {self.atlas_name!r}, where a name is expected")
        if self.hemisphere not in _HEMISPHERES:
            raise ValueError(
                f"hemisphere is {_shown(self.hemisphere)}, where one of "
                f"{', '.join(_HEMISPHERES)} is expected"
            )
        if self.atlas_version is not None and not isinstance(self.atlas_version, str):
            raise ValueError(
                f"atlas_version is {_shown(self.atlas_version)}, where text is expected"
            )
        for name in ("source_width", "source_height"):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= _MAX_SIDE:
                raise ValueError(
                    f"{name} is {_shown(value)}, where a whole number from 1 to {_MAX_SIDE} is "
                    "expected"
                )
        if type(self.schema) is not int or self.schema < 1:
            raise ValueError(f"schema is {_shown(self.schema)}, where a whole number is expected")
        size = self.pixel_size_um
        # Compared and never converted: a whole number can be too large for a float.
        if size is not None and (type(size) not in (int, float) or not 0 < size <= _MAX_PIXEL_UM):
            raise ValueError(
                f"pixel_size_um is {_shown(size)}, where a length above zero and at most "
                f"{_MAX_PIXEL_UM} is expected"
            )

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
            unsigned 32-bit integers stored as the module tells it, holds
            more pixels than a label file may, or cannot be read whole.
        OSError: If the file cannot be read.
    """
    try:
        with tifffile.TiffFile(path) as file, open(path, "rb") as handle:
            page = _only_page(file, path.name)
            return _decoded(handle, page, file.byteorder, path.name)
    except (OSError, _NotALabelFile):
        raise
    except Exception as error:
        raise ValueError(
            f"{path.name} could not be decoded as a label file: {type(error).__name__}: {error}"
        ) from error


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
    height, width = page.shape
    if height * width > _MAX_PIXELS:
        raise _NotALabelFile(
            f"{name} states an image of {width} by {height} pixels; a label file holds at most "
            f"{_MAX_PIXELS}"
        )
    compression = int(page.compression)
    if compression != _UNCOMPRESSED and compression not in _DEFLATE:
        raise _NotALabelFile(
            f"{name} is not a label file: its image is compressed by the TIFF scheme "
            f"{compression}, where Deflate or no compression is expected"
        )
    if int(page.predictor) != 1 or int(page.fillorder) != 1:
        raise _NotALabelFile(
            f"{name} is not a label file: its image is stored with a predictor or with its "
            "bits in reverse"
        )
    rows, columns = _segment_shape(page)
    bounded = page.is_tiled or compression != _UNCOMPRESSED
    if rows < 1 or columns < 1 or (bounded and rows * columns > _MAX_SEGMENT_PIXELS):
        raise _NotALabelFile(
            f"{name} stores its image in tiles or strips of {columns} by {rows} pixels; a "
            f"label file has at most {_MAX_SEGMENT_PIXELS} in each"
        )
    return page


def _segment_shape(page: tifffile.TiffPage) -> tuple[int, int]:
    """Rows and columns of a tile of the page, or of a strip of one that has no tiles."""
    if page.is_tiled:
        return int(page.tilelength), int(page.tilewidth)
    height, width = page.shape
    return min(int(page.rowsperstrip), height), width


def _decoded(
    handle: io.BufferedReader, page: tifffile.TiffPage, byte_order: str, name: str
) -> NDArray[np.uint32]:
    """Read the image of a checked page, each tile or strip to no more than its own bytes.

    Args:
        handle: The file, open for reading.
        page: Its one image, as :func:`_only_page` checked it.
        byte_order: ``"<"`` or ``">"``, as the header of the file states it.
        name: What to call the file in an error.
    """
    height, width = page.shape
    rows, columns = _segment_shape(page)
    corners = [(top, left) for top in range(0, height, rows) for left in range(0, width, columns)]
    offsets, lengths = page.dataoffsets, page.databytecounts
    size = os.fstat(handle.fileno()).st_size
    if len(offsets) != len(corners) or len(lengths) != len(corners):
        raise _NotALabelFile(
            f"{name} holds {len(offsets)} tiles or strips, where its tags call for {len(corners)}"
        )
    compressed = int(page.compression) != _UNCOMPRESSED
    stored = np.dtype(np.uint32).newbyteorder("<" if byte_order == "<" else ">")
    labels = np.empty((height, width), dtype=stored)
    for (top, left), offset, length in zip(corners, offsets, lengths, strict=True):
        # A tile is stored whole, also where it reaches past the image; a strip ends with it.
        held_rows = rows if page.is_tiled else min(rows, height - top)
        expected = held_rows * columns * 4
        if offset < 0 or length < 0 or offset + length > size:
            raise _NotALabelFile(f"{name} states a tile or strip past the end of the file")
        handle.seek(offset)
        if not compressed and not page.is_tiled:
            if (
                length != expected
                or handle.readinto(labels[top : top + held_rows].data) != expected
            ):
                raise _NotALabelFile(
                    f"{name} holds a strip that is not of the {expected} bytes its size calls for"
                )
            continue
        raw = handle.read(length)
        if compressed:
            raw = zlib.decompressobj().decompress(raw, expected + 1)
        if len(raw) != expected:
            raise _NotALabelFile(
                f"{name} holds a tile or strip that is not of the {expected} bytes its size "
                "calls for"
            )
        segment = np.frombuffer(raw, dtype=stored).reshape(held_rows, columns)
        take_rows, take_columns = min(held_rows, height - top), min(columns, width - left)
        labels[top : top + take_rows, left : left + take_columns] = segment[
            :take_rows, :take_columns
        ]
    if not stored.isnative:
        labels.byteswap(inplace=True)
    return labels.view(np.uint32)


def _shown(value: object) -> str:
    """A value for an error, without laying out a number too long to print or a container."""
    if isinstance(value, (str, bool)) or value is None:
        return repr(value)[:60]
    if isinstance(value, float) or (isinstance(value, int) and value.bit_length() < 128):
        return repr(value)
    return f"a {type(value).__name__}"
