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
image the labels were made for. ``hemisphere`` is ``"W"`` for a whole
section, ``"L"`` for the half on the left of the image of a whole section
and ``"R"`` for the half on its right. ``pixel_size_um`` is null when the size of a
pixel was not given. ``schema`` is raised when a key changes its meaning or
goes away, or the file holds another image.

A file of schema 2 holds a second image of the same size, of unsigned 8-bit
integers and stored the same way: the side of the atlas each pixel maps to,
and ``UNKNOWN_SIDE`` for a pixel that maps to no place in the atlas.
``LEFT_SIDE`` is the side on the left of an atlas slice as it is shown and
``RIGHT_SIDE`` the side on its right, as :mod:`belljar.atlas.sides` tells
them apart: the sides of the image, not of the animal. A file of schema 1
holds the structure ids alone, and says nothing of sides.

What is read
------------
A label file holds the image of the structure ids, of two dimensions and
one unsigned 32-bit integer per pixel in either byte order, the image of
the sides or none after it, and nothing else. The pixels of an image are
not compressed, or compressed with Deflate without a predictor. A tile, and
a strip that is compressed, has at most 4,194,304 pixels. An image has at
most 268,435,456 pixels, 16,384 by 16,384 or two and a half times a section
of 12,000 by 9,000. All of this is checked from the tags, before a pixel is
read.

Reading an image takes its memory, at most 1 GiB for the structure ids at
four bytes a pixel and a quarter of that for the sides, and that of one
tile or compressed strip beside it, at most 16 MiB: each
is decompressed to no more than the bytes its size calls for and laid into
the image, a strip that is not compressed is read straight into the image,
and an image in the other byte order is turned in place.

Whatever else a file holds, and whatever goes wrong while it is read, the
reader raises ``ValueError`` naming the file.
"""

from __future__ import annotations

import dataclasses
import io
import json
import os
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar, overload

import numpy as np
import tifffile

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

__all__ = [
    "LABEL_FILE_EXTENSION",
    "LABEL_FORMAT",
    "LABEL_SCHEMA",
    "LABEL_SCHEMA_WITH_SIDES",
    "LEFT_SIDE",
    "RIGHT_SIDE",
    "UNKNOWN_SIDE",
    "LabelDescription",
    "encode_label_file",
    "read_label_description",
    "read_labels",
    "read_sides",
]

_PixelT = TypeVar("_PixelT", np.uint32, np.uint8)

LABEL_FORMAT = "belljar-labels"
LABEL_SCHEMA = 1
LABEL_SCHEMA_WITH_SIDES = 2

UNKNOWN_SIDE, LEFT_SIDE, RIGHT_SIDE = 0, 1, 2
"""What a pixel of the image of the sides holds."""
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
_HEMISPHERES = ("W", "L", "R")
_SCHEMAS = (LABEL_SCHEMA, LABEL_SCHEMA_WITH_SIDES)


@dataclass(frozen=True)
class LabelDescription:
    """What a label file says of itself.

    Attributes:
        atlas_name: Name of the atlas the structure ids are of.
        atlas_version: The version its distributor gives the atlas, None
            when it states none.
        source_width: Width in pixels of the section image.
        source_height: Height in pixels of the section image.
        hemisphere: ``"W"`` for a whole section, ``"L"`` for the half on
            the left of the image, ``"R"`` for the half on its right.
        pixel_size_um: Size of a pixel in micrometres, None when not given.
        schema: ``LABEL_SCHEMA`` for a file of the structure ids alone,
            ``LABEL_SCHEMA_WITH_SIDES`` for one that holds the sides too.

    Raises:
        ValueError: If a value is not of the type its attribute states, the
            name of the atlas is empty, the hemisphere is none of the
            three, a size is not from 1 to 1,000,000, the size of a pixel is
            not a length above zero and at most a metre, or the schema is
            neither of the two.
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
        if type(self.schema) is not int or self.schema not in _SCHEMAS:
            raise ValueError(
                f"schema is {_shown(self.schema)}, where one of "
                f"{', '.join(map(str, _SCHEMAS))} is expected"
            )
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


def encode_label_file(
    labels: NDArray[np.uint32],
    description: LabelDescription,
    sides: NDArray[np.uint8] | None = None,
) -> bytes:
    """The bytes of the label file of a section.

    Args:
        labels: One structure id per pixel.
        description: What the file says of itself. Its schema is not read:
            the file is of the schema of what it holds.
        sides: The side of the atlas each pixel maps to; None for a file
            that says nothing of sides.

    Raises:
        ValueError: If ``labels`` is not a 2-D array of unsigned 32-bit
            integers: converting another type here could change an id
            unseen. If ``sides`` is not an array of unsigned 8-bit integers
            of the shape of ``labels`` that holds the three sides alone.
    """
    if labels.ndim != 2 or labels.dtype != np.uint32:
        raise ValueError(
            f"a label file holds a 2-D array of uint32, not one of {labels.dtype} with shape "
            f"{labels.shape}"
        )
    if sides is not None and (
        sides.dtype != np.uint8 or sides.shape != labels.shape or int(sides.max()) > RIGHT_SIDE
    ):
        raise ValueError(
            f"the sides of labels with shape {labels.shape} are an array of uint8 of that "
            f"shape that holds {UNKNOWN_SIDE}, {LEFT_SIDE} and {RIGHT_SIDE}, not one of "
            f"{sides.dtype} with shape {sides.shape}"
        )
    schema = LABEL_SCHEMA if sides is None else LABEL_SCHEMA_WITH_SIDES
    geometry: dict[str, Any] = {}
    if description.pixel_size_um is not None:
        per_cm = _UM_PER_CM / description.pixel_size_um
        geometry = {"resolution": (per_cm, per_cm), "resolutionunit": "CENTIMETER"}
    packed = io.BytesIO()
    with tifffile.TiffWriter(packed) as writer:
        writer.write(
            labels,
            tile=(_TILE, _TILE),
            compression="zlib",
            photometric="minisblack",
            description=dataclasses.replace(description, schema=schema).to_json(),
            metadata=None,
            **geometry,
        )
        if sides is not None:
            writer.write(
                sides,
                tile=(_TILE, _TILE),
                compression="zlib",
                photometric="minisblack",
                metadata=None,
                **geometry,
            )
    return packed.getvalue()


class _NotALabelFile(ValueError):
    """What the tags of a file state is not the image of a label file."""


def read_labels(path: Path) -> NDArray[np.uint32]:
    """The structure ids of a label file.

    Raises:
        ValueError: If the file does not hold the images of a label file,
            stored as the module tells it, or cannot be read whole.
        OSError: If the file cannot be read.
    """
    return _read(path, lambda pages: pages[0], np.uint32)


def read_sides(path: Path) -> NDArray[np.uint8] | None:
    """The side of the atlas each pixel of a label file maps to.

    Returns:
        The sides, or None for a file that holds the structure ids alone.

    Raises:
        ValueError: If the file does not hold the images of a label file,
            stored as the module tells it, cannot be read whole, or holds a
            value that is no side.
        OSError: If the file cannot be read.
    """
    sides = _read(path, lambda pages: pages[1] if len(pages) > 1 else None, np.uint8)
    if sides is not None and sides.size and int(sides.max()) > RIGHT_SIDE:
        raise ValueError(
            f"{path.name} is not a label file: its second image holds {int(sides.max())}, "
            "which is no side"
        )
    return sides


@overload
def _read(
    path: Path,
    chosen: Callable[[Sequence[tifffile.TiffPage]], tifffile.TiffPage],
    dtype: type[_PixelT],
) -> NDArray[_PixelT]: ...
@overload
def _read(
    path: Path,
    chosen: Callable[[Sequence[tifffile.TiffPage]], tifffile.TiffPage | None],
    dtype: type[_PixelT],
) -> NDArray[_PixelT] | None: ...
def _read(
    path: Path,
    chosen: Callable[[Sequence[tifffile.TiffPage]], tifffile.TiffPage | None],
    dtype: type[_PixelT],
) -> NDArray[_PixelT] | None:
    """Decode one image of a label file, every image of which was checked by its tags first."""
    try:
        with tifffile.TiffFile(path) as file, open(path, "rb") as handle:
            page = chosen(_checked_pages(file, path.name))
            if page is None:
                return None
            return _decoded(handle, page, dtype, file.byteorder, path.name)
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
    if type(stated.get("schema")) is not int or stated["schema"] not in _SCHEMAS:
        raise ValueError(
            f"{path.name} is a label file of schema {_shown(stated.get('schema'))}; this "
            f"version reads the schemas {', '.join(map(str, _SCHEMAS))}"
        )
    try:
        return LabelDescription(
            atlas_name=stated["atlas"]["name"],
            atlas_version=stated["atlas"]["version"],
            source_width=stated["source"]["width"],
            source_height=stated["source"]["height"],
            hemisphere=stated["hemisphere"],
            pixel_size_um=stated["pixel_size_um"],
            schema=stated["schema"],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"the description of {path.name} is not what a label file states: "
            f"{type(error).__name__}: {error}"
        ) from error


def _checked_pages(file: tifffile.TiffFile, name: str) -> list[tifffile.TiffPage]:
    """The images of a label file, checked by their tags alone: the ids, then the sides if any."""
    if len(file.pages) not in (1, 2):
        raise _NotALabelFile(f"{name} is not a label file: it holds {len(file.pages)} images")
    pages = [_checked_page(file, index, name) for index in range(len(file.pages))]
    if len(pages) == 2 and pages[1].shape != pages[0].shape:
        raise _NotALabelFile(
            f"{name} is not a label file: its second image has shape {pages[1].shape} and "
            f"its first {pages[0].shape}"
        )
    return pages


def _checked_page(file: tifffile.TiffFile, index: int, name: str) -> tifffile.TiffPage:
    """One image of a label file, checked by its tags alone."""
    page = file.pages[index]
    wanted = (np.uint32, np.uint8)[index]
    dtype = None if not isinstance(page, tifffile.TiffPage) else page.dtype
    if (
        not isinstance(page, tifffile.TiffPage)
        or len(page.shape) != 2
        or page.samplesperpixel != 1
        or dtype is None
        or dtype.kind != "u"
        or dtype.itemsize != np.dtype(wanted).itemsize
    ):
        raise _NotALabelFile(
            f"{name} is not a label file: its image {index + 1} is of {dtype} with shape "
            f"{getattr(page, 'shape', None)}, where a 2-D image of {np.dtype(wanted)} is expected"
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
    handle: io.BufferedReader,
    page: tifffile.TiffPage,
    dtype: type[_PixelT],
    byte_order: str,
    name: str,
) -> NDArray[_PixelT]:
    """Read the image of a checked page, each tile or strip to no more than its own bytes.

    Args:
        handle: The file, open for reading.
        page: An image of it, as :func:`_checked_pages` checked it.
        dtype: Type of a pixel of that image.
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
    stored = np.dtype(dtype).newbyteorder("<" if byte_order == "<" else ">")
    labels = np.empty((height, width), dtype=stored)
    for (top, left), offset, length in zip(corners, offsets, lengths, strict=True):
        # A tile is stored whole, also where it reaches past the image; a strip ends with it.
        held_rows = rows if page.is_tiled else min(rows, height - top)
        expected = held_rows * columns * stored.itemsize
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
    return labels.view(dtype)


def _shown(value: object) -> str:
    """A value for an error, without laying out a number too long to print or a container."""
    if isinstance(value, (str, bool)) or value is None:
        return repr(value)[:60]
    if isinstance(value, float) or (isinstance(value, int) and value.bit_length() < 128):
        return repr(value)
    return f"a {type(value).__name__}"
