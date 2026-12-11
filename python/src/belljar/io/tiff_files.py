"""Reading and writing TIFF files: the one place that calls tifffile.

Arrays come back as the file stores them: its dtype, its axis order, and red
first where it holds colour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, BinaryIO

import tifffile

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray

__all__ = [
    "TiffHeader",
    "TiffMetadata",
    "read_tiff",
    "read_tiff_page",
    "tiff_header",
    "tiff_metadata",
    "write_tiff",
    "write_tiled_tiff",
]


@dataclass(frozen=True)
class TiffHeader:
    """What a TIFF tells of its image without its pixels being read.

    Attributes:
        axes: The axes of the first series, one letter each, as tifffile
            names them.
        shape: The shape of the first series, in the order of ``axes``.
        dtype: The type of a sample of the first series.
        pages: How many pages the file holds.
        width: Width in pixels of the first page.
        height: Height in pixels of the first page.
        samples_per_pixel: Samples in a pixel of the first page.
        bits_per_sample: Bits in a sample of the first page.
        extra_samples: Whether a pixel of the first page has an alpha or
            another sample that is not of its colour.
        photometric: How the first page says its samples are shown, as the
            TIFF tag names it, such as ``"MINISBLACK"``.
        description: The image description of the first page.
    """

    axes: str
    shape: tuple[int, ...]
    dtype: np.dtype[Any]
    pages: int
    width: int
    height: int
    samples_per_pixel: int
    bits_per_sample: int
    extra_samples: bool
    photometric: str
    description: str

    @property
    def min_is_white(self) -> bool:
        """Whether the file stores white as zero."""
        return self.photometric == "MINISWHITE"


@dataclass(frozen=True)
class TiffMetadata:
    """What the software that wrote a TIFF says in it about the image.

    Attributes:
        ome: The OME-XML of the file, empty when it has none.
        imagej: The ImageJ metadata of the file, None when it has none.
        description: The image description of the first page, None when it
            is the OME-XML or the ImageJ metadata.
        photometric: How the first page says its samples are shown, as the
            TIFF tag names it.
        samples_per_pixel: Samples in a pixel of the first page.
    """

    ome: str
    imagej: dict[str, Any] | None
    description: str | None
    photometric: str
    samples_per_pixel: int

    @property
    def min_is_white(self) -> bool:
        """Whether the file stores white as zero."""
        return self.photometric == "MINISWHITE"


def _photometric(page: tifffile.TiffPage) -> str:
    return getattr(page.photometric, "name", str(page.photometric))


def _header(file: tifffile.TiffFile) -> TiffHeader:
    page = file.pages[0]
    if not isinstance(page, tifffile.TiffPage):
        raise ValueError("the file holds no image")
    series = file.series[0]
    return TiffHeader(
        axes=series.axes,
        shape=tuple(series.shape),
        dtype=series.dtype,
        pages=len(file.pages),
        width=page.imagewidth,
        height=page.imagelength,
        samples_per_pixel=page.samplesperpixel,
        bits_per_sample=page.bitspersample,
        extra_samples=bool(page.extrasamples),
        photometric=_photometric(page),
        description=page.description or "",
    )


def tiff_header(path: Path) -> TiffHeader:
    """Read the header of a TIFF.

    Raises:
        ValueError: If the file holds no image.
    """
    with tifffile.TiffFile(path) as file:
        return _header(file)


def tiff_metadata(path: Path) -> TiffMetadata:
    """Read what the writing software left in a TIFF."""
    with tifffile.TiffFile(path) as file:
        page = file.pages.first
        return TiffMetadata(
            ome=file.ome_metadata or "",
            imagej=file.imagej_metadata,
            description=None if page.is_ome or page.is_imagej else page.description or "",
            photometric=_photometric(page),
            samples_per_pixel=page.samplesperpixel,
        )


def read_tiff(path: Path) -> NDArray[Any]:
    """Read the first series of a TIFF whole."""
    return tifffile.imread(str(path))


def read_tiff_page(path: Path, index: int = 0) -> NDArray[Any]:
    """Read one page of a TIFF.

    Raises:
        IndexError: If the file has no page of that index.
    """
    with tifffile.TiffFile(path) as file:
        return file.pages[index].asarray()


def write_tiff(target: Path | BinaryIO, image: NDArray[Any], *, axes: str | None = None) -> None:
    """Write an image as a TIFF.

    Args:
        target: The file to write.
        image: The image.
        axes: The axes of ``image``, one letter each, stated in the file so
            that a reader finds channels and not a stack of planes; None to
            state none.
    """
    if axes is None:
        tifffile.imwrite(target, image)
    else:
        tifffile.imwrite(target, image, photometric="minisblack", metadata={"axes": axes})


def write_tiled_tiff(
    target: Path | BinaryIO,
    images: Sequence[NDArray[Any]],
    *,
    tile: int,
    description: str,
    pixels_per_cm: float | None = None,
) -> None:
    """Write grey images as the pages of one TIFF, in tiles compressed with Deflate.

    Args:
        target: The file to write.
        images: The image of each page.
        tile: Side of a tile in pixels.
        description: The image description of the first page.
        pixels_per_cm: The resolution every page states; None to state none.
    """
    geometry: dict[str, Any] = {}
    if pixels_per_cm is not None:
        geometry = {"resolution": (pixels_per_cm, pixels_per_cm), "resolutionunit": "CENTIMETER"}
    with tifffile.TiffWriter(target) as writer:
        for index, image in enumerate(images):
            writer.write(
                image,
                tile=(tile, tile),
                compression="zlib",
                photometric="minisblack",
                metadata=None,
                **({"description": description} if index == 0 else {}),
                **geometry,
            )
