"""Which image files the steps take, how a TIFF lays out its channels, and reading one as 8 bits."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np

from belljar.io.tiff_files import read_tiff

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

TIFF_EXTENSIONS = {".tif", ".tiff"}
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", *TIFF_EXTENSIONS}

# Axis letters tifffile assigns from explicit metadata, and the letters it
# uses when the file does not say what its leading dimensions are (Q for
# shaped arrays without axes, I for a bare page sequence).
KNOWN_AXES = frozenset("ZCSYX")
UNLABELED_AXES = frozenset("QI")


def axis_roles(axes: str) -> tuple[int | None, tuple[int, ...]] | None:
    """Tell which of the named axes of a TIFF holds its channels and which hold its planes.

    The channels are along the axis C, or without one along the samples of
    a pixel, S; every other axis beside Y and X holds planes.

    Returns:
        The index of the channel axis, None when there is none, and the
        indexes of the axes of planes; None when the axes are not all named
        among Z, C, S, Y and X.
    """
    if not (set(axes) <= KNOWN_AXES and "Y" in axes and "X" in axes):
        return None
    channel_axis = "C" if "C" in axes else "S" if "S" in axes else None
    stack = tuple(index for index, axis in enumerate(axes) if axis not in ("Y", "X", channel_axis))
    return (None if channel_axis is None else axes.index(channel_axis)), stack


def to_uint8_by_depth(image: NDArray) -> NDArray[np.uint8]:
    """Bring an image to 8 bits by the depth it is stored in.

    A 16-bit image is divided by 256 and a floating-point one, taken to lie
    between 0 and 1, multiplied by 255; any other is cast as it is.
    """
    if image.dtype == np.uint16:
        return (image / 256).astype(np.uint8)
    if image.dtype in (np.float32, np.float64):
        return (image * 255).astype(np.uint8)
    return image.astype(np.uint8)


def tiff_layout(
    axes: str, shape: Sequence[int], multichannel: bool = False
) -> tuple[int, int] | None:
    """Return the channels of a TIFF and the planes of each, from the axes and shape of its series.

    The channels are those of the axis C, or without one the samples of a
    pixel, and every other axis beside Y and X counts planes, which are
    projected into one. A file that does not name its axes is one channel, of
    as many planes as its first and smallest dimension has, or with four
    dimensions has its channels first and the planes of each second. With
    ``multichannel``, the first of three dimensions without names is the
    channels, of one plane each.

    Returns:
        The number of channels and of planes per channel; None for a layout
        that is not read this way: an axis that is none of these, such as
        time, or dimensions without names that are not a stack of planes.
    """
    roles = axis_roles(axes)
    if roles is not None:
        channel_axis, stack = roles
        channels = 1 if channel_axis is None else shape[channel_axis]
        return channels, math.prod(shape[index] for index in stack)
    if not set(axes) <= KNOWN_AXES | UNLABELED_AXES:
        return None
    if len(shape) == 2:
        return 1, 1
    if len(shape) == 3 and multichannel:
        return shape[0], 1
    if len(shape) == 3 and shape[0] == min(shape):
        return 1, shape[0]
    if len(shape) == 4:
        return shape[0], shape[1]
    return None


def is_supported_image(path: Path) -> bool:
    """Check if a file has a supported image extension."""
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def is_tiff(path: Path) -> bool:
    """Tell whether a file name ends in .tif or .tiff, in any case, e.g. foo.TIFF."""
    return path.suffix.lower() in TIFF_EXTENSIONS


def section_stem(path: Path) -> str:
    """Return the file name up to its first dot: the key every pipeline step names its output by."""
    return path.name.split(".")[0]


def _list_matching(directory: Path, predicate: Callable[[Path], bool]) -> list[Path]:
    files = [
        f
        for f in directory.iterdir()
        if f.is_file() and not f.name.startswith(".") and predicate(f)
    ]
    files.sort(key=lambda f: f.name)
    return files


def list_images(directory: Path) -> list[Path]:
    """List all supported image files in a directory, sorted by name."""
    return _list_matching(directory, is_supported_image)


def list_tiffs(directory: Path) -> list[Path]:
    """List the TIFF files in a directory, sorted by name."""
    return _list_matching(directory, is_tiff)


def read_image(path: Path, grayscale: bool = False) -> NDArray:
    """Read an image file, a TIFF or one of the other supported formats.

    A 16-bit TIFF is divided by 256 and a floating-point one multiplied by
    255, both to 8 bits; a TIFF of any other depth is returned as stored.

    Args:
        path: The image file.
        grayscale: Whether an image in colour is reduced to grey levels.

    Raises:
        FileNotFoundError: If a file that is not a TIFF cannot be read as an image.
    """
    ext = path.suffix.lower()

    if ext in (".tif", ".tiff"):
        img = read_tiff(path)
        if img.dtype == np.uint16:
            img = (img / 256).astype(np.uint8)
        elif img.dtype in (np.float32, np.float64):
            img = (img * 255).astype(np.uint8)
    else:
        flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        img = cv2.imread(str(path), flag)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {path}")

    if grayscale and len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return img
