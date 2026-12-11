"""Small images on disk for the tests of projects."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import tifffile
from PIL import Image

if TYPE_CHECKING:
    from pathlib import Path


def write_png(path: Path, width: int = 8, height: int = 6) -> Path:
    """Write an 8-bit grey PNG."""
    Image.fromarray(np.zeros((height, width), dtype=np.uint8)).save(path)
    return path


def write_tiff(
    path: Path, width: int = 8, height: int = 6, *, planes: int = 1, channels: int = 1
) -> Path:
    """Write a 16-bit TIFF; more planes than one make it a stack."""
    shape = (height, width) if channels == 1 else (height, width, channels)
    stack = shape if planes == 1 else (planes, *shape)
    photometric = "minisblack" if channels == 1 else "rgb"
    tifffile.imwrite(path, np.zeros(stack, dtype=np.uint16), photometric=photometric)
    return path


def write_folder(folder: Path, names: list[str]) -> Path:
    """Make a folder of PNG images of the names given."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        write_png(folder / name)
    return folder
