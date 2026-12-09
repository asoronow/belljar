"""Small images on disk for the tests of projects."""

from __future__ import annotations

import struct
import zlib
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
    """Write a 16-bit TIFF of one page per plane."""
    shape = (height, width) if channels == 1 else (height, width, channels)
    with tifffile.TiffWriter(path) as writer:
        for _ in range(planes):
            writer.write(np.zeros(shape, dtype=np.uint16), contiguous=False)
    return path


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    checksum = zlib.crc32(kind + data)
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)


def write_png_header(path: Path, width: int, height: int) -> Path:
    """Write a PNG whose header states a size and whose pixels are not there."""
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(b"\x00"))
        + _png_chunk(b"IEND", b"")
    )
    return path


def write_folder(folder: Path, names: list[str]) -> Path:
    """Make a folder of PNG images of the names given."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        write_png(folder / name)
    return folder
