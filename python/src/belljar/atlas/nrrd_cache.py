"""Volumes stored as gzip NRRD files, decoded once into files that can be memory-mapped.

A gzip stream cannot be memory-mapped, and decoding a whole atlas volume on
every start costs its full size in memory. So a volume is decoded once into
an uncompressed ``.npy`` file in a cache directory and mapped from there.

    layout     An NRRD stream runs with its first axis fastest. The cache is
               written with the first axis slowest, so that ``volume[i]``, a
               coronal plane of an atlas, is one contiguous run of the file
               and slicing it reads that plane and nothing else.
    decoding   Turning the stream's order into the cache's takes the whole
               volume, which is not held: the stream is decoded once per
               block of planes, each pass keeping the planes of its block and
               writing them out in order.
    key        A cache file carries the SHA-256 of its source in its name, so
               a source with another content never finds the cache of the
               old one, and the layout of its voxels, so a file written in
               another layout is never read as this one.
    writing    A cache is written under a name ending in ``.part`` and takes
               its name only when it is complete and on disk.
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

__all__ = [
    "DecodeProgress",
    "NrrdStreamError",
    "UnsupportedNrrdError",
    "VolumeHeader",
    "cache_path",
    "is_cached",
    "open_volume",
    "read_volume_header",
]

logger = logging.getLogger(__name__)

DecodeProgress = Callable[[int, int, str], None]
"""Called while a volume is decoded, with the passes done, the passes needed and a message."""

# Voxels in C order: the first axis of the volume slowest, a plane of it contiguous.
_LAYOUT = "c-order"

_BLOCK_BYTES = 256 << 20
_READ_BYTES = 1 << 17

_DTYPES = {
    **dict.fromkeys(("uchar", "unsigned char", "uint8", "uint8_t"), np.dtype("u1")),
    **dict.fromkeys(("uint", "unsigned int", "uint32", "uint32_t"), np.dtype("<u4")),
}
_GZIP_ENCODINGS = ("gzip", "gz")


class UnsupportedNrrdError(ValueError):
    """A file is not an NRRD volume of the kind this reader decodes."""


class NrrdStreamError(ValueError):
    """The data of an NRRD file is damaged, or is not as long as its header says."""


@dataclass(frozen=True)
class VolumeHeader:
    """What the header of an NRRD file says of its volume.

    Attributes:
        dtype: Type of a voxel: ``uint8`` or little-endian ``uint32``.
        sizes: Voxels along each axis, in the order of the header, which is
            the order of the axes of the decoded volume.
        data_offset: Byte of the file at which the gzip stream starts.
    """

    dtype: np.dtype[Any]
    sizes: tuple[int, int, int]
    data_offset: int

    @property
    def nbytes(self) -> int:
        """Size of the decoded volume in bytes."""
        return int(np.prod(self.sizes, dtype=np.int64)) * self.dtype.itemsize


def read_volume_header(path: Path) -> VolumeHeader:
    """Read the header of a gzip NRRD file holding a 3D volume of uint8 or uint32.

    Raises:
        UnsupportedNrrdError: If the file is not an NRRD file, or if its
            type, dimension, sizes or encoding is not one this reader decodes.
        OSError: If the file cannot be read.
    """
    # pynrrd is imported here, where a header is read: telling whether a cache is there reads
    # none, and the server tells that on the thread that answers its control methods.
    import nrrd

    with open(path, "rb") as file:
        try:
            header = nrrd.read_header(file)
        except (nrrd.NRRDError, UnicodeDecodeError) as error:
            raise UnsupportedNrrdError(f"{path} is not an NRRD file: {error}") from error
        data_offset = file.tell()

    def refuse(what: str) -> UnsupportedNrrdError:
        return UnsupportedNrrdError(
            f"{path} cannot be decoded: {what}. A gzip NRRD file of three dimensions "
            "holding uint8 or little-endian uint32 is read."
        )

    type_name = header.get("type")
    dtype = _DTYPES.get(type_name) if isinstance(type_name, str) else None
    if dtype is None:
        raise refuse(f"its type is {type_name!r}")
    if header.get("dimension") != 3:
        raise refuse(f"its dimension is {header.get('dimension')!r}")
    sizes = tuple(int(size) for size in np.atleast_1d(header.get("sizes", ())))
    if len(sizes) != 3 or min(sizes) < 1:
        raise refuse(f"its sizes are {sizes}")
    if header.get("encoding") not in _GZIP_ENCODINGS:
        raise refuse(f"its encoding is {header.get('encoding')!r}")
    return VolumeHeader(dtype, (sizes[0], sizes[1], sizes[2]), data_offset)


def cache_path(source: Path, sha256: str, cache_dir: Path) -> Path:
    """Where the decoded volume of a source file with this SHA-256 is cached."""
    return cache_dir / f"{source.stem}.{sha256}.{_LAYOUT}.npy"


def is_cached(source: Path, sha256: str, cache_dir: Path) -> bool:
    """Whether the decoded volume of a source file with this SHA-256 is in the cache.

    Only the cache file is looked at, so the answer does not need the source
    to be there. Nothing is decoded or written.
    """
    try:
        np.load(cache_path(source, sha256, cache_dir), mmap_mode="r")
    except (OSError, ValueError):
        return False
    return True


def open_volume(
    source: Path,
    sha256: str,
    cache_dir: Path,
    *,
    progress: DecodeProgress | None = None,
) -> NDArray[Any]:
    """Memory-map the volume of a gzip NRRD file, decoding it into the cache when needed.

    The array has the sizes of the NRRD header as its shape, the same array
    ``nrrd.read`` returns, and is laid out with its first axis slowest. It is
    read-only.

    The cache of a source is found by the SHA-256 given, which the caller
    has verified the source against: a cache is decoded again when the
    SHA-256 is another one, and the caches left by other contents of the
    same file name are removed once the new one is in place.

    Args:
        source: The gzip NRRD file.
        sha256: SHA-256 of ``source``, in lowercase hexadecimal.
        cache_dir: Directory the decoded volumes are kept in; created for a
            decode.
        progress: Called while the volume is decoded, with the passes over
            the stream done, the passes needed and a message. Not called
            when the cache is already there. Whatever it raises ends the
            decode and is passed on, and no cache is left in place.

    Raises:
        UnsupportedNrrdError: If the file is not one this reader decodes.
        NrrdStreamError: If the data is damaged, or shorter or longer than
            the header says.
        OSError: If the source cannot be read or the cache cannot be written.
    """
    header = read_volume_header(source)
    path = cache_path(source, sha256, cache_dir)
    volume = _map(path, header)
    if volume is None:
        logger.info(
            "Decoding %s into %s (%.1f GB), which is done once and takes a while",
            source.name,
            path,
            header.nbytes / 1e9,
        )
        started = time.monotonic()
        _build(source, header, path, progress)
        logger.info("Decoded %s in %.1f s", source.name, time.monotonic() - started)
        _remove_other_caches(path, source)
        volume = _map(path, header)
        if volume is None:
            raise OSError(f"the cache {path} could not be read back after it was written")
    return volume


def _map(path: Path, header: VolumeHeader) -> NDArray[Any] | None:
    """Map a cache file; None when there is none that holds the volume the header describes."""
    try:
        volume = np.load(path, mmap_mode="r")
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        logger.warning(
            "The cache %s cannot be read (%s: %s) and is written again",
            path,
            type(error).__name__,
            error,
        )
        return None
    whole = volume.shape == header.sizes and volume.dtype == header.dtype
    if not whole or not volume.flags.c_contiguous:
        logger.warning("The cache %s does not hold the volume of its source", path)
        return None
    return volume


def _build(
    source: Path,
    header: VolumeHeader,
    path: Path,
    progress: DecodeProgress | None,
) -> None:
    """Decode the source into ``path``, which exists afterwards only if the decode completed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # The part file has one name, so that what a killed decode left is written over by the next.
    part_path = path.with_name(f"{path.name}.part")
    try:
        with open(part_path, "wb") as part:
            np.lib.format.write_array_header_1_0(
                part,
                {
                    "descr": np.lib.format.dtype_to_descr(header.dtype),
                    "fortran_order": False,
                    "shape": header.sizes,
                },
            )
            _decode(source, header, part, progress)
            # The bytes are on disk before the file takes its name, so that a crash cannot
            # leave the name on a file that is not whole.
            part.flush()
            os.fsync(part.fileno())
        os.replace(part_path, path)
    finally:
        with contextlib.suppress(OSError):
            part_path.unlink()


def _decode(
    source: Path,
    header: VolumeHeader,
    out: BinaryIO,
    progress: DecodeProgress | None,
) -> None:
    """Write the volume to ``out``, first axis slowest, holding one block of its planes at a time.

    The stream is a sequence of slabs, one per index of the last axis, each
    with the first axis fastest. A pass decodes the whole stream and keeps,
    of every slab, the columns of the block of first-axis planes it is
    writing.
    """
    first_size, middle_size, last_size = header.sizes
    plane_bytes = middle_size * last_size * header.dtype.itemsize
    planes_per_pass = max(1, _BLOCK_BYTES // plane_bytes)
    starts = range(0, first_size, planes_per_pass)
    message = f"Decoding {source.name} into the cache"
    slab = np.empty((middle_size, first_size), dtype=header.dtype)
    planes = np.empty(
        (last_size, middle_size, min(planes_per_pass, first_size)), dtype=header.dtype
    )

    for done, start in enumerate(starts):
        if progress is not None:
            progress(done, len(starts), message)
        stop = min(start + planes_per_pass, first_size)
        block = planes[:, :, : stop - start]
        with open(source, "rb") as file:
            file.seek(header.data_offset)
            stream = _GzipData(file)
            try:
                for last in range(last_size):
                    _fill(stream, slab, source, header)
                    block[last] = slab[:, start:stop]
                longer = stream.readinto(memoryview(bytearray(1))) == 1
            except (EOFError, zlib.error) as error:
                raise NrrdStreamError(
                    f"the data of {source} is damaged ({type(error).__name__}: {error})"
                ) from error
        if longer:
            raise NrrdStreamError(
                f"the data of {source} is longer than the {header.nbytes} bytes its header "
                "announces"
            )
        for plane in range(stop - start):
            out.write(np.ascontiguousarray(block[:, :, plane].T).data)
    if progress is not None:
        progress(len(starts), len(starts), message)


class _GzipData:
    """The gzip data of an NRRD file, decoded a chunk of the file at a time.

    Reads the one gzip member pynrrd reads and nothing after it. The gzip
    module is not used: its reader keeps some two hundred megabytes of
    buffers for a stream that compresses as well as an annotation does.
    """

    def __init__(self, file: BinaryIO) -> None:
        self._file = file
        self._decoder = zlib.decompressobj(wbits=zlib.MAX_WBITS | 16)
        self._pending = b""

    def readinto(self, view: memoryview) -> int:
        """Fill ``view`` from the stream; return the bytes written, fewer only at its end.

        Raises:
            EOFError: If the file ends before the gzip member does.
            zlib.error: If the data is not a gzip stream.
        """
        filled = 0
        while filled < len(view) and not self._decoder.eof:
            if not self._pending:
                self._pending = self._file.read(_READ_BYTES)
            file_ended = not self._pending
            decoded = self._decoder.decompress(self._pending, len(view) - filled)
            self._pending = self._decoder.unconsumed_tail
            view[filled : filled + len(decoded)] = decoded
            filled += len(decoded)
            if file_ended and not decoded and not self._decoder.eof:
                raise EOFError("the file ends before the end of its gzip stream")
        return filled


def _fill(stream: _GzipData, slab: NDArray[Any], source: Path, header: VolumeHeader) -> None:
    """Read one slab from the stream.

    Raises:
        NrrdStreamError: If the stream ends before the slab is full.
    """
    view = slab.data.cast("B")
    if stream.readinto(view) < len(view):
        raise NrrdStreamError(
            f"the data of {source} ends before the {header.nbytes} bytes its header announces"
        )


def _remove_other_caches(path: Path, source: Path) -> None:
    """Remove the caches of other contents and layouts of the source, which nothing asks for."""
    for other in path.parent.glob(f"{source.stem}.*.npy"):
        if other == path:
            continue
        logger.info("Removing %s, the cache of another content of %s", other, source.name)
        with contextlib.suppress(OSError):
            other.unlink()
