"""Small atlas files for tests: gzip NRRD volumes and their registry entries."""

from __future__ import annotations

import hashlib
import warnings
from typing import TYPE_CHECKING

import nrrd
import numpy as np

from belljar.atlas.files import AtlasFile

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from tests.weights_source import LocalSource

SIZES = (7, 5, 6)
"""Sizes of the small volumes, each axis of another length: (AP, DV, ML)."""


def annotation_volume(sizes: tuple[int, int, int] = SIZES) -> NDArray[np.uint32]:
    """Structure ids in the left half, their mirror in the right, zeros around.

    Every voxel of the left half has another id, and the ids reach above
    2**24, where a float32 no longer holds them.
    """
    ap, dv, ml = sizes
    half = ml // 2
    left = (1 << 24) + 1 + np.arange(ap * dv * half, dtype=np.uint32).reshape(ap, dv, half)
    volume = np.zeros(sizes, dtype=np.uint32)
    volume[:, :, :half] = left
    volume[:, :, ml - half :] = left[:, :, ::-1]
    volume[:, 0, :] = 0
    return volume


def reference_volume(sizes: tuple[int, int, int] = SIZES, seed: int = 0) -> NDArray[np.uint8]:
    """Grey levels with no symmetry along any axis."""
    return np.random.default_rng(seed).integers(0, 256, size=sizes, dtype=np.uint8)


def nrrd_bytes(volume: NDArray, tmp_path: Path, **header: object) -> bytes:
    """The gzip NRRD file pynrrd writes for ``volume``, whose shape is the file's sizes."""
    path = tmp_path / "written.nrrd"
    with warnings.catch_warnings():
        # pynrrd stamps the file with datetime.utcnow(), which Python 3.12 deprecates.
        warnings.simplefilter("ignore", DeprecationWarning)
        nrrd.write(str(path), volume, header={"encoding": "gzip", **header})
    body = path.read_bytes()
    path.unlink()
    return body


def atlas_file(
    body: bytes,
    file_name: str,
    url: str = "http://127.0.0.1:9/unserved",
    credit: str | None = None,
) -> AtlasFile:
    """Register an atlas file whose content is ``body``."""
    return AtlasFile(
        name=file_name.partition(".")[0],
        title=f"Test atlas {file_name}",
        file_name=file_name,
        url=url,
        sha256=hashlib.sha256(body).hexdigest(),
        size=len(body),
        licence="CC-BY-4.0",
        credit=credit,
    )


def served_atlas_file(source: LocalSource, body: bytes, file_name: str) -> AtlasFile:
    """Register an atlas file whose content is ``body`` and serve it."""
    return atlas_file(body, file_name, source.serve(body, file_name))
