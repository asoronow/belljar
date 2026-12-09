"""Small atlases for tests: one held in arrays, and gzip NRRD files with registry entries."""

from __future__ import annotations

import hashlib
import warnings
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import nrrd
import numpy as np

from belljar.atlas import brainglobe_files
from belljar.atlas.files import AtlasFile
from belljar.atlas.source import (
    LOST_IN_WARP_ID,
    AtlasSource,
    lost_in_warp_entry,
    painted_reference_has_no_volume,
)

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from tests.weights_source import LocalSource

SIZES = (7, 5, 6)
"""Sizes of the small volumes, each axis of another length: (AP, DV, ML)."""


class ArrayAtlas(AtlasSource):
    """An atlas served from arrays held in memory.

    Args:
        reference: 3D reference image (uint8).
        annotation: 3D annotation on the same grid.
        structures: Structure id -> entry with ``name`` and ``id_path``, and
            ``acronym`` and ``color`` where a test reads them; an entry
            without them gets its id as the acronym and a grey colour.
        reference_name: Name of the reference served; ``reference`` is never
            read when it is the painted one.
    """

    atlas_name = "array_atlas"

    def __init__(
        self,
        reference: NDArray[np.uint8],
        annotation: NDArray,
        structures: dict[int, dict[str, Any]],
        reference_name: str = "array_reference",
    ) -> None:
        self.reference_name = reference_name
        self._reference = reference
        self._annotation = annotation
        self._structure_map = {
            structure_id: {"acronym": str(structure_id), "color": (128, 128, 128), **entry}
            for structure_id, entry in structures.items()
        }
        self._structure_map[LOST_IN_WARP_ID] = lost_in_warp_entry()

    @property
    def reference(self) -> NDArray[np.uint8]:
        if self.paints_reference:
            raise painted_reference_has_no_volume(self.atlas_name)
        return self._reference

    @property
    def annotation(self) -> NDArray:
        return self._annotation

    @property
    def structure_map(self) -> dict[int, dict[str, Any]]:
        return self._structure_map

    @property
    def shape(self) -> tuple[int, ...]:
        return self._annotation.shape

    @property
    def resolution(self) -> tuple[float, ...]:
        return (10.0, 10.0, 10.0)


class BrainGlobe:
    """Stands in for BrainGlobe: a directory of its own and a loader that downloads nothing.

    Loading an atlas that is not in the directory makes its folder there, as
    a download would, or fails as a machine without a network does.

    Attributes:
        directory: The directory BrainGlobe keeps its atlases in.
        online: Whether a missing atlas can be had.
        loaded: The names of the atlases loaded, in order.
        downloaded: The names of the atlases a load had to download.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.online = True
        self.loaded: list[str] = []
        self.downloaded: list[str] = []

    def place(
        self,
        atlas_name: str,
        version: str = "1.0",
        *,
        files: tuple[str, ...] = brainglobe_files.REQUIRED_FILES,
    ) -> Path:
        """Put the folder of an atlas in the directory, as if it had been downloaded.

        Args:
            atlas_name: The atlas.
            version: The version its folder is named after.
            files: The files the folder holds; all it needs unless given.
        """
        folder = self.directory / f"{atlas_name}_v{version}"
        folder.mkdir(parents=True)
        for name in files:
            content = "[]" if name.endswith(".json") else "stand-in for a volume"
            (folder / name).write_text(content, encoding="utf-8")
        return folder

    def load(self, atlas_name: str, *, check_latest: bool = True) -> MagicMock:
        """What ``BrainGlobeAtlas`` is replaced by."""
        if check_latest:
            raise AssertionError("the latest version of an atlas is asked for over the network")
        folders = list(self.directory.glob(f"{atlas_name}_v*"))
        if len(folders) > 1:
            raise FileExistsError(f"Multiple versions of atlas {atlas_name} in {self.directory}")
        if folders and not brainglobe_files.local_atlas(atlas_name).ready:
            raise AssertionError(f"BrainGlobe was handed the incomplete folder {folders[0]}")
        if not folders:
            if not self.online:
                raise ConnectionError("No internet connection")
            self.place(atlas_name)
            self.downloaded.append(atlas_name)
        self.loaded.append(atlas_name)
        (folder,) = self.directory.glob(f"{atlas_name}_v*")
        return MagicMock(
            metadata={"version": folder.name.rpartition("_v")[2]},
            shape=SIZES,
            resolution=(20.0, 20.0, 20.0),
            structures={},
            annotation=annotation_volume(),
        )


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
