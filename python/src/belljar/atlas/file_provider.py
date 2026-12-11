"""The adult mouse atlas Belljar keeps as files, served to the pipeline.

The atlas is the 2022 release of the Allen CCFv3 annotation at 10 micrometres
with a Nissl reference image on the same grid, or with the reference painted
from the annotation. Its volumes are the files
registered in :mod:`belljar.atlas.files`, decoded once into the atlas cache
and memory-mapped from there by :mod:`belljar.atlas.nrrd_cache`. The names of
its structures are a data file of the package.
"""

from __future__ import annotations

import json
from functools import cached_property
from importlib import resources
from typing import TYPE_CHECKING, Any

import numpy as np

from belljar.atlas import files as atlas_files
from belljar.atlas.nrrd_cache import (
    UnsupportedNrrdError,
    VolumeHeader,
    open_volume,
    read_volume_header,
)
from belljar.atlas.source import (
    LOADING,
    LOST_IN_WARP_ID,
    AtlasSource,
    loaded_once,
    lost_in_warp_entry,
    painted_reference_has_no_volume,
)
from belljar.io.verified_files import ensure_file

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from belljar.atlas.nrrd_cache import DecodeProgress
    from belljar.config import BelljarConfig

__all__ = ["RESOLUTION_UM", "FileAtlasProvider", "load_structure_map"]

RESOLUTION_UM = (10.0, 10.0, 10.0)

_STRUCTURES = "data/allen_ccfv3_2022_structures.json"


def load_structure_map() -> dict[int, dict[str, Any]]:
    """The structures of the 2022 Allen CCFv3 annotation, by id.

    Returns:
        Structure id -> ``name``, ``acronym``, ``color`` as an RGB tuple and
        ``id_path``, with id 0 as the last entry.
    """
    text = resources.files("belljar.atlas").joinpath(_STRUCTURES).read_text(encoding="utf-8")
    structures: dict[int, dict[str, Any]] = {
        int(structure_id): {
            "name": entry["name"],
            "acronym": entry["acronym"],
            "color": tuple(entry["color"]),
            "id_path": entry["id_path"],
        }
        for structure_id, entry in json.loads(text).items()
    }
    structures[LOST_IN_WARP_ID] = lost_in_warp_entry()
    return structures


class FileAtlasProvider(AtlasSource):
    """Serves the atlas kept as files.

    Nothing is read until a volume or the shape is asked for. A volume is
    then checked against its registration, decoded into the atlas cache if
    it is not there yet, which takes a while the first time, and
    memory-mapped: ``reference`` and ``annotation`` are read-only arrays of
    which only the planes that are indexed are read from disk. A decode that
    a read sets off reports to nobody; :meth:`prepare` decodes ahead of the
    first read and reports to the progress it is given.

    The provider never downloads. A file that is missing raises
    :class:`belljar.io.verified_files.FileUnavailableError`, and one that is
    not the registered file :class:`belljar.io.verified_files.FileMismatchError`;
    both name the file and the command that fetches it.

    Args:
        config: Application settings; ``atlas``, ``atlas_files_dir`` and
            ``atlas_cache_dir`` are read here.

    Raises:
        ValueError: If the configured atlas is one of BrainGlobe's.
    """

    def __init__(self, config: BelljarConfig) -> None:
        self.atlas_name = config.atlas.selected_atlas_name
        self.reference_name = atlas_files.reference_name(config.atlas)
        self._annotation_file = atlas_files.ANNOTATION_2022
        self._reference_file = atlas_files.reference_file(config.atlas)
        self._files_dir = config.atlas_files_dir
        self._cache_dir = config.atlas_cache_dir
        self._volumes: dict[str, NDArray[Any]] = {}

    @property
    def reference(self) -> NDArray[np.uint8]:
        """3D reference image (uint8), memory-mapped from the atlas cache.

        Raises:
            ValueError: If the reference is painted.
        """
        if self._reference_file is None:
            raise painted_reference_has_no_volume(self.atlas_name)
        return self._volume("reference", self._reference_file, np.dtype(np.uint8), None)

    @property
    def annotation(self) -> NDArray[np.uint32]:
        """3D annotation (uint32 structure ids), memory-mapped from the atlas cache."""
        return self._annotation(None)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Shape of the volumes, read from the header of the annotation file."""
        return self._annotation_header.sizes

    @property
    def resolution(self) -> tuple[float, float, float]:
        """Voxel size in micrometres."""
        return RESOLUTION_UM

    @property
    def files(self) -> tuple[atlas_files.AtlasFile, ...]:
        """The annotation file, then the file of the reference served when it has one."""
        if self._reference_file is None:
            return (self._annotation_file,)
        return (self._annotation_file, self._reference_file)

    @loaded_once
    def structure_map(self) -> dict[int, dict[str, Any]]:
        """Structure id -> {name, acronym, color, id_path}; needs none of the atlas files."""
        return load_structure_map()

    def prepare(self, progress: DecodeProgress | None = None) -> None:
        """Check the files and decode into the atlas cache whichever volume is not there yet.

        Reading ``annotation`` and ``reference`` does the same on first use;
        this does it ahead of that.

        Args:
            progress: Called while a volume is decoded during this call, with
                the passes done, the passes needed and a message. An
                exception it raises ends the decode, and the volume is
                decoded by the next call or the next read.
        """
        self._annotation(progress)
        if self._reference_file is not None:
            self._volume("reference", self._reference_file, np.dtype(np.uint8), progress)

    @cached_property
    def _annotation_header(self) -> VolumeHeader:
        return read_volume_header(
            ensure_file(self._annotation_file, self._files_dir, fetch=False)
        )

    def _annotation(self, progress: DecodeProgress | None) -> NDArray[np.uint32]:
        return self._volume("annotation", self._annotation_file, np.dtype(np.uint32), progress)

    def _volume(
        self,
        name: str,
        file: atlas_files.AtlasFile,
        dtype: np.dtype[Any],
        progress: DecodeProgress | None,
    ) -> NDArray[Any]:
        """Return a volume of the atlas, mapping it the first time it is asked for."""
        with LOADING:
            volume = self._volumes.get(name)
            if volume is None:
                volume = self._volumes[name] = self._map(file, dtype, progress)
            return volume

    def _map(
        self, file: atlas_files.AtlasFile, dtype: np.dtype[Any], progress: DecodeProgress | None
    ) -> NDArray[Any]:
        """Map a volume of the atlas, having checked its header before anything is decoded."""
        path = ensure_file(file, self._files_dir, fetch=False)
        header = read_volume_header(path)
        if header.dtype != dtype:
            raise UnsupportedNrrdError(
                f"{path} holds {header.dtype} voxels where {dtype} is expected"
            )
        if header.sizes != self.shape:
            raise UnsupportedNrrdError(
                f"{file.file_name} has the sizes {header.sizes} and "
                f"{self._annotation_file.file_name} the sizes {self.shape}; the reference and "
                "the annotation of an atlas are on one grid"
            )
        return open_volume(path, file.sha256, self._cache_dir, progress=progress)
