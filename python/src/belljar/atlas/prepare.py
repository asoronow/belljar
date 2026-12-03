"""Making the atlas kept as files ready to use, and telling how far along it is.

The atlas is ready when its files are in the atlas files directory and
verified, and each is decoded into the atlas cache. A provider decodes a
volume by itself the first time it is read, which holds up the step that
reads it; :func:`prepare_atlas` does both ahead of that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from belljar.atlas.file_provider import FileAtlasProvider
from belljar.atlas.files import required_atlas_files
from belljar.atlas.nrrd_cache import cache_path, is_cached
from belljar.io.verified_files import RegisteredFileError, ensure_files, file_status

if TYPE_CHECKING:
    from pathlib import Path

    from belljar.atlas.files import AtlasFile, AtlasFileProgress
    from belljar.atlas.nrrd_cache import DecodeProgress
    from belljar.config import BelljarConfig
    from belljar.io.verified_files import FileStatus

__all__ = ["AtlasVolumeStatus", "atlas_status", "prepare_atlas"]


@dataclass(frozen=True)
class AtlasVolumeStatus:
    """How one volume of the atlas stands: its file, and the cache it is decoded into.

    Attributes:
        file: The file and its state, as far as can be told without hashing.
        cache_path: Where the decoded volume is, or would be.
        cache_built: Whether the decoded volume is there.
    """

    file: FileStatus[AtlasFile]
    cache_path: Path
    cache_built: bool


def atlas_status(config: BelljarConfig) -> list[AtlasVolumeStatus]:
    """Tell how the volumes of the configured atlas stand, changing nothing.

    Returns:
        The annotation, then the reference the configuration selects; none
        for a BrainGlobe atlas, which keeps its own files.
    """
    statuses: list[AtlasVolumeStatus] = []
    for file in required_atlas_files(config.atlas):
        status = file_status(file, config.atlas_files_dir)
        statuses.append(
            AtlasVolumeStatus(
                file=status,
                cache_path=cache_path(status.path, file.sha256, config.atlas_cache_dir),
                cache_built=is_cached(status.path, file.sha256, config.atlas_cache_dir),
            )
        )
    return statuses


def prepare_atlas(
    config: BelljarConfig,
    *,
    download: AtlasFileProgress | None = None,
    decode: DecodeProgress | None = None,
) -> list[Exception]:
    """Fetch and verify the files of the configured atlas, then decode them into the cache.

    A file that cannot be made ready does not stop the others from being
    fetched. The volumes are decoded only once every file is ready, and a
    volume that is already in the cache is not decoded again. Nothing is done
    for a BrainGlobe atlas.

    Args:
        config: Application settings.
        download: Called with the file, the bytes received and the bytes
            expected while a file downloads.
        decode: Called with the passes done, the passes needed and a message
            while a volume is decoded, which takes longer than checking it.

    Returns:
        What went wrong, in order; nothing when the atlas is ready.
    """
    files = required_atlas_files(config.atlas)
    errors: list[Exception] = list(
        ensure_files(files, config.atlas_files_dir, progress=download)
    )
    if files and not errors:
        try:
            FileAtlasProvider(config, progress=decode).prepare()
        except (RegisteredFileError, ValueError, OSError) as error:
            errors.append(error)
    return errors
