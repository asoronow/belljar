"""Making the configured atlas ready to use, and telling how far along it is.

The atlas kept as files is ready when its files are in the atlas files
directory and verified, and each is decoded into the atlas cache. A provider
decodes a volume by itself the first time it is read, which holds up the step
that reads it; :func:`prepare_atlas` does both ahead of that.

A BrainGlobe atlas is ready when it is in BrainGlobe's directory.
:func:`prepare_atlas` has BrainGlobe download one that is not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from belljar.atlas.brainglobe_files import local_atlas
from belljar.atlas.file_provider import FileAtlasProvider
from belljar.atlas.files import is_file_atlas, required_atlas_files
from belljar.atlas.nrrd_cache import cache_path, is_cached
from belljar.config import ADULT, AGE_RANGE_ATLASES, AtlasConfig
from belljar.io.verified_files import RegisteredFileError, ensure_files, file_status

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from belljar.atlas.files import AtlasFile
    from belljar.atlas.nrrd_cache import DecodeProgress
    from belljar.config import AgeRange, BelljarConfig
    from belljar.io.verified_files import FileStatus, RegisteredFile

__all__ = [
    "AgeRangeStatus",
    "AtlasVolumeStatus",
    "age_range_status",
    "atlas_status",
    "prepare_atlas",
]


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


@dataclass(frozen=True)
class AgeRangeStatus:
    """Whether the atlas of one age range is on this machine.

    Attributes:
        age_range: The age range.
        ages: The postnatal days it covers, in words.
        atlas_name: Name of its atlas.
        on_disk: Whether the atlas is there: for the atlas kept as files,
            every file it is read from, of the registered size; for a
            BrainGlobe atlas, one folder of it in BrainGlobe's directory
            with the files BrainGlobe reads it from.
    """

    age_range: AgeRange
    ages: str
    atlas_name: str
    on_disk: bool


def age_range_status(config: BelljarConfig) -> list[AgeRangeStatus]:
    """Tell for every age range whether its atlas is on this machine, changing nothing.

    The atlas of the adult range is the one ``atlas.atlas_name`` names, with
    the reference of the settings when they are for an adult. The atlas of
    any other range is the one that range selects by itself.
    """
    statuses: list[AgeRangeStatus] = []
    for age_range, (ages, _) in AGE_RANGE_ATLASES.items():
        atlas = _atlas_of(age_range, config.atlas)
        statuses.append(
            AgeRangeStatus(
                age_range=age_range,
                ages=ages,
                atlas_name=atlas.selected_atlas_name,
                on_disk=_on_disk(atlas, config),
            )
        )
    return statuses


def _atlas_of(age_range: AgeRange, settings: AtlasConfig) -> AtlasConfig:
    """The atlas settings of one age range, valid as settings of their own."""
    if age_range != ADULT:
        return AtlasConfig(age_range=age_range)
    if settings.age_range == ADULT:
        return settings
    return AtlasConfig(atlas_name=settings.atlas_name)


def _on_disk(atlas: AtlasConfig, config: BelljarConfig) -> bool:
    if not is_file_atlas(atlas):
        return local_atlas(atlas.selected_atlas_name).ready
    return all(
        file_status(file, config.atlas_files_dir).state in ("verified", "unverified")
        for file in required_atlas_files(atlas)
    )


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
    download: Callable[[RegisteredFile, int, int], None] | None = None,
    decode: DecodeProgress | None = None,
) -> list[Exception]:
    """Fetch and verify the files of the configured atlas, then decode them into the cache.

    A file that cannot be made ready does not stop the others from being
    fetched. The volumes are decoded only once every file is ready, and a
    volume that is already in the cache is not decoded again.

    A BrainGlobe atlas that is not on this machine is downloaded by
    BrainGlobe, into its own directory and with its own progress display;
    ``download`` and ``decode`` are not called for it.

    Args:
        config: Application settings.
        download: Called with the file, the bytes received and the bytes
            expected while a file downloads.
        decode: Called with the passes done, the passes needed and a message
            while a volume is decoded, which takes longer than checking it.

    Returns:
        What went wrong, in order; nothing when the atlas is ready.
    """
    if not is_file_atlas(config.atlas):
        return _prepare_brainglobe_atlas(config)
    files = required_atlas_files(config.atlas)
    errors: list[Exception] = list(
        ensure_files(files, config.atlas_files_dir, progress=download)
    )
    if not errors:
        try:
            FileAtlasProvider(config).prepare(decode)
        except (RegisteredFileError, ValueError, OSError) as error:
            errors.append(error)
    return errors


def _prepare_brainglobe_atlas(config: BelljarConfig) -> list[Exception]:
    # BrainGlobe, which the server keeps out of the thread that answers status requests, is
    # loaded only here.
    from belljar.atlas.provider import AtlasProvider

    try:
        AtlasProvider(config.atlas.selected_atlas_name).prepare()
    except (OSError, ValueError) as error:
        return [error]
    return []
