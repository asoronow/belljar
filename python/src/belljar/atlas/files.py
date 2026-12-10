"""The files of the adult mouse atlas Belljar keeps itself: what they are and how they are obtained.

The atlas is the 2022 release of the Allen CCFv3 annotation with one of two
Nissl reference images on the same grid, or with the reference painted from
the annotation, which has no file. Each file is registered with its
name, the file it is stored as, the URL it is downloaded from, its SHA-256,
its size and its licence. Checking a file against its registration and
fetching a missing one are done by :mod:`belljar.io.verified_files`.

The files are kept where the desktop app keeps them, in ``nrrd`` under the
Belljar home directory, so a file the desktop app has already downloaded is
checked and used, and not downloaded a second time.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from belljar.config import ALLEN_CCFV3_2022_ATLAS, PAINTED_REFERENCE
from belljar.io.verified_files import (
    FileMismatchError,
    FileUnavailableError,
    RegisteredFile,
    RegisteredFileError,
    ensure_file,
)

if TYPE_CHECKING:
    from pathlib import Path

    from belljar.config import AtlasConfig, BelljarConfig

__all__ = [
    "ANNOTATION_2022",
    "ATLAS_FILES",
    "AVERAGED_NISSL",
    "REFERENCE_FILES",
    "SINGLE_BRAIN_NISSL",
    "AtlasFile",
    "AtlasFileMismatchError",
    "AtlasFileProgress",
    "AtlasFileUnavailableError",
    "AtlasFiles",
    "AtlasFilesError",
    "ensure_atlas_files",
    "is_file_atlas",
    "reference_file",
    "reference_name",
    "required_atlas_files",
]

_SOURCE = "https://storage.googleapis.com/belljar_updates/atlas"


class AtlasFilesError(RegisteredFileError):
    """An atlas file could not be made ready for use."""

    file: AtlasFile


class AtlasFileUnavailableError(AtlasFilesError, FileUnavailableError):
    """An atlas file is not in the atlas files directory and was not obtained.

    Raised when no download was asked for, when the download failed or
    brought fewer bytes than registered, and when the directory cannot be
    read or written.
    """


class AtlasFileMismatchError(AtlasFilesError, FileMismatchError):
    """A file is not the registered atlas file: its size or its hash differs.

    Raised for a file found in the atlas files directory, which is left as it
    is, and for a download of which nothing is kept.
    """


@dataclass(frozen=True)
class AtlasFile(RegisteredFile):
    """One volume of the atlas, stored as a gzip NRRD file."""

    kind: ClassVar[str] = "atlas"
    fetch_command: ClassVar[str] = "belljar atlas fetch"
    unavailable_error: ClassVar[type[FileUnavailableError]] = AtlasFileUnavailableError
    mismatch_error: ClassVar[type[FileMismatchError]] = AtlasFileMismatchError


ANNOTATION_2022 = AtlasFile(
    name="annotation_10",
    title="Allen CCFv3 annotation, 2022 release",
    file_name="annotation_10.nrrd",
    url=f"{_SOURCE}/annotation_10.nrrd",
    sha256="2c0f34a848211bf75bc23fa5a164f2f1dea0b8b6b12c439815e986702e2eba7b",
    size=69514309,
    licence="Allen Institute Terms of Use",
    credit=(
        "Annotation of the Allen Mouse Brain Common Coordinate Framework (CCFv3), 2022 "
        "release, distributed by the Allen Institute. Wang Q, Ding SL, Li Y, et al. (2020). "
        "Cell, https://doi.org/10.1016/j.cell.2020.04.007. Terms of use: "
        "https://alleninstitute.org/terms-of-use/"
    ),
)

AVERAGED_NISSL = AtlasFile(
    name="averaged_nissl_10",
    title="Blue Brain averaged Nissl reference",
    file_name="averaged_nissl_10.nrrd",
    url=f"{_SOURCE}/averaged_nissl_10.nrrd",
    sha256="783bf32089c5a93e60f922e8c7ec0ad15e94e4f37ade0315b1849dcd9380f9a8",
    size=479037095,
    licence="CC-BY-4.0",
    credit=(
        "Piluso S, Verasztó C, Carey H, et al. (2024). An extended and improved CCFv3 "
        "annotation and Nissl atlas of the entire mouse brain. Zenodo, "
        "https://doi.org/10.5281/zenodo.14034334. Licensed under CC BY 4.0, "
        "https://creativecommons.org/licenses/by/4.0/. Changed: planes 35 to 1354 kept, "
        "intensities rescaled linearly to 8 bits with nonzero voxels kept nonzero."
    ),
)

SINGLE_BRAIN_NISSL = AtlasFile(
    name="atlas_10",
    title="Single-brain Nissl reference",
    file_name="atlas_10.nrrd",
    url=f"{_SOURCE}/atlas_10.nrrd",
    sha256="e6db9ee2cd9a5a1fe60e9b6adddcd237bb3562431173e21d9e9e7116c81645b7",
    size=390208800,
    licence="not recorded",
)

REFERENCE_FILES: dict[str, AtlasFile] = {
    "averaged_nissl": AVERAGED_NISSL,
    "single_brain_nissl": SINGLE_BRAIN_NISSL,
}
"""The reference image file behind each reference name of the atlas."""

ATLAS_FILES = (ANNOTATION_2022, AVERAGED_NISSL, SINGLE_BRAIN_NISSL)

AtlasFileProgress = Callable[[AtlasFile, int, int], None]
"""Called while a file downloads, with the file, the bytes received and the bytes expected."""


@dataclass(frozen=True)
class AtlasFiles:
    """The verified files of the configured atlas.

    Attributes:
        annotation: The annotation volume.
        reference: The reference image volume; None for the painted
            reference, which has no file.
    """

    annotation: Path
    reference: Path | None


def is_file_atlas(atlas: AtlasConfig) -> bool:
    """Whether the configured atlas is the one kept as files, and not one of BrainGlobe's."""
    return atlas.selected_atlas_name == ALLEN_CCFV3_2022_ATLAS


def reference_name(atlas: AtlasConfig) -> str:
    """The name of the reference image the configuration selects, with the default resolved.

    Raises:
        ValueError: If the configured atlas is one of BrainGlobe's, which
            keeps its own files, or if the atlas has no such reference.
    """
    if not is_file_atlas(atlas):
        raise ValueError(
            f"the atlas {atlas.selected_atlas_name} is served by BrainGlobe, which fetches and "
            f"keeps its own files; only {ALLEN_CCFV3_2022_ATLAS} is kept as atlas files"
        )
    name = atlas.selected_reference_name
    if name != PAINTED_REFERENCE and name not in REFERENCE_FILES:
        raise ValueError(
            f"the atlas {ALLEN_CCFV3_2022_ATLAS} has no reference {name!r}; it has "
            f"{', '.join((*REFERENCE_FILES, PAINTED_REFERENCE))}"
        )
    return name


def reference_file(atlas: AtlasConfig) -> AtlasFile | None:
    """The reference image file the configuration selects; None for the painted reference.

    Raises:
        ValueError: As :func:`reference_name` raises it.
    """
    return REFERENCE_FILES.get(reference_name(atlas))


def required_atlas_files(atlas: AtlasConfig) -> tuple[AtlasFile, ...]:
    """The files the configured atlas is read from: the annotation, then the reference chosen.

    The annotation alone with the painted reference. None for a BrainGlobe
    atlas, which fetches and keeps its own files.
    """
    if not is_file_atlas(atlas):
        return ()
    reference = reference_file(atlas)
    return (ANNOTATION_2022,) if reference is None else (ANNOTATION_2022, reference)


def ensure_atlas_files(
    config: BelljarConfig,
    *,
    progress: AtlasFileProgress | None = None,
    fetch: bool = True,
) -> AtlasFiles:
    """Return the files of the configured atlas, verified, fetching the missing ones.

    The files are looked for in ``config.atlas_files_dir``, each as
    :func:`belljar.io.verified_files.ensure_file` does it: a file that is
    there is hashed once and the check recorded, and a file of another size
    or hash is refused and left as it is.

    Args:
        config: Application settings; ``atlas`` and ``atlas_files_dir`` are
            read here.
        progress: Called with the file, the bytes received and the bytes
            expected while a file downloads.
        fetch: Whether missing files may be downloaded.

    Returns:
        The paths of the verified annotation and of the reference the
        configuration selects.

    Raises:
        AtlasFileUnavailableError: If a file is missing and could not be
            fetched.
        AtlasFileMismatchError: If a file does not have the registered size
            and hash.
        ValueError: If the configured atlas is one of BrainGlobe's.
    """
    reference = reference_file(config.atlas)
    directory = config.atlas_files_dir
    annotation = ensure_file(ANNOTATION_2022, directory, progress=progress, fetch=fetch)
    return AtlasFiles(
        annotation=annotation,
        reference=None
        if reference is None
        else ensure_file(reference, directory, progress=progress, fetch=fetch),
    )
