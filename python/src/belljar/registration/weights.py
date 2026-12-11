"""The pretrained weights the registration runs on: what they are and how they are obtained.

Each weight file is registered with its name, the file it is stored as under
the models directory, the URL it is downloaded from, its SHA-256, its size and
its licence. Checking a file against its registration and fetching a missing
one are done by :mod:`belljar.io.verified_files`, which keeps a manifest of
the files it has checked in the models directory.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from belljar.io.verified_files import (
    MANIFEST_NAME,
    FileMismatchError,
    FileState,
    FileStatus,
    FileUnavailableError,
    RegisteredFile,
    RegisteredFileError,
    ensure_file,
    file_status,
)

if TYPE_CHECKING:
    from pathlib import Path

    from belljar.config import BelljarConfig

__all__ = [
    "DINOV2_VIT_S14",
    "MANIFEST_NAME",
    "REGISTRATION_WEIGHTS",
    "SAM_VIT_B",
    "RegistrationWeights",
    "WeightFile",
    "WeightProgress",
    "WeightState",
    "WeightStatus",
    "WeightsError",
    "WeightsMismatchError",
    "WeightsUnavailableError",
    "ensure_registration_weights",
    "ensure_weight",
    "weight_status",
]


class WeightsError(RegisteredFileError):
    """A weight file could not be made ready for use.

    Attributes:
        weight: The file concerned.
    """

    file: WeightFile

    @property
    def weight(self) -> WeightFile:
        return self.file


class WeightsUnavailableError(WeightsError, FileUnavailableError):
    """A weight file is not in the models directory and was not obtained.

    Raised when no download was asked for, when the download failed or
    brought fewer bytes than registered, and when the models directory cannot
    be read or written. Nothing is wrong with the files that are there, and
    trying again may succeed, so a caller may go on without the model the
    file belongs to.
    """


class WeightsMismatchError(WeightsError, FileMismatchError):
    """A file is not the registered one: its size or its hash differs.

    Raised for a file found in the models directory, which is left as it is,
    and for a download that brought the registered number of bytes with
    another hash, or more bytes than registered, of which nothing is kept.

    Attributes:
        actual_sha256: SHA-256 of the file or of the download; None when the
            size alone told it apart: a file of another size is not hashed,
            and a download is cut off once it exceeds the registered size.
        actual_size: Size in bytes of the file, or the bytes read of the
            download.
    """


@dataclass(frozen=True)
class WeightFile(RegisteredFile):
    """One file of pretrained weights.

    Attributes:
        name: Short name the file goes by in the manifest.
        title: What the weights are, for people.
        file_name: Name of the file under the models directory.
        url: Where the file is downloaded from.
        sha256: SHA-256 of the file, in lowercase hexadecimal.
        size: Size of the file in bytes.
        licence: SPDX identifier of the licence the weights are published under.
    """

    noun: ClassVar[str] = "weights"
    kind: ClassVar[str] = "weights"
    fetch_command: ClassVar[str] = "belljar models fetch"
    unavailable_error: ClassVar[type[FileUnavailableError]] = WeightsUnavailableError
    mismatch_error: ClassVar[type[FileMismatchError]] = WeightsMismatchError


SAM_VIT_B = WeightFile(
    name="sam_vit_b",
    title="Segment Anything ViT-B",
    file_name="sam_vit_b.pth",
    url="https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
    sha256="ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912",
    size=375042383,
    licence="Apache-2.0",
)

DINOV2_VIT_S14 = WeightFile(
    name="dinov2_vit_s14",
    title="DINOv2 ViT-S/14",
    file_name="dinov2_vit_s14.safetensors",
    url=(
        "https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m/resolve/"
        "4610ca143709d58a633b6397a74412c2c3842454/model.safetensors"
    ),
    sha256="04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081",
    size=88240510,
    licence="Apache-2.0",
)

REGISTRATION_WEIGHTS = (SAM_VIT_B, DINOV2_VIT_S14)

WeightProgress = Callable[[WeightFile, int, int], None]
"""Called while a file downloads, with the file, the bytes received and the bytes expected."""

WeightState = FileState


@dataclass(frozen=True)
class WeightStatus(FileStatus[WeightFile]):
    """How a weight file stands in a models directory, as far as can be told without hashing.

    Attributes:
        weight: The file.
        path: Where it is, or would be.
        state: ``"verified"`` when the manifest records a check of the file as
            it is now, ``"unverified"`` when the file is there with the
            registered size and no such record, ``"wrong_size"`` when it is
            there with another size, ``"missing"`` when it is not there.
        size_on_disk: Size of the file in bytes; None when it is missing.
    """

    @property
    def weight(self) -> WeightFile:
        return self.file


@dataclass(frozen=True)
class RegistrationWeights:
    """The verified weight files of the registration.

    Attributes:
        sam: The Segment Anything checkpoint, for
            :func:`belljar.registration.sam.load_sam_predictor`.
        dinov2: The DINOv2 weights, for
            :func:`belljar.registration.features.load_dinov2_extractor`.
    """

    sam: Path
    dinov2: Path


def weight_status(weight: WeightFile, models_dir: Path) -> WeightStatus:
    """Tell how a weight file stands in the models directory, without hashing it.

    Nothing is written: a file reported as ``"unverified"`` is hashed, and the
    check recorded, by :func:`ensure_weight`.
    """
    status = file_status(weight, models_dir)
    return WeightStatus(status.file, status.path, status.state, status.size_on_disk)


def ensure_weight(
    weight: WeightFile,
    models_dir: Path,
    *,
    progress: WeightProgress | None = None,
    fetch: bool = True,
) -> Path:
    """Return the path of a weight file that is known to be the registered one.

    A file already in the models directory is refused when its size is not
    the registered one, and otherwise hashed, unless the manifest records a
    check of a file of its size and modification time. A missing file is
    downloaded when ``fetch`` allows it.

    The record is trusted on size and modification time alone: a file
    swapped by someone who can write the models directory and set both is
    not noticed.

    Args:
        weight: The file wanted.
        models_dir: Directory the file is kept in; created for a download.
        progress: Called with the file, the bytes received and the bytes
            expected: once before a download starts and after every chunk of
            it. Not called for a file that is already there.
        fetch: Whether a missing file may be downloaded.

    Returns:
        The path of the verified file.

    Raises:
        WeightsUnavailableError: If the file is missing and ``fetch`` is off,
            if its download fails or brings fewer bytes than registered, or
            if the models directory cannot be read or written.
        WeightsMismatchError: If the file in the models directory does not
            have the registered size and hash, or if a download brings the
            registered number of bytes with another hash, or more bytes. A
            file in the models directory is left untouched.
    """
    return ensure_file(weight, models_dir, progress=progress, fetch=fetch)


def ensure_registration_weights(
    config: BelljarConfig,
    *,
    progress: WeightProgress | None = None,
    fetch: bool = True,
) -> RegistrationWeights:
    """Return the weight files of the registration, verified, fetching the missing ones.

    The files are looked for in ``config.models_dir``, each as
    :func:`ensure_weight` does it.

    A caller that can register without the models catches
    :class:`WeightsUnavailableError`. A :class:`WeightsMismatchError` is not
    one: it reports a file that someone has to look at.

    Args:
        config: Application settings; ``models_dir`` is read here.
        progress: Called with the file, the bytes received and the bytes
            expected while a file downloads.
        fetch: Whether missing files may be downloaded.

    Returns:
        The paths of the verified files.

    Raises:
        WeightsUnavailableError: If a file is missing and could not be fetched.
        WeightsMismatchError: If a file does not have the registered size and
            hash.
    """
    models_dir = config.models_dir
    return RegistrationWeights(
        sam=ensure_weight(SAM_VIT_B, models_dir, progress=progress, fetch=fetch),
        dinov2=ensure_weight(DINOV2_VIT_S14, models_dir, progress=progress, fetch=fetch),
    )
